"""
The compressive power of the model on held-out games.

The model is a probability distribution over the next token at every position of
a game, so it defines a codec: an arithmetic coder encodes each token with the
probability the model gives it. The compressed size of the held-out games, in
bits per game, is the compression of the model — its loss, but in bytes, and
against baselines anyone can compute:

- uniform: every token costs log2(67) bits, the worst case for a 67-token
  vocabulary;
- order-0: the empirical distribution of the tokens of the games, the best
  static code that looks at one token at a time;
- gzip of the UCI text of the games, the everyday compressor;
- gzip of the token bytes (one byte per token, as they are stored in memory).

The coder is a classic 32-bit arithmetic coder (Witten, Neal and Cleary, 1987).
Each game is one stream: the start token conditions the model and costs nothing,
and every following token is encoded with the probabilities given by the moves
played so far, up to and including the end token — or, for a game cut by the
tokenizer, the padding token that follows it, so that every game ends on a symbol
the decoder recognizes. The ideal size, the sum of -log2 p(token), is reported
too: the size the coder approaches.
"""

import gzip
import math

import torch
import torch.nn.functional as F

from ..data import END, PAD, START, decode
from ..play import DEVICE, compute_logits

PRECISION = 1 << 24  # the probabilities are scaled to integer counts, of total PRECISION
TOP = 0xFFFFFFFF  # the coder works on the interval [low, high] of 32-bit integers
HALF = 1 << 31
QUARTER = 1 << 30


def _scaled_counts(probabilities):
    """A probability distribution over the 67 tokens -> (counts, cumulative counts, total), each count at least 1."""
    counts = torch.clamp((probabilities * PRECISION).round().long(), min=1)
    return counts, counts.cumsum(0), counts.sum().item()


class ArithmeticEncoder:

    def __init__(self):
        self.low, self.high, self.pending = 0, TOP, 0
        self.bits = []

    def _bit(self, bit):
        self.bits.append(bit)
        while self.pending:
            self.bits.append(1 - bit)
            self.pending -= 1

    def encode(self, symbol, probabilities):
        counts, cumulative, total = _scaled_counts(probabilities)
        assert 0 <= symbol < len(counts)
        span = self.high - self.low + 1
        self.high = self.low + (span * cumulative[symbol].item()) // total - 1               # cum_high
        self.low = self.low + (span * (cumulative[symbol] - counts[symbol]).item()) // total  # cum_low
        while True:
            if self.high < HALF:
                self._bit(0)
            elif self.low >= HALF:
                self._bit(1)
                self.low -= HALF
                self.high -= HALF
            elif self.low >= QUARTER and self.high < HALF + QUARTER:
                self.pending += 1
                self.low -= QUARTER
                self.high -= QUARTER
            else:
                return
            self.low, self.high = 2 * self.low, 2 * self.high + 1

    def finish(self):
        self.pending += 1
        self._bit(1 if self.low >= QUARTER else 0)
        while len(self.bits) % 8:
            self.bits.append(0)
        packed = bytearray()
        for start in range(0, len(self.bits), 8):
            byte = 0
            for bit in self.bits[start:start + 8]:
                byte = 2 * byte + bit
            packed.append(byte)
        return bytes(packed)


class ArithmeticDecoder:

    def __init__(self, packed):
        self.bits = []
        for byte in packed:
            for position in range(7, -1, -1):
                self.bits.append((byte >> position) & 1)
        self.low, self.high = 0, TOP
        self.position = 0
        self.value = 0
        for _ in range(32):
            self.value = 2 * self.value + self._read_bit()

    def _read_bit(self):
        if self.position < len(self.bits):
            bit = self.bits[self.position]
            self.position += 1
            return bit
        return 0  # reading past the end: the encoder stops within the last real bits

    def decode(self, probabilities):
        counts, cumulative, total = _scaled_counts(probabilities)
        span = self.high - self.low + 1
        scaled = ((self.value - self.low + 1) * total - 1) // span
        symbol = int(torch.searchsorted(cumulative, scaled, right=True).item())
        assert 0 <= symbol < len(counts)
        self.high = self.low + (span * cumulative[symbol].item()) // total - 1                # cum_high
        self.low = self.low + (span * (cumulative[symbol] - counts[symbol]).item()) // total  # cum_low
        while True:
            if self.high < HALF:
                pass
            elif self.low >= HALF:
                self.low -= HALF
                self.high -= HALF
                self.value -= HALF
            elif self.low >= QUARTER and self.high < HALF + QUARTER:
                self.low -= QUARTER
                self.high -= QUARTER
                self.value -= QUARTER
            else:
                return symbol
            self.low, self.high = 2 * self.low, 2 * self.high + 1
            self.value = 2 * self.value + self._read_bit()


def symbols_of(game):
    """The tokens that are encoded for one game: everything but the padding that follows an end token."""
    row = game if game.dim() == 1 else game[0]
    length = int((row == PAD).nonzero()[0].item())  # the first padding token ends the game
    if int(row[length - 1]) == END:
        return row[:length]                      # the start token, the moves, the end token
    return row[:length + 1]                      # a cut game: the padding token marks where the moves were cut


@torch.no_grad()
def game_probabilities(model, games, batch_size=500):
    """
    The probabilities of the model at every position: a tensor of shape (games,
    LENGTH, 67). Entry (row, position, token) is the probability the model gives
    to the token at row position position + 1, after reading positions 0 to
    position: the probabilities used to encode a game.
    """
    probabilities = []
    for start in range(0, len(games), batch_size):
        inputs = games[start:start + batch_size, :-1].to(DEVICE).long()
        probabilities.append(F.softmax(compute_logits(model, inputs), dim=-1).cpu())
    return torch.cat(probabilities)


def encode_games(games, probabilities):
    """The arithmetic-coded bytes of each game: one stream per game, all its symbols."""
    streams = []
    for row in range(len(games)):
        symbols = symbols_of(games[row])
        encoder = ArithmeticEncoder()
        for position in range(1, len(symbols)):  # position 0 is the start token: it conditions, it is not encoded
            encoder.encode(int(symbols[position]), probabilities[row, position - 1])
        streams.append(encoder.finish())
    return streams


def decode_games(probabilities, streams, max_length=256):
    """
    The symbols of each game, decoded back from the arithmetic-coded bytes.

    Probabilities are the batch-evaluated distributions of game_probabilities
    (games, LENGTH, 67): the decoder reads them at the position it is at, which
    is the distribution over the token that follows the prefix decoded so far —
    a causal function of that prefix, so the decoder learns nothing it has not
    decoded. Decoding with the model itself, one prefix at a time, gives the
    same distributions up to floating point wobble, which can flip a scaled
    count at a quantization boundary and derail an exact coder: the codec is
    the model together with this evaluation of it.
    """
    games = []
    for row, packed in enumerate(streams):
        decoder = ArithmeticDecoder(packed)
        tokens = [START]
        for position in range(1, max_length):
            token = decoder.decode(probabilities[row, position - 1])
            tokens.append(token)
            if token in (END, PAD):
                break
        games.append(tokens)
    return games


def evaluate(model, games, num_games=1_000, batch_size=500, verify=True, **config):
    """
    The eval entry point: the compressed size of the first num_games of the games
    tensor, under the model's arithmetic coding and under the baselines. If
    verify, the first game is decoded back and checked against its symbols.
    """
    games = games[:num_games]
    probabilities = game_probabilities(model, games, batch_size)
    streams = encode_games(games, probabilities)

    all_symbols = [symbols_of(game) for game in games]
    symbols = sum(len(s) for s in all_symbols)

    if verify:
        decoded = decode_games(probabilities[:1], streams[:1])[0]
        expected = [int(token) for token in all_symbols[0]]
        assert decoded == expected, f"arithmetic coding round trip failed: {decoded} != {expected}"

    model_bits = 8 * sum(len(stream) for stream in streams)
    ideal_bits = sum(-probabilities[row, torch.arange(len(sym) - 1), sym[1:].long()].clamp_min(1e-30)
                     .log2().sum().item() for row, sym in enumerate(all_symbols))

    counts = torch.bincount(torch.cat(all_symbols), minlength=67).float()
    order0_bits = float(-(counts * (counts / counts.sum()).clamp_min(1e-30).log2()).sum().item())
    uniform_bits = sum(len(s) * math.log2(67) for s in all_symbols)

    uci_text = "\n".join(" ".join(decode(s)) for s in all_symbols)
    token_bytes = torch.cat(all_symbols).to(torch.uint8).numpy().tobytes()
    gzip_uci_bits = 8 * len(gzip.compress(uci_text.encode(), compresslevel=9))
    gzip_tokens_bits = 8 * len(gzip.compress(token_bytes, compresslevel=9))

    per_game = len(games)
    return {
        "games": per_game,
        "symbols": symbols,
        "symbols_per_game": symbols / per_game,
        "model": {"bits": model_bits, "bits_per_game": model_bits / per_game, "bits_per_symbol": model_bits / symbols},
        "model_ideal": {"bits": ideal_bits, "bits_per_game": ideal_bits / per_game,
                        "bits_per_symbol": ideal_bits / symbols},
        "uniform": {"bits": uniform_bits, "bits_per_game": uniform_bits / per_game,
                    "bits_per_symbol": uniform_bits / symbols},
        "order_0": {"bits": order0_bits, "bits_per_game": order0_bits / per_game,
                    "bits_per_symbol": order0_bits / symbols},
        "gzip_uci_text": {"bits": gzip_uci_bits, "bits_per_game": gzip_uci_bits / per_game,
                          "bits_per_symbol": gzip_uci_bits / symbols},
        "gzip_token_bytes": {"bits": gzip_tokens_bits, "bits_per_game": gzip_tokens_bits / per_game,
                             "bits_per_symbol": gzip_tokens_bits / symbols},
    }
