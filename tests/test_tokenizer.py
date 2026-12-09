"""The tokenizer: the 67 tokens, the games cut at 127 plies, and the round trip."""

import chess
import torch

from chesspretrain.data import END, LENGTH, MAX_PLIES, PAD, START, TOKEN, decode, encode


def test_vocabulary():
    """The 64 squares are numbered as in python-chess, then the three special tokens."""
    assert TOKEN["a1"] == chess.A1 == 0
    assert TOKEN["h1"] == chess.H1 == 7
    assert TOKEN["a2"] == 8
    assert TOKEN["h8"] == chess.H8 == 63
    assert (START, END, PAD) == (64, 65, 66)


def test_encode():
    assert encode("e2e4 e7e5") == [START, TOKEN["e2"], TOKEN["e4"], TOKEN["e7"], TOKEN["e5"], END]
    assert encode(["e2e4"]) == [START, TOKEN["e2"], TOKEN["e4"], END]


def test_encode_promotion_is_implied():
    """The promotion letter is dropped: a promotion is always to a queen."""
    assert encode("e7e8q") == [START, TOKEN["e7"], TOKEN["e8"], END]


def test_encode_long_game_is_cut():
    moves = " ".join(["e2e4", "e7e5"] * 80)
    tokens = encode(moves)
    assert len(tokens) == LENGTH - 1  # the start token, 127 moves, and no end token
    assert tokens[-1] != END
    moves = " ".join(["e2e4"] * MAX_PLIES)
    assert encode(moves)[-1] == END  # a game of exactly 127 plies ends there


def test_decode_round_trip():
    game = "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1"
    assert decode(encode(game)) == game.split()
    assert decode(encode(game) + [PAD] * 10) == game.split()  # the padding stops the decoding
    assert decode(torch.tensor(encode(game), dtype=torch.uint8)) == game.split()


def test_decode_cut_game():
    """A cut game decodes to its first 127 moves, without a dangling origin square."""
    moves = " ".join(["e2e4", "e7e5"] * 80)
    tokens = encode(moves)
    assert decode(tokens) == (["e2e4", "e7e5"] * 80)[:MAX_PLIES]
