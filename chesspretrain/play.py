"""
Playing chess with the model: the shared plumbing of the evaluations.

The model's move is played in two steps, its origin square then its destination
square, as the tokenizer writes a move. When a game is played (the duels), the
move is restricted to a legal one, as in the smolchess blog: the origin is the
most likely square among those that have a legal move, then the destination is
the most likely square among the legal destinations of that origin. Whether the
move the model would have played without this restriction is legal is returned
too, as the raw legality.

The low-skill opponents of the duels are also here: a random mover, and a greedy
mover that always takes the most valuable piece it can (and mates when it can).
Stockfish is used when it is installed: at its lowest level as an opponent, at
full strength as the judge of games that reach the limit of length.
"""


import math
import os
import shutil
from pathlib import Path

import chess
import torch

from .data import MAX_PLIES, START

DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
DEVICE_NAME = torch.cuda.get_device_name() if DEVICE == "cuda" else DEVICE

MOVE_TIME = 0.05   # seconds of search per move of Stockfish at its lowest level
JUDGE_TIME = 1.0   # seconds of search of Stockfish at full strength, to judge a game stopped at MAX_PLIES
JUDGE_MARGIN = 300  # in hundredths of a pawn: a side ahead by 3 pawns or more wins a game stopped at MAX_PLIES

PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


def compute_logits(model, inputs):
    """The logits of the next token at every position, in fp32, with the matrix multiplications in bf16 on the GPU."""
    with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=DEVICE != "cpu"):
        logits = model(inputs)
    return logits.float()


def to_move(board, origin, destination):
    """The move from origin to destination, for python-chess. A pawn that reaches the last rank becomes a queen."""
    promotion = None
    if board.piece_type_at(origin) == chess.PAWN and chess.square_rank(destination) in (0, 7):
        promotion = chess.QUEEN
    return chess.Move(origin, destination, promotion)


def game_tokens(board):
    """The tokens the model reads in a position: the start token and the squares of the moves played so far."""
    return [START] + [square for move in board.move_stack for square in (move.from_square, move.to_square)]


@torch.no_grad()
def raw_move(model, tokens):
    """
    The move the model predicts greedily, with no restriction: the most likely
    next token, then the most likely one after it. Either can be an end or a
    padding token, which is not a square, and the move is then not a move.

    Returns (origin, destination), two token numbers in [0, VOCAB_SIZE).
    """
    context = torch.tensor([tokens], device=DEVICE)
    origin = compute_logits(model, context)[0, -1].argmax().item()
    destination = compute_logits(model, torch.tensor([tokens + [origin]], device=DEVICE))[0, -1].argmax().item()
    return origin, destination


@torch.no_grad()
def legal_move(model, board, temperature=0.0, rng=None):
    """
    The move of the model in a position: its most likely legal move at
    temperature 0, as model_move of the smolchess blog: the origin is the most
    likely square among those that have a legal move, then the destination is
    the most likely square among the legal destinations of that origin.

    At a positive temperature, with a rng, the origin is drawn from the model's
    distribution over the legal origins (softmax at that temperature), then the
    destination likewise; a temperature of 1.0 samples as the model plays, a
    lower one comes closer to the greedy move.

    Also returns whether the move the model would have played without this
    restriction is legal: whether its most likely token was already that
    origin, and then that destination. At a positive temperature the sampled
    move may differ, and the raw legality is that of the greedy move.
    """
    tokens = game_tokens(board)
    legal_moves = list(board.legal_moves)

    logits = compute_logits(model, torch.tensor([tokens], device=DEVICE))[0, -1].tolist()
    greedy_origin = logits.index(max(logits))
    origins = {move.from_square for move in legal_moves}
    origin = _pick(logits, origins, temperature, rng)

    logits = compute_logits(model, torch.tensor([tokens + [origin]], device=DEVICE))[0, -1].tolist()
    greedy_destination = logits.index(max(logits))
    destinations = {move.to_square for move in legal_moves if move.from_square == origin}
    destination = _pick(logits, destinations, temperature, rng)

    raw_legal = greedy_origin in origins
    if raw_legal and greedy_origin == origin:  # only then is the greedy move the one that was examined
        raw_legal = greedy_destination in destinations
    return to_move(board, origin, destination), raw_legal


def _pick(logits, squares, temperature, rng):
    """The most likely square at temperature 0, else a draw at the given temperature."""
    if temperature <= 0 or rng is None:
        return max(squares, key=lambda square: logits[square])
    weights = [math.exp(logits[square] / temperature) for square in squares]
    return rng.choices(sorted(squares), weights)[0]


def random_mover(board, rng):
    """A random legal move, promoting to a queen only, as the tokenizer records no other promotion."""
    moves = [move for move in board.legal_moves if move.promotion in (None, chess.QUEEN)]
    return rng.choice(moves)


def greedy_mover(board, rng):
    """
    A one-move lookahead: checkmate if there is one, else the capture of the most valuable piece, else a random
    legal move. It never looks at the reply, so it hangs pieces and misses most threats: a weak, but not random
    opponent.
    """
    moves = [move for move in board.legal_moves if move.promotion in (None, chess.QUEEN)]
    best, score = [], -1.0
    for move in moves:
        if board.is_capture(move):
            value = PIECE_VALUES.get(board.piece_type_at(move.to_square), 0)
            if board.is_en_passant(move):
                value = PIECE_VALUES[chess.PAWN]
        else:
            value = 0
        board.push(move)
        if board.is_checkmate():
            value = 100.0
        board.pop()
        value += rng.random() * 0.1  # break ties, so that the games differ
        if value > score:
            best, score = [move], value
        elif value == score:
            best.append(move)
    return rng.choice(best)


def stockfish_path():
    """
    The command that starts Stockfish, or None if it is not installed. The
    environment variable CHESSPRETRAIN_STOCKFISH overrides the search, then the
    PATH is searched, then the usual home locations (~/.local/bin, ~/bin).
    """
    override = os.environ.get("CHESSPRETRAIN_STOCKFISH")
    if override and Path(override).exists():
        return override
    found = shutil.which("stockfish")
    if found:
        return found
    for location in ("~/.local/bin/stockfish", "~/bin/stockfish"):
        path = Path(location).expanduser()
        if path.exists():
            return str(path)
    return None


def game_over(board, max_plies=MAX_PLIES):
    """
    Whether a played game is over, and how: by the rules of chess (checkmate, stalemate, insufficient material, or a
    draw as soon as a position occurs for the third time or 50 moves pass without a capture or a pawn move, as on
    Lichess), or at the limit of length.
    """
    if board.is_game_over():
        return True, board.outcome().termination.name.lower()
    if board.is_repetition(3):
        return True, "repetition"
    if board.is_fifty_moves():
        return True, "fifty_moves"
    if board.ply() >= max_plies:  # in half-moves, as the plies of the dataset: 127 is the longest game trained on
        return True, "length_limit"
    return False, None
