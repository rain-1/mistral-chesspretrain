"""The model's move in a position: greedy and temperature sampling."""

import random

import chess
import torch

from chesspretrain.model import Model
from chesspretrain.play import legal_move


def _model():
    torch.manual_seed(0)
    return Model(width=32, layers=2)


def test_greedy_move_is_legal():
    model = _model()
    board = chess.Board()
    move, raw_legal = legal_move(model, board)
    assert board.is_legal(move)
    assert isinstance(raw_legal, bool)


def test_temperature_move_is_legal_and_reproducible():
    """A sampled move is legal, and the same seed plays the same game."""
    model = _model()
    board = chess.Board()
    rng1, rng2 = random.Random(7), random.Random(7)
    for _ in range(10):
        move1, _ = legal_move(model, board, temperature=1.0, rng=rng1)
        move2, _ = legal_move(model, board, temperature=1.0, rng=rng2)
        assert move1 == move2  # the same seed, the same draw
        assert board.is_legal(move1)
        board.push(move1)


def test_temperature_zero_is_greedy():
    model = _model()
    board = chess.Board("r1bqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
    greedy, _ = legal_move(model, board)
    sampled, _ = legal_move(model, board, temperature=0.0, rng=random.Random(3))
    assert greedy == sampled  # at temperature 0, the rng draws nothing


def test_temperature_one_samples_different_moves():
    """At temperature 1 the model does not always play the same move."""
    model = _model()
    board = chess.Board()
    moves = {legal_move(model, board, temperature=1.0, rng=random.Random(seed))[0]
             for seed in range(30)}
    assert len(moves) > 1
