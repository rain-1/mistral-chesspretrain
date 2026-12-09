"""The playing plumbing: promotions, the bots, and the end of games."""

import random

import chess

from chesspretrain.data import MAX_PLIES
from chesspretrain.play import game_over, greedy_mover, random_mover, to_move


def test_to_move_promotes_to_queen():
    """A pawn that reaches the last rank becomes a queen, as the tokenizer cannot write another promotion."""
    board = chess.Board("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    move = to_move(board, chess.A7, chess.A8)
    assert move == chess.Move(chess.A7, chess.A8, chess.QUEEN)
    assert board.is_legal(move)


def test_to_move_ordinary():
    board = chess.Board()
    assert to_move(board, chess.E2, chess.E4) == chess.Move.from_uci("e2e4")


def test_random_mover_is_legal():
    rng = random.Random(0)
    board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 4 4")
    for _ in range(20):
        move = random_mover(board, rng)
        assert board.is_legal(move)
        assert move.promotion in (None, chess.QUEEN)


def test_greedy_mover_takes_the_queen():
    """The greedy mover takes the most valuable piece it can."""
    board = chess.Board("k7/8/8/8/3q4/8/8/4K1Q1 w - - 0 1")
    move = greedy_mover(board, random.Random(0))
    assert move == chess.Move(chess.G1, chess.D4)  # the queen on d4, undefended


def test_greedy_mover_mates():
    """The greedy mover takes a checkmate over any capture."""
    board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")
    assert greedy_mover(board, random.Random(0)) == chess.Move.from_uci("a1a8")


def test_game_over():
    board = chess.Board()
    assert game_over(board) == (False, None)
    board.push_uci("f2f3")
    board.push_uci("e7e5")
    board.push_uci("g2g4")
    board.push_uci("d8h4")
    assert game_over(board) == (True, "checkmate")
    board = chess.Board()
    for move in ["g1f3", "g8f6", "f3g1", "f6g8"] * 2:
        board.push_uci(move)
    assert game_over(board) == (True, "repetition")
    board = chess.Board("k7/8/8/8/8/8/8/K7 w - - 0 1")
    assert game_over(board) == (True, "insufficient_material")
    board = chess.Board()
    board.push_uci("e2e4")
    assert game_over(board, max_plies=MAX_PLIES) == (False, None)
    assert game_over(board, max_plies=1) == (True, "length_limit")
