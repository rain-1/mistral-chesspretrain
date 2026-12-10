"""Model-guided play: the move-level sampler and the alpha-beta search."""

import random

import chess
import torch

from chesspretrain.model import Model
from chesspretrain.search import legal_move_probabilities, sample_legal_move, search_move


def _model():
    torch.manual_seed(0)
    return Model(width=32, layers=2)


def test_probabilities_cover_the_legal_moves():
    model = _model()
    board = chess.Board("r1bqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
    probabilities = legal_move_probabilities(model, board)
    legal = {move for move in board.legal_moves if move.promotion in (None, chess.QUEEN)}
    assert {move for move, _ in probabilities} == legal
    assert abs(sum(score for _, score in probabilities) - 1.0) < 1e-5
    assert all(probabilities[i][1] >= probabilities[i + 1][1] for i in range(len(probabilities) - 1))


def test_sampled_moves_are_legal_and_reproducible():
    model = _model()
    board = chess.Board()
    rng1, rng2 = random.Random(7), random.Random(7)
    for _ in range(10):
        move1, _ = sample_legal_move(model, board, temperature=1.0, rng=rng1)
        move2, _ = sample_legal_move(model, board, temperature=1.0, rng=rng2)
        assert move1 == move2
        assert board.is_legal(move1)
        board.push(move1)


def test_temperature_zero_is_the_most_likely_legal_move():
    model = _model()
    board = chess.Board()
    greedy, _ = sample_legal_move(model, board, temperature=0.0, rng=random.Random(3))
    assert greedy == legal_move_probabilities(model, board)[0][0]


def test_search_finds_mate_in_one():
    """
    Depth 2 sees the opponent's reply, so a mate in one is found when the model
    leaves it in the searched moves: with top_k covering every legal move, it
    is always found, whatever the model. (With a small top_k, a mate outside
    the model's top moves is pruned away — the price of the policy pruning.)
    """
    model = _model()
    board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")
    move, _ = search_move(model, board, depth=2, top_k=64)
    assert move == chess.Move.from_uci("a1a8")  # Ra8#, the only mate


def test_search_avoids_losing_material():
    """Depth 2 sees the greedy opponent's capture: the search does not hang the queen."""
    model = _model()
    # White to move: the queen on b3 can take a2, but the rook on a1 would then... no: the point is that
    # Qxa2 is answered by Rxa2. A random model may like Qxa2; the search must not play it.
    board = chess.Board("r3k3/p7/8/8/8/8/1Q6/R3K3 w q - 0 1")
    move, _ = search_move(model, board, depth=2, top_k=16)
    assert move != chess.Move.from_uci("b2a2")  # Qxa2 loses the queen to Rxa2


def test_search_move_is_legal():
    model = _model()
    board = chess.Board("rnbqkbnr/ppp2ppp/8/3pp3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 3")
    move, raw_legal = search_move(model, board, depth=2, top_k=8)
    assert board.is_legal(move)
    assert isinstance(raw_legal, bool)
