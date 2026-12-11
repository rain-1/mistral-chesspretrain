"""The vectorized tokenizer must produce exactly the rows of the reference encode."""

import numpy
import torch

from chesspretrain.data import (LENGTH, MAX_PLIES, PAD, TOKEN, encode, encode_games, load_games,
                                load_split)

GAMES = [
    "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1",
    "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6",
    "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6 c1g5 f8e7 e2e3 e8g8",  # castling both sides
    "e2e4 e7e5 f1c4 g8f6 d1e2 f8c5 c3f6 d8f6",           # a short game
    "e7e8q",                                              # a promotion, and a 5-character move
]


def test_encode_games_matches_encode():
    """Row by row, byte by byte, on games with promotions, castling and cuts."""
    long_game = " ".join(["e2e4", "e7e5"] * 200)  # cut at 127 plies, no end token
    games = GAMES + [long_game]
    fast = encode_games(games)
    assert fast.dtype == numpy.uint8 and fast.shape == (len(games), LENGTH + 1)

    for row, moves in enumerate(games):
        slow = torch.tensor(encode(moves), dtype=torch.uint8)
        expected = torch.full((LENGTH + 1,), PAD, dtype=torch.uint8)
        expected[:len(slow)] = slow
        assert torch.equal(torch.from_numpy(fast[row]), expected), f"row {row} differs"


def test_encode_games_matches_reference_on_validation():
    """The fast path against the reference on real held-out games (needs the download)."""
    dataset = load_split("validation", num_games=5000)
    moves = list(dataset["moves"])[:3000]
    fast = encode_games(moves)
    for row, game in enumerate(moves):
        slow = torch.tensor(encode(game), dtype=torch.uint8)
        expected = torch.full((LENGTH + 1,), PAD, dtype=torch.uint8)
        expected[:len(slow)] = slow
        assert torch.equal(torch.from_numpy(fast[row]), expected), f"row {row} differs"


def test_encode_games_cut_games_have_no_end_token():
    fast = encode_games([" ".join(["e2e4", "e7e5"] * 200)])
    assert fast[0, LENGTH - 1] == PAD  # the game was cut: the row is padded, and there is no end token
    assert fast[0, LENGTH - 2] == TOKEN["e4"]  # the 127th move (e2e4, even index in the alternation) ends the row
    assert MAX_PLIES == 127


def test_load_games_matches_reference():
    """End to end: load_games uses the fast path, byte for byte."""
    games = load_games("validation", num_games=2000)
    moves = list(load_split("validation", num_games=2000)["moves"])
    assert torch.equal(games, torch.from_numpy(encode_games(moves)))
