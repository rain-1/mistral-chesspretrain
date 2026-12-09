"""
The tokenizer, and the loading of the games from the Hugging Face Hub.

Compatible with the smolchess blog series ("Learning to pretrain with chess",
when you're GPU poor). A game is a list of moves in UCI notation
("e2e4 e7e5 g1f3 ..."), and each move becomes two tokens, its origin square and
its destination square. The promotion letter is dropped, since in our dataset a
pawn is always promoted to a queen.

The vocabulary has 67 tokens: the 64 squares, numbered as in python-chess
(a1 = 0, b1 = 1, ..., h8 = 63), a start token that begins every game, an end
token that follows its last move, and a padding token that fills the end of the
row.

Every game is a row of LENGTH + 1 = 257 tokens: the model reads the first 256,
and at each position it predicts the token that follows. The longest games,
those of more than 127 plies, are cut, and they get no end token, since they did
not end there. With 67 tokens, each token fits in one byte.
"""

import functools
import math

import torch
from datasets import load_dataset

DATASET = "dlouapre/smolchess"

SQUARES = [file + rank for rank in "12345678" for file in "abcdefgh"]  # a1, b1, ..., h1, a2, ..., h8
TOKEN = {square: number for number, square in enumerate(SQUARES)}     # "a1" -> 0, ..., "h8" -> 63
START = 64
END = 65
PAD = 66
VOCAB_SIZE = 67

LENGTH = 256     # the number of positions the model reads
MAX_PLIES = 127  # longer games are cut, so that the start token, 127 moves and the end token fill the 256 positions


def encode(moves):
    """'e2e4 e7e5 ...' -> [START, 12, 28, 52, 36, ..., END]

    Accepts a string of space-separated moves, or a list of moves. A game that
    was cut gets no end token, since it did not end there.
    """
    if isinstance(moves, str):
        moves = moves.split()
    tokens = [START]
    for move in moves[:MAX_PLIES]:
        tokens += [TOKEN[move[0:2]], TOKEN[move[2:4]]]  # the promotion letter, if any, is dropped
    if len(moves) <= MAX_PLIES:
        tokens.append(END)
    return tokens


def decode(tokens):
    """Tokens -> the list of moves in UCI notation, without the promotion letter.

    Stops at the end token or the first padding token. The start token is
    dropped, and a dangling origin square with no destination is dropped too.
    """
    if torch.is_tensor(tokens):
        tokens = tokens.tolist()
    squares = []
    for token in tokens:
        if token == START:
            continue
        if token == END or token == PAD:
            break
        squares.append(SQUARES[token])
    if len(squares) % 2:  # cut games always end after a destination, but be safe
        squares = squares[:-1]
    return [squares[i] + squares[i + 1] for i in range(0, len(squares), 2)]


@functools.cache  # each split is downloaded once per Python session
def load_split(split, num_games=1_000_000, min_elo=0):
    """
    One split of the dataset ("train", "validation" or "strong"), with all its
    columns (moves, eco, opening, result, termination, white_elo, ...).

    For train, it keeps the first num_games games, and downloads only the files
    that hold them. Validation and strong are always loaded whole. Then min_elo
    keeps only the games where both players are rated at least min_elo.
    """
    if split == "train":
        files = math.ceil(num_games / 1_000_000)  # the files of train have 1M games...
        if num_games > 10_000_000:
            files += 1                            # ...except train-00010, which has 239,287
        data_files = [f"train/train-{number:05d}.parquet" for number in range(files)]
    else:
        data_files = [f"{split}.parquet"]
    dataset = load_dataset(DATASET, data_files={split: data_files}, split=split)
    if split == "train":
        dataset = dataset.select(range(num_games))
    if min_elo:
        dataset = dataset.filter(lambda game: min(game["white_elo"], game["black_elo"]) >= min_elo)
    return dataset


@functools.cache  # each split is tokenized once per Python session, so that a series of runs does not do it again
def load_games(split, num_games=1_000_000, min_elo=0):
    """
    The games of a split (see load_split) as a tensor of tokens, with one game
    per row. Every row has LENGTH + 1 = 257 tokens: the model reads the first 256
    and predicts each next one.
    """
    games = load_split(split, num_games, min_elo)["moves"]
    tokens = torch.full((len(games), LENGTH + 1), PAD, dtype=torch.uint8)
    for row, moves in enumerate(games):
        game = encode(moves)
        tokens[row, :len(game)] = torch.tensor(game, dtype=torch.uint8)
    return tokens
