"""chesspretrain: held-out evaluation suite for models pretrained on chess games.

Models are tiny transformers trained on dlouapre/smolchess (Lichess games in UCI
notation). The tokenizer has 67 tokens: the 64 squares, plus start, end and
padding. A move is two tokens: its origin square, then its destination square.
"""

from .data import DATASET, END, LENGTH, PAD, SQUARES, START, TOKEN, VOCAB_SIZE, decode, encode

__all__ = ["DATASET", "END", "LENGTH", "PAD", "SQUARES", "START", "TOKEN", "VOCAB_SIZE", "decode", "encode"]
