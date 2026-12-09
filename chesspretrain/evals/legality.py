"""
Legal-move rate and move agreement, teacher-forced on held-out games.

Before every move of a game, the model predicts the next move greedily: the
most likely origin square, then the most likely destination given that origin.
The move agrees if it is the move that was played, and it is legal if
python-chess accepts it in the position. Predicting the end token while the
game goes on counts as an illegal move.

In a row of tokens, position 0 holds the start token, and move k (k = 0, 1, ...)
is at positions 2k + 1 (its origin) and 2k + 2 (its destination). So the origin
of move k is predicted at position 2k, and its destination at position 2k + 1.
"""

import chess
import torch

from ..data import MAX_PLIES
from ..play import compute_logits, to_move
from ..play import DEVICE


@torch.no_grad()
def predict_moves(model, games, batch_size=500):
    """
    The move that the model predicts greedily before each move of the games: the
    origin and the destination, two tensors of shape (games, MAX_PLIES). Values
    above 63 are tokens that are not squares (the end token...).
    """
    origins, destinations = [], []
    for start in range(0, len(games), batch_size):
        inputs = games[start:start + batch_size, :-1].to(DEVICE).long()
        played_origin = inputs[:, 1::2]  # the origin of move k is at position 2k + 1

        # One pass with the moves played gives the predicted origins, and the destinations given the played origins
        predicted = compute_logits(model, inputs).argmax(dim=-1)
        origin = predicted[:, 0::2]       # the origin of move k is predicted at position 2k
        destination = predicted[:, 1::2]  # its destination at position 2k + 1

        # Where the predicted origin is not the played one, the destination is predicted again, with the predicted
        # origin in place of the played one. This needs one pass per move, since a changed origin would also change
        # what the model sees before all the later moves. The pass stops at the position read.
        for k in range(MAX_PLIES):
            rows = (origin[:, k] != played_origin[:, k]) & (origin[:, k] < 64) & (played_origin[:, k] < 64)
            if rows.any():
                changed = inputs[rows, :2 * k + 2].clone()
                changed[:, 2 * k + 1] = origin[rows, k]
                destination[rows, k] = compute_logits(model, changed)[:, 2 * k + 1].argmax(dim=-1)

        origins.append(origin[:, :MAX_PLIES].cpu())
        destinations.append(destination[:, :MAX_PLIES].cpu())
    return torch.cat(origins), torch.cat(destinations)


def move_accuracy(model, games):
    """
    The legal-move rate and the move agreement, over all the moves of the games
    (a tensor of tokens, as returned by load_games). Returns
    {"legal": ..., "agreement": ...}.
    """
    origins, destinations = predict_moves(model, games)
    legal = agreement = total = 0
    for game, origin, destination in zip(games.tolist(), origins.tolist(), destinations.tolist()):
        board = chess.Board()
        for k in range(MAX_PLIES):
            played_origin, played_destination = game[2 * k + 1], game[2 * k + 2]
            if played_origin > 63:  # the end of the game, or the end of the row for a game that was cut
                break
            total += 1
            agreement += (origin[k], destination[k]) == (played_origin, played_destination)
            if origin[k] < 64 and destination[k] < 64:
                legal += board.is_legal(to_move(board, origin[k], destination[k]))
            board.push(to_move(board, played_origin, played_destination))
    return {"legal": legal / total, "agreement": agreement / total, "moves": total}


def evaluate(model, games, **config):
    """The eval entry point: teacher-forced legality on the given games tensor."""
    return move_accuracy(model, games)
