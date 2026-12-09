"""
Is the model producing valid UCI notation?

A move is two square tokens, its origin and its destination: any pair of squares
is a syntactically valid UCI move (castling is the king's move, and a promotion
is implied to be to a queen). So the syntax of a move the model tries to play is
decided before the move is even on the board: it is valid UCI if both tokens are
square tokens, and it fails if the model emits the end token ("the game is
over"), the padding or the start token instead.

Two views:

- Free play. The model plays games against a random mover, without any
  restriction: it predicts two tokens greedily, and if either is not a square,
  the game stops. This measures what the model actually produces, on boards it
  reaches in real play.
- Teacher-forced. On the held-out games, before every move that was played, the
  greedy prediction is checked for the same structural property. This measures
  the same thing on the true distribution of positions.
"""

import random

import chess
import torch

from ..data import END, MAX_PLIES, PAD, START
from ..play import game_over, game_tokens, random_mover, raw_move, to_move

MAX_GENERATION_PLIES = MAX_PLIES  # the longest games the model was trained on

NOT_A_SQUARE = {END: "end_token", PAD: "padding_token", START: "start_token"}


@torch.no_grad()
def free_play_games(model, num_games=100, seed=0):
    """
    Games of the model against a random mover, with no restriction on the
    model's moves: the model plays white in the even games, black in the odd
    ones. A game stops when it is over by the rules of chess, when the model
    emits a token that is not a square, when its move is not legal (there is no
    legality correction here), or at the limit of length.

    Returns one record per game: the number of moves the model attempted, how
    many were valid UCI, how many were legal, its moves in UCI notation, and how
    the game stopped.
    """
    rng = random.Random(seed)
    games = []
    for game in range(num_games):
        model_color = chess.WHITE if game % 2 == 0 else chess.BLACK
        board = chess.Board()
        attempts, well_formed, moves, stop = 0, 0, [], None
        while stop is None:
            over, ending = game_over(board, max_plies=MAX_GENERATION_PLIES)
            if over:
                stop = ending
                break
            if board.turn == model_color:
                origin, destination = raw_move(model, game_tokens(board))
                attempts += 1
                if origin >= 64 or destination >= 64:
                    stop = NOT_A_SQUARE.get(origin) or NOT_A_SQUARE.get(destination) or "not_a_square"
                    break
                well_formed += 1  # two square tokens: a syntactically valid UCI move, legal or not
                move = to_move(board, origin, destination)
                if not board.is_legal(move):
                    stop = "illegal_move"
                    break
                moves.append(move.uci())
                board.push(move)
            else:
                board.push(random_mover(board, rng))
        games.append({
            "model_color": "white" if model_color == chess.WHITE else "black",
            "attempts": attempts,
            "valid_uci_moves": well_formed,
            "legal_moves": len(moves),
            "moves": " ".join(moves),
            "plies": board.ply(),
            "stop": stop,
        })
    return games


def free_play_summary(games):
    """The valid-UCI and legality rates of free play, from the records of free_play_games."""
    attempts = sum(game["attempts"] for game in games)
    stops = {}
    for game in games:
        stops[game["stop"]] = stops.get(game["stop"], 0) + 1
    return {
        "games": len(games),
        "attempts": attempts,
        "valid_uci_rate": sum(game["valid_uci_moves"] for game in games) / max(attempts, 1),
        "legal_rate": sum(game["legal_moves"] for game in games) / max(attempts, 1),
        "stop_reasons": stops,
        "mean_plies": sum(game["plies"] for game in games) / max(len(games), 1),
        "examples": [{"moves": game["moves"], "plies": game["plies"], "stop": game["stop"]}
                     for game in games[:3]],
    }


@torch.no_grad()
def teacher_forced_structure(model, games, batch_size=500):
    """
    On the held-out games: the fraction of the moves whose greedy prediction is
    structurally valid, before any legality question. The origins and the
    destinations are those of predict_moves (of the legality eval): the
    destination is predicted again where the predicted origin differs from the
    played one.
    """
    from .legality import predict_moves

    origins, destinations = predict_moves(model, games, batch_size)
    total = valid = 0
    for game, origin, destination in zip(games.tolist(), origins.tolist(), destinations.tolist()):
        for k in range(MAX_PLIES):
            if game[2 * k + 1] > 63:  # the end of the game, or the end of the row for a game that was cut
                break
            total += 1
            valid += origin[k] < 64 and destination[k] < 64
    return {"moves": total, "well_formed_rate": valid / total}


def evaluate(model, games, num_free_games=100, seed=0, batch_size=500, **config):
    """The eval entry point: free play against a random mover, and the teacher-forced structure rate."""
    return {
        "free_play": free_play_summary(free_play_games(model, num_free_games, seed)),
        "teacher_forced": teacher_forced_structure(model, games, batch_size),
    }
