"""
Games against low-skill opponents: can the model beat them?

The model plays its most likely legal move (see play.legal_move), white in the
even games, black in the odd ones. The opponents form a ladder:

- "random": a random legal move (promoting to a queen only, as the tokenizer
  records no other promotion);
- "greedy": a one-move lookahead — checkmate if there is one, else the capture
  of the most valuable piece, else a random move. It hangs pieces and misses
  threats, but it is not random;
- "stockfish": Stockfish at a given skill level (Skill Level 0 by default), when it is
  installed. Its rare non-queen promotions are kept, although the model takes
  every promotion for a queen.

A game ends by the rules of chess: checkmate, stalemate, insufficient material,
or a draw as soon as a position occurs for the third time or 50 moves pass
without a capture or a pawn move, as on Lichess. Otherwise it ends after 127
plies, the longest game the model was trained on; there, Stockfish at
full strength judges the position (a side ahead by 3 pawns or more wins), and
without Stockfish the game is a draw. The model scores 1 for a win, 1/2 for a
draw.
"""

import random

import chess
import chess.engine
import torch

from ..data import MAX_PLIES
from ..play import (JUDGE_MARGIN, JUDGE_TIME, MOVE_TIME, game_over, greedy_mover, legal_move,
                    random_mover, stockfish_path)
from ..search import sample_legal_move


def _opponent_move(opponent, board, engine, rng, game):
    if opponent == "stockfish":
        # game=game tells Stockfish when a new game starts, so that it forgets the positions of the last one
        return engine.play(board, chess.engine.Limit(time=MOVE_TIME), game=game).move
    if opponent == "greedy":
        return greedy_mover(board, rng)
    return random_mover(board, rng)


@torch.no_grad()
def duel(model, opponent, num_games=100, seed=0, temperature=0.0, stockfish_level=0, chooser=None):
    """
    The games of the model against an opponent: "random", "greedy" or "stockfish"
    (at the given skill level, 0 by default).

    At temperature 0 the model plays its most likely legal move; at a positive
    temperature, its moves are drawn from its distribution over the legal moves
    (see search.sample_legal_move), with the randomness of the rng. A chooser
    overrides the model's move entirely: chooser(model, board, rng) -> (move,
    raw_legal), as the search plays.

    The randomness of the random and greedy opponents is drawn from the seed, so
    their games can be replayed exactly; Stockfish draws the randomness of its
    low levels from the clock, so its games cannot.

    Returns {"score", "wins", "draws", "losses", "raw_legal": the fraction of
    the model's greedy moves that would have been legal without the restriction
    to legal moves, "distinct_games", "endings", "games": one record per game}.
    """
    if opponent == "stockfish" and stockfish_path() is None:
        raise RuntimeError("Stockfish is not installed: the duel needs the stockfish command")

    rng = random.Random(seed)
    judge = engine = None
    if stockfish_path() is not None:
        judge = chess.engine.SimpleEngine.popen_uci(stockfish_path())  # at full strength
        if opponent == "stockfish":
            engine = chess.engine.SimpleEngine.popen_uci(stockfish_path())
            engine.configure({"Skill Level": stockfish_level})

    games = []
    try:
        for game in range(num_games):
            model_color = chess.WHITE if game % 2 == 0 else chess.BLACK
            board = chess.Board()
            raw_legal = []
            while True:
                over, ending = game_over(board, max_plies=MAX_PLIES)
                if over:
                    break
                if board.turn == model_color:
                    if chooser is not None:
                        move, legal = chooser(model, board, rng)
                    elif temperature > 0:
                        move, legal = sample_legal_move(model, board, temperature, rng)
                    else:
                        move, legal = legal_move(model, board)
                    raw_legal.append(legal)
                    board.push(move)
                else:
                    board.push(_opponent_move(opponent, board, engine, rng, game))

            outcome = board.outcome()
            evaluation = None
            if outcome:
                ending = outcome.termination.name.lower()  # "checkmate", "stalemate" or "insufficient_material"
                winner = outcome.winner                    # None for a draw
            elif ending == "length_limit" and judge is not None:
                info = judge.analyse(board, chess.engine.Limit(time=JUDGE_TIME), game=game)
                evaluation = info["score"].white().score(mate_score=100_000)  # in hundredths of a pawn, for white
                winner = chess.WHITE if evaluation >= JUDGE_MARGIN else chess.BLACK if evaluation <= -JUDGE_MARGIN else None
                ending = "judged"
            else:
                winner = None  # "repetition", "fifty_moves", or "length_limit" without a judge

            games.append({
                "model_color": "white" if model_color == chess.WHITE else "black",
                "score": 0.5 if winner is None else float(winner == model_color),
                "ending": ending,
                "evaluation": evaluation,
                "plies": board.ply(),
                "model_moves": len(raw_legal),
                "raw_legal_moves": sum(raw_legal),
                "moves": " ".join(move.uci() for move in board.move_stack),
            })
    finally:
        if judge is not None:
            judge.quit()
        if engine is not None:
            engine.quit()

    scores = [game["score"] for game in games]
    endings = {}
    for game in games:
        endings[game["ending"]] = endings.get(game["ending"], 0) + 1
    model_moves = sum(game["model_moves"] for game in games)
    return {
        "opponent": opponent,
        "stockfish_level": stockfish_level if opponent == "stockfish" else None,
        "temperature": temperature,
        "num_games": num_games,
        "score": sum(scores),
        "wins": scores.count(1.0),
        "draws": scores.count(0.5),
        "losses": scores.count(0.0),
        "raw_legal": sum(game["raw_legal_moves"] for game in games) / max(model_moves, 1),
        "mean_plies": sum(game["plies"] for game in games) / max(len(games), 1),
        "distinct_games": len({game["moves"] for game in games}),
        "endings": endings,
        "judged_by_stockfish": judge is not None,
        "games": games,
    }


def evaluate(model, opponents=("random", "greedy"), num_games=100, seed=0, temperature=0.0,
             stockfish_levels=(0, 1, 2), **config):
    """
    The eval entry point: one duel per opponent — the ladder — plus one duel per
    Stockfish skill level when it is installed. Returns
    {opponent: duel summary without the full games}, with the Stockfish levels
    under "stockfish-l<level>".
    """
    opponents = list(opponents)
    results = {}
    for opponent in opponents:
        summary = duel(model, opponent, num_games, seed, temperature)
        results[opponent] = {key: value for key, value in summary.items() if key != "games"}
    if stockfish_path() is not None:
        for level in stockfish_levels:
            summary = duel(model, "stockfish", num_games, seed, temperature, stockfish_level=level)
            results[f"stockfish-l{level}"] = {key: value for key, value in summary.items() if key != "games"}
    return results
