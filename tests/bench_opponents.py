"""Standalone benchmark comparing environment & opponent simulation speed (without PyTorch)."""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from game.bitboard_env import BLACK, Board as BitBoard
from game.list_env import Board as ListBoard
from opponents import RandomPlayer, create_opponent


def bench_bitboard(games=500):
    t0 = time.time()
    env = BitBoard()
    for _ in range(games):
        env.reset()
        c = BLACK
        finished = 0
        valid = env.find_valid_move(env.board[BLACK], env.board[1], c)
        while not finished:
            n = env.get_score(valid)
            mv = env.get_random_move(valid, n)
            env.board[BLACK], env.board[1], valid, c, finished = env.play_turn(
                env.board[BLACK], env.board[1], c, mv
            )
    ms_per_game = (time.time() - t0) / games * 1000
    print(f"BitboardEnv 8x8 vs Random:             {ms_per_game:6.2f} ms/game | 25k games ~ {ms_per_game * 25000 / 60000:5.1f} min")


def bench_list(opponent_name, games=50, depth=2):
    t0 = time.time()
    for _ in range(games):
        env = ListBoard(8)
        opp = create_opponent(opponent_name, color=1, board_size=8, depth=depth)
        rnd = RandomPlayer(color=-1, board_size=8)
        while not env.finished:
            moves = env.find_valid_moves(env.current_color)
            mv = rnd.get_move(moves, env) if env.current_color == -1 else opp.get_move(moves, env)
            env.play_turn(env.current_color, mv)
    ms_per_game = (time.time() - t0) / games * 1000
    label = f"{opponent_name}(d={depth})" if opponent_name == "alphabeta" else opponent_name
    print(f"ListEnv 8x8     vs {label:<18} {ms_per_game:6.2f} ms/game | 25k games ~ {ms_per_game * 25000 / 60000:5.1f} min")


if __name__ == "__main__":
    bench_bitboard(500)
    bench_list("random", 100)
    bench_list("heuristic", 100)
    bench_list("stochastic", 100)
    bench_list("greedy", 50)
    bench_list("alphabeta", 10, depth=2)
    bench_list("alphabeta", 5, depth=3)
