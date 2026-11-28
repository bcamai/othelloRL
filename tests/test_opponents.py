import copy
import random
import unittest
from game.list_env import Board as ListBoard
from opponents import (
    AlphaBeta,
    RandomPlayer,
    create_opponent,
    generate_weighted_board,
    sample_opponent,
)


class TestOpponents(unittest.TestCase):
    def test_alphabeta_terminal_score_dominates_large_board_weights(self):
        """Terminal win/loss score must exceed the maximum possible sum of heuristic weights even on 32x32."""
        weights_32 = generate_weighted_board(32)
        max_abs_sum = sum(abs(v) for row in weights_32 for v in row)
        self.assertGreater(AlphaBeta.TERMINAL_SCORE, max_abs_sum)

    def test_all_opponents_legal_moves_and_no_env_mutation(self):
        """
        Every opponent must return legal moves and never mutate the real environment,
        playing both as Black (-1) and White (1) across variable board sizes with random openings.
        """
        random.seed(123)
        opponent_names = ["random", "heuristic", "stochastic", "greedy", "alphabeta"]

        for opp_name in opponent_names:
            for size in [6, 8, 10, 12]:
                depth = 1 if size >= 10 else 2
                for agent_color in [-1, 1]:
                    env = ListBoard(size)
                    env.reset_board()
                    opp = create_opponent(opp_name, color=-agent_color, board_size=size, depth=depth)
                    agent_rnd = RandomPlayer(color=agent_color, board_size=size)

                    # Random opening of 1..5 moves (both odd and even)
                    for _ in range(random.randint(1, 5)):
                        vm = env.find_valid_moves(env.current_color)
                        if not vm or env.finished:
                            break
                        env.play_turn(env.current_color, random.choice(vm))

                    while not env.finished:
                        vm = env.find_valid_moves(env.current_color)
                        self.assertGreater(len(vm), 0)
                        if env.current_color == agent_color:
                            move = agent_rnd.get_move(vm, env)
                        else:
                            board_snapshot = copy.deepcopy(env.board)
                            finished_snapshot = env.finished
                            move = opp.get_move(vm, env)

                            self.assertEqual(env.board, board_snapshot, f"{opp_name} mutated env.board")
                            self.assertEqual(env.finished, finished_snapshot, f"{opp_name} mutated env.finished")
                            self.assertIn(move, vm, f"{opp_name} returned illegal move {move}")

                        env.play_turn(env.current_color, move)

    def test_curriculum_sample_opponent_phases(self):
        """sample_opponent must progress through all 3 curriculum phases and support fixed opponent modes."""
        random.seed(7)
        seen = {1: set(), 2: set(), 3: set()}

        for ep in range(1, 1001):
            name, opp = sample_opponent(ep, 1000, opp_color=1, board_size=8, mode="curriculum", depth=2)
            phase = 1 if ep <= 200 else (2 if ep <= 600 else 3)
            seen[phase].add(name)
            self.assertEqual(opp.color, 1)

        self.assertEqual(seen[1], {"random", "stochastic(0.5)"})
        self.assertEqual(seen[2], {"random", "stochastic(0.25)", "heuristic", "greedy"})
        self.assertEqual(seen[3], {"random", "stochastic(0.15)", "heuristic", "greedy", "alphabeta(d=2)"})

        for fixed in ["random", "heuristic", "stochastic", "greedy", "alphabeta"]:
            name, opp = sample_opponent(50, 1000, opp_color=-1, board_size=8, mode=fixed, depth=2)
            self.assertEqual(name, fixed)
            self.assertEqual(opp.color, -1)


if __name__ == "__main__":
    unittest.main()
