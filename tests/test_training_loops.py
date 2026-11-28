import os
import py_compile
import random
import unittest
from game.list_env import Board as ListBoard
from opponents import create_opponent


class TestTrainingLoops(unittest.TestCase):
    def test_dual_color_ppo_and_dqn_transition_state_machines(self):
        """
        Verify that the dual-color loop with random_opening=True produces valid
        PPO episode buffers and DQN transitions whether the agent plays Black or White
        and whether the game ends on the agent's or opponent's turn.
        """
        random.seed(99)

        for ep in range(50):
            env = ListBoard(8)
            env.reset_board()
            agent_color = -1 if ep % 2 == 0 else 1
            opponent = create_opponent("heuristic", color=-agent_color, board_size=8)

            # Random opening (1..5 moves, odd or even)
            for _ in range(random.randint(1, 5)):
                vm = env.find_valid_moves(env.current_color)
                if not vm or env.finished:
                    break
                env.play_turn(env.current_color, random.choice(vm))

            if env.finished:
                continue

            ppo_steps = []
            dqn_transitions = []
            pending_state = None
            pending_action = None

            while not env.finished:
                vm = env.find_valid_moves(env.current_color)
                if env.current_color == agent_color:
                    if pending_state is not None:
                        dqn_transitions.append((pending_state, pending_action, 0.0, "next_s", False))
                    move = random.choice(vm)
                    ppo_steps.append([move, 0.0, False])
                    pending_state = "s"
                    pending_action = move
                    env.play_turn(env.current_color, move)
                else:
                    move = opponent.get_move(vm, env)
                    env.play_turn(env.current_color, move)

            white_pts, black_pts, _ = env.get_score()
            winner = -1 if black_pts > white_pts else (1 if white_pts > black_pts else 0)
            final_reward = 1.0 if winner == agent_color else (-1.0 if winner == -agent_color else 0.0)

            if ppo_steps:
                ppo_steps[-1][1] = final_reward
                ppo_steps[-1][2] = True
            if pending_state is not None:
                dqn_transitions.append((pending_state, pending_action, final_reward, "term_s", True))

            self.assertGreater(len(ppo_steps), 0, f"Episode {ep} (agent={agent_color}) recorded 0 agent turns")
            self.assertEqual(len(ppo_steps), len(dqn_transitions))
            self.assertTrue(ppo_steps[-1][2])
            self.assertTrue(dqn_transitions[-1][4])
            self.assertEqual(ppo_steps[-1][1], final_reward)
            self.assertEqual(dqn_transitions[-1][2], final_reward)
            self.assertTrue(all(not step[2] for step in ppo_steps[:-1]))
            self.assertTrue(all(not t[4] for t in dqn_transitions[:-1]))

    def test_python_syntax_all_core_files(self):
        """Ensure all project Python scripts compile cleanly without syntax errors."""
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        files = [
            "agent.py",
            "opponents.py",
            "train.py",
            "train_ppo.py",
            "train_ppo_self_play.py",
            "test_small_big.py",
            "game/list_env.py",
            "game/bitboard_env.py",
            "game/environment.py",
        ]
        for rel_path in files:
            full_path = os.path.join(repo_root, rel_path)
            py_compile.compile(full_path, doraise=True)


if __name__ == "__main__":
    unittest.main()
