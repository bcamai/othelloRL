import random
import unittest
from game.list_env import Board as ListBoard
from game.bitboard_env import Board as BitBoard, BLACK, WHITE


class TestListEnvironment(unittest.TestCase):
    def test_clone_isolation(self):
        """Board.clone() must copy board rows and valid_moves independently of the original."""
        board = ListBoard(8)
        board.find_valid_moves(-1)
        cloned = board.clone()

        self.assertEqual(cloned.board, board.board)
        self.assertIsNot(cloned.board, board.board)
        self.assertIsNot(cloned.board[0], board.board[0])

        cloned.apply_move(-1, cloned.valid_moves[-1][0])
        self.assertNotEqual(cloned.board, board.board)

    def test_game_ended_refreshes_both_colors_no_short_circuit(self):
        """
        Regression test: game_ended() previously short-circuited `and`, leaving
        white's valid_moves empty on turn 1 so play_turn() gave every turn back to Black.
        """
        board = ListBoard(8)
        valid_black = board.find_valid_moves(-1)
        self.assertGreater(len(valid_black), 0)

        board.play_turn(-1, valid_black[0])
        self.assertFalse(board.finished)
        self.assertEqual(board.current_color, 1, "Turn should switch to White after Black's opening move.")
        self.assertGreater(len(board.valid_moves[1]), 0)

    def test_differential_list_vs_bitboard_play_turn(self):
        """ListBoard.play_turn must match BitBoard.play_turn 100% move-by-move across 100 random games."""
        rng = random.Random(42)

        for game_idx in range(100):
            lb = ListBoard(8)
            bb = BitBoard()

            bb_valid = bb.find_valid_move(bb.board[BLACK], bb.board[WHITE], BLACK)
            bb_color = BLACK
            bb_finished = 0
            lb_valid = lb.find_valid_moves(-1)

            colors_played = set()
            turns = 0

            while not lb.finished or not bb_finished:
                self.assertEqual(lb.finished, bool(bb_finished), f"Game {game_idx} turn {turns}: finished mismatch")
                self.assertEqual(
                    lb.current_color == 1,
                    bb_color == WHITE,
                    f"Game {game_idx} turn {turns}: color mismatch",
                )

                lb_indices = sorted((7 - r) * 8 + (7 - c) for r, c in lb_valid)
                bb_indices = [i for i in range(64) if (bb_valid >> i) & 1]
                self.assertEqual(lb_indices, bb_indices, f"Game {game_idx} turn {turns}: valid moves mismatch")

                action_idx = rng.choice(bb_indices)
                colors_played.add(lb.current_color)

                row = 7 - (action_idx // 8)
                col = 7 - (action_idx % 8)
                lb.play_turn(lb.current_color, (row, col))
                lb_valid = lb.find_valid_moves(lb.current_color)

                bb.board[BLACK], bb.board[WHITE], bb_valid, bb_color, bb_finished = bb.play_turn(
                    bb.board[BLACK], bb.board[WHITE], bb_color, 1 << action_idx
                )
                turns += 1

            self.assertEqual(colors_played, {-1, 1}, f"Game {game_idx}: both colors must take turns")
            w_l, b_l, _ = lb.get_score()
            w_b = bb.get_score(bb.board[WHITE])
            b_b = bb.get_score(bb.board[BLACK])
            self.assertEqual((w_l, b_l), (w_b, b_b), f"Game {game_idx}: final score mismatch")


if __name__ == "__main__":
    unittest.main()
