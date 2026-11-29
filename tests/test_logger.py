import json
import os
import tempfile
import unittest
from logger import RunLogger, get_curriculum_phase, sanitize_name


class TestRunLogger(unittest.TestCase):
    def test_sanitize_name(self):
        self.assertEqual(sanitize_name("models/othello ppo.pth"), "models_othello_ppo.pth")
        self.assertEqual(sanitize_name("   "), "default")
        self.assertEqual(sanitize_name("curriculum"), "curriculum")

    def test_get_curriculum_phase(self):
        self.assertEqual(get_curriculum_phase(1, 1000), 1)
        self.assertEqual(get_curriculum_phase(200, 1000), 1)
        self.assertEqual(get_curriculum_phase(201, 1000), 2)
        self.assertEqual(get_curriculum_phase(600, 1000), 2)
        self.assertEqual(get_curriculum_phase(601, 1000), 3)
        self.assertEqual(get_curriculum_phase(1000, 1000), 3)

    def test_train_logger_writes_valid_json(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            logger = RunLogger(
                category="train",
                run_type="ppo",
                label="curriculum",
                config={"episodes": 100, "board_size": 8},
                base_dir=tmpdir,
            )
            logger.log_train(episode=100, phase=1, win_rate_last_100=55.0)
            logger.log_eval(episode=100, vs_random=70.0, vs_heuristic=35.0)
            path = logger.save(status="completed")

            self.assertTrue(os.path.exists(path))
            self.assertEqual(os.path.dirname(path), os.path.join(tmpdir, "train"))
            self.assertTrue(os.path.basename(path).startswith("ppo_curriculum_"))
            self.assertTrue(path.endswith(".json"))

            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)

            self.assertEqual(data["category"], "train")
            self.assertEqual(data["run_type"], "ppo")
            self.assertEqual(data["label"], "curriculum")
            self.assertEqual(data["status"], "completed")
            self.assertEqual(data["config"]["episodes"], 100)
            self.assertEqual(len(data["train_history"]), 1)
            self.assertEqual(len(data["eval_history"]), 1)
            self.assertEqual(data["eval_history"][0]["vs_random"], 70.0)
            self.assertGreaterEqual(data["duration_sec"], 0.0)

    def test_eval_logger_writes_results(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            logger = RunLogger(
                category="eval",
                run_type="small_big",
                label="othello_ppo_gnn",
                config={"sizes": [8, 10]},
                base_dir=tmpdir,
            )
            logger.add_result({"board_size": 8, "opponent": "random", "winrate": 80.0})
            path = logger.save(status="interrupted")

            self.assertEqual(os.path.dirname(path), os.path.join(tmpdir, "eval"))
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)

            self.assertEqual(data["status"], "interrupted")
            self.assertEqual(len(data["results"]), 1)
            self.assertEqual(data["results"][0]["winrate"], 80.0)

    def test_invalid_category_raises(self):
        with self.assertRaises(ValueError):
            RunLogger(category="unknown", run_type="ppo", label="x", config={})


if __name__ == "__main__":
    unittest.main()
