import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = "mlx-community/Qwen2.5-3B-Instruct-8bit"


class DefaultModelTest(unittest.TestCase):
    def test_every_default_is_the_same_8_bit_model(self):
        for name in ("configs/lora_config.yaml", "scripts/self_improve.py", "scripts/overnight.sh", "CLAUDE.md"):
            text = (ROOT / name).read_text(encoding="utf-8")
            self.assertIn(MODEL, text, name)
            self.assertNotIn("Qwen2.5-3B-Instruct-4bit", text, name)


if __name__ == "__main__":
    unittest.main()
