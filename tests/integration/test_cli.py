import json
import tempfile
import unittest
from pathlib import Path

from rpfm.cli import main


class CLITests(unittest.TestCase):
    def test_toy_benchmark_writes_real_probabilities(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "toy.json"
            code = main(["benchmark", "--toy", "--output", str(output)])
            self.assertEqual(code, 0)
            payload = json.loads(output.read_text(encoding="utf-8"))
            self.assertAlmostEqual(payload["inference"]["total_probability"], 1.0)
            self.assertAlmostEqual(payload["alpha_qc"]["retained_mass"], 0.98)


if __name__ == "__main__":
    unittest.main()

