"""Public integrity test over versioned aggregate CSVs."""

from pathlib import Path
import unittest

from aac.verify import verify_results_tree


class TestResultsIntegrity(unittest.TestCase):
    def test_versioned_results_tree(self):
        results_dir = Path(__file__).resolve().parents[1] / "results"
        if not (results_dir / "prognosis/screening.csv").exists():
            self.skipTest("Aggregate results have not been generated yet")
        verify_results_tree(results_dir, require_vision=True)


if __name__ == "__main__":
    unittest.main()
