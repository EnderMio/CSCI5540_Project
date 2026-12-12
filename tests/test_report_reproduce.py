"""The final report's numbers still follow from the committed results (report/reproduce.py, without figures)."""
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ReportReproduces(unittest.TestCase):
    def test_every_number_matches_or_is_explained(self):
        r = subprocess.run([sys.executable, str(ROOT / 'report' / 'reproduce.py'), '--no-figures'],
                           capture_output=True, text=True, cwd=ROOT)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertNotIn('  DIFF  ', r.stdout)


if __name__ == '__main__':
    unittest.main()
