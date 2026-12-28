"""Run the standalone PHOTON suite in Splash's Python compatibility jobs."""

import subprocess
import sys
import unittest
from pathlib import Path


class PhotonTests(unittest.TestCase):
    def test_standalone_suite(self):
        directory = Path(__file__).resolve().parents[2] / "benchmarks" / "photon"
        # Keep standalone module imports out of the server test process.
        result = subprocess.run(
            [sys.executable, "-B", "-m", "unittest", "discover", "-v"],
            cwd=directory,
            capture_output=True,
            text=True,
            timeout=60,
        )
        output = result.stdout + result.stderr
        self.assertEqual(result.returncode, 0, output)
        self.assertRegex(output, r"Ran [1-9][0-9]* tests? in ", output)
