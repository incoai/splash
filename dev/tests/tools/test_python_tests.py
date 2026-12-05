import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from dev.tools import python_tests

ROOT = Path(__file__).resolve().parents[3]

PASSING = """import unittest

class Passing(unittest.TestCase):
    def test_one(self):
        pass

    def test_two(self):
        pass

    @unittest.skip("skipped")
    def test_skipped(self):
        pass
"""

FAILING = """import unittest

class Failing(unittest.TestCase):
    def test_passes(self):
        pass

    def test_fails(self):
        self.assertEqual(1, 2, "the failing module's own message")
"""


class PythonTestsTests(unittest.TestCase):
    def tree(self, files):
        """A checkout's root holding `files`, a package `suite` and below."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        for name, text in files.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        return root

    def run_tool(self, root, *arguments):
        return subprocess.run(
            [sys.executable, ROOT / "dev/tools/python_tests.py", *arguments],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=120,
        )

    def test_finds_what_discovery_finds(self):
        root = self.tree(
            {
                "suite/__init__.py": "",
                "suite/test_top.py": "",
                "suite/helper.py": "",
                "suite/package/__init__.py": "",
                "suite/package/test_inner.py": "",
                "suite/plain/test_not_a_package.py": "",
                "suite/package/test-not-a-name.py": "",
            }
        )
        found = python_tests.modules(root / "suite", "test_*.py")
        self.assertEqual(
            [path.relative_to(root).as_posix() for path in found],
            ["suite/test_top.py", "suite/package/test_inner.py"],
        )
        self.assertEqual(
            python_tests.module_name(Path("suite/package/test_inner.py")),
            "suite.package.test_inner",
        )

    def test_a_passing_run_sums_its_modules(self):
        root = self.tree(
            {
                "suite/__init__.py": "",
                "suite/test_a.py": PASSING,
                "suite/package/__init__.py": "",
                "suite/package/test_b.py": PASSING,
            }
        )
        result = self.run_tool(root, "--jobs", "2", "--start", "suite")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("ok   suite.test_a: 3 tests in", result.stdout)
        self.assertIn("ok   suite.package.test_b: 3 tests in", result.stdout)
        self.assertIn("Ran 6 tests in 2 modules, 2 at a time", result.stdout)
        self.assertIn("(skipped=2)", result.stdout)

    def test_a_failing_module_fails_the_run_and_shows_its_output(self):
        root = self.tree(
            {
                "suite/__init__.py": "",
                "suite/test_passing.py": PASSING,
                "suite/test_failing.py": FAILING,
            }
        )
        result = self.run_tool(root, "--jobs", "1", "--start", "suite")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("FAIL suite.test_failing", result.stdout)
        self.assertIn("the failing module's own message", result.stdout)
        self.assertIn("ok   suite.test_passing: 3 tests in", result.stdout)
        self.assertIn("Ran 5 tests in 2 modules", result.stdout)
        self.assertIn("failures=1", result.stdout)
        self.assertTrue(result.stdout.rstrip().endswith("failed: suite.test_failing"))

    def test_a_module_that_does_not_import_fails_the_run(self):
        root = self.tree(
            {"suite/__init__.py": "", "suite/test_broken.py": "import nowhere\n"}
        )
        result = self.run_tool(root, "--jobs", "2", "--start", "suite")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("No module named 'nowhere'", result.stdout)

    def test_no_module_is_a_failure(self):
        root = self.tree({"suite/__init__.py": ""})
        result = self.run_tool(root, "--jobs", "2", "--start", "suite")
        self.assertEqual(result.returncode, 1)
        self.assertIn("no test modules match test_*.py in suite", result.stdout)


if __name__ == "__main__":
    unittest.main()
