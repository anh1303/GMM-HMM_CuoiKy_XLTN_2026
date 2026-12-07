import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from xltn.bt3.cv import run_lock


class RunLockTest(unittest.TestCase):
    def test_contention_and_release_across_processes(self):
        child = """
import sys
from pathlib import Path
from xltn.bt3.cv import run_lock
try:
    with run_lock(Path(sys.argv[1])):
        pass
except OSError:
    sys.exit(42)
"""
        with tempfile.TemporaryDirectory() as folder:
            command = [sys.executable, "-c", child, folder]
            with run_lock(Path(folder)):
                self.assertEqual(subprocess.run(command, timeout=45).returncode, 42)
            self.assertEqual(subprocess.run(command, timeout=45).returncode, 0)
            with run_lock(Path(folder)):
                pass
