"""Verify preflight failure handling without compiler/GPU execution."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kernelbench.environment import _command, inspect_environment, main


class EnvironmentTests(unittest.TestCase):
    def test_missing_stack_cannot_pass_or_claim_hardware_validation(self):
        with patch("kernelbench.environment._version", return_value=None), \
             patch("kernelbench.environment.shutil.which", return_value=None), \
             patch("kernelbench.environment.Path.is_file", return_value=False):
            result = inspect_environment()
        self.assertFalse(result["preflight_ok"])
        self.assertFalse(result["runtime_validated"])
        self.assertEqual(result["reference_tasks_audited"], 0)
        self.assertEqual(result["commands"], {})

    def test_compiler_error_is_a_failed_check(self):
        with patch("kernelbench.environment._version", return_value="installed"), \
             patch("kernelbench.environment.Path.is_file", return_value=True), \
             patch("kernelbench.environment.shutil.which", return_value="/fake/gmi"), \
             patch("kernelbench.environment._command", return_value={"returncode": 1, "error": "failed"}):
            result = inspect_environment()
        self.assertFalse(result["preflight_ok"])
        self.assertFalse(result["checks"]["compiler_responds"])
        self.assertFalse(result["checks"]["driver_tool_responds"])

    def test_command_timeout_and_missing_executable_are_structured(self):
        for exc in (OSError("not found"), subprocess.TimeoutExpired(["mcc"], 15)):
            with self.subTest(exception=type(exc).__name__), \
                 patch("kernelbench.environment.subprocess.run", side_effect=exc):
                result = _command(["mcc", "--version"])
            self.assertIsNone(result["returncode"])
            self.assertIn("error", result)

    def test_cli_json_and_exit_status(self):
        result = {"preflight_ok": False, "runtime_validated": False}
        with tempfile.TemporaryDirectory() as directory, \
             patch("kernelbench.environment.inspect_environment", return_value=result), \
             patch("builtins.print"):
            output = Path(directory) / "report.json"
            self.assertEqual(main(["--output", str(output)]), 1)
            self.assertEqual(json.loads(output.read_text()), result)


if __name__ == "__main__":
    unittest.main()
