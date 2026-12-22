"""Offline CLI smoke tests; runnable separately from the integration fixture suite."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "demo_eval.py"


class OfflineDemoTest(unittest.TestCase):
    def run_demo(self, *args: str) -> tuple[int, dict]:
        result = subprocess.run(
            [sys.executable, str(SCRIPT), *args],
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            capture_output=True,
            text=True,
            check=False,
        )
        return result.returncode, json.loads(result.stdout)

    def test_baseline_passes_without_evidence_leak(self) -> None:
        code, report = self.run_demo()
        self.assertEqual(code, 0)
        self.assertEqual(report["mode"], "synthetic_fixture_only")
        self.assertEqual(report["gate"], "pass")
        self.assertEqual(report["candidate"]["supported"]["valid_evidence_ids"], ["returns"])
        self.assertEqual(report["candidate"]["unsupported"]["citation_verdict"], "refuse")
        self.assertEqual(report["candidate"]["unsupported"]["refuse_correctness"], 1.0)

    def test_demo_accounts_require_explicit_development_confirmation(self) -> None:
        result = subprocess.run(
            [sys.executable, str(SCRIPT.with_name("seed_demo.py"))],
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("--confirm-development", result.stderr)

    def test_injected_regression_blocks_release(self) -> None:
        code, report = self.run_demo("--regression")
        self.assertEqual(code, 1)
        self.assertEqual(report["gate"], "fail")
        self.assertEqual(
            {row["metric"] for row in report["regressions"]},
            {"recall_at_1", "citation_validity"},
        )


if __name__ == "__main__":
    unittest.main()
