"""Standalone unittest worker for authored scoring tests; no simulation launch."""

import importlib.util
import json
from pathlib import Path
import sys
import unittest


def main():
    request = json.loads(Path(sys.argv[1]).read_text())
    root = Path(request["runtime"])
    sys.path.insert(0, str(root))
    suite = unittest.TestSuite()
    for index, name in enumerate(request["test_files"]):
        spec = importlib.util.spec_from_file_location(f"authored_rule_test_{index}", root / name)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(module))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    report = {
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "skipped": len(result.skipped),
        "expected_failures": len(result.expectedFailures),
        "unexpected_successes": len(result.unexpectedSuccesses),
    }
    Path(request["output"]).write_text(json.dumps(report, indent=2))
    return 0 if result.wasSuccessful() and result.testsRun else 1


if __name__ == "__main__":
    raise SystemExit(main())
