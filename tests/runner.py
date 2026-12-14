"""Minimal test runner (no pytest needed)."""

import sys
import traceback


def run_tests(namespace):
    """Run every function named test_* in `namespace` and exit 1 on failure."""
    tests = [(name, f) for name, f in namespace.items() if name.startswith("test_")]
    failed = 0
    for name, f in tests:
        try:
            f()
            print(f"  OK    {name}")
        except Exception:
            failed += 1
            print(f"  FAIL  {name}")
            traceback.print_exc(limit=1)
    print(f"{len(tests) - failed}/{len(tests)} tests passed\n")
    sys.exit(1 if failed else 0)
