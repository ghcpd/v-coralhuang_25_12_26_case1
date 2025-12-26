# Agent Tools Hook — refactor kata

⚠️ Purpose: refactor-only exercise — the refactored implementation must be behavior-identical to the baseline.

## Python

- Required: Python 3.11 (works on 3.10+; tests were validated with 3.11)

## Dependencies

- pytest==7.4.0
- pytest-asyncio==0.22.0

No other third-party packages are required.

## Files added

- `agent_tools_hook.py` — refactored implementation (behavior-preserving)
- `test_agent_tools_hook.py` — tests for the refactor + origin/refactor equivalence checks
- `README.md` — this file
- `run_tests` — cross-platform test runner
- `requirements.txt` — pinned test dependencies

The original baseline files (`agent_tools_hook_origin.py` and `test_agent_tools_hook_origin.py`) are left unchanged.

## How to run

1. Make the runner executable (Unix/macOS):

   ./run_tests

   On Windows you can run:

   python run_tests

2. The script will create an isolated virtual environment in `.venv`, install pinned test dependencies, and run the full pytest suite.

## What the tests verify

- The refactored `Agent` preserves all public APIs and observable behaviour from the baseline:
  - stdout logs (exact text & order)
  - hook events (exact objects, ordering, and timing)
  - return values (including dict key order)
  - exception types, messages, and chaining
  - sync/async semantics and delegation behavior

- The repository includes automated equivalence tests that run both the baseline (`agent_tools_hook_origin.py`) and the refactor (`agent_tools_hook.py`) against the same scenarios.

## Notes for reviewers

- This is a pure refactor: no public API or behavior changes were introduced.
- Equivalence tests will fail if any observable detail differs.

