# Agent Tools Hook (Refactor)

Python module refactor of an agent tool execution hook system.

## Requirements

- Python 3.10+ (works on 3.8+ but tested on 3.10)
- No project dependencies other than `pytest` for tests (version pinned in `run_tests`).

## Files

- `agent_tools_hook_origin.py` — original baseline implementation (unchanged).
- `agent_tools_hook.py` — refactored implementation (public APIs preserved).
- `test_agent_tools_hook_origin.py` — original tests (kept intact).
- `test_agent_tools_hook.py` — new tests that compare behaviors between origin and refactor.
- `run_tests` — helper script to create a reproducible venv and run the full test suite.

## How to reproduce

1. Make the runner executable: `chmod +x run_tests` (on Unix-like systems).
2. Run: `./run_tests`

The script will create a local virtual environment in `.venv`, install `pytest==7.4.0`, and run all tests.

## What changed (short)

- The implementation in `agent_tools_hook.py` was refactored to remove duplicated logic between sync and async flows, using helper methods for routing and execution while preserving exact public behavior, logs, exception types/messages/chaining, hook events (timing and payload), and return dict key order.

## Equivalence verification

`test_agent_tools_hook.py` includes direct comparisons of stdout, hook event sequences, return values, and exceptions (including chaining) between `agent_tools_hook_origin` and `agent_tools_hook` for key scenarios (sync/async success, bad args, tool not found, delegate failures, and hook-raising short-circuits).
