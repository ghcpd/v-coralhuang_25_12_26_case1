# Agent Tools Hook — Refactor Kata

This repository contains a refactored implementation of an Agent tool-execution module and a comprehensive pytest suite that verifies behavior-equivalence with the original implementation.

Requirements
- Python: 3.8+
- Dependencies: pytest==7.4.0, pytest-asyncio==0.21.0

Files added/modified
- `agent_tools_hook.py` — refactored implementation (public API preserved)
- `agent_tools_hook_origin.py` — original (unchanged)
- `test_agent_tools_hook_origin.py` — original tests (unchanged)
- `test_agent_tools_hook.py` — new tests including origin↔refactor comparisons
- `run_tests` — environment setup + test runner
- `README.md` — this file

How to run
1. Make the test runner executable (Unix/macOS):
   chmod +x ./run_tests
2. Run the single command to create a reproducible environment and run all tests:
   ./run_tests

What `run_tests` does
- Creates an isolated virtual environment in `.venv`
- Installs `pytest==7.4.0` into that environment
- Runs the full pytest suite (both baseline and refactored tests)

Why this refactor is safe
- Public API methods `Agent.handle` and `Agent.handle_async` are unchanged.
- Event hook calls, printed logs, exception types/messages/chaining, and return values (including key order) are preserved exactly.
- The test-suite includes comparison tests that assert byte-for-byte equivalence of stdout, events, return values and exception chaining between the original and refactored implementations.

License
MIT-style (exercise repository)
