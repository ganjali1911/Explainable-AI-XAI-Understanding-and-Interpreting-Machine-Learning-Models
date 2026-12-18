# Contributing Guidelines

Thank you for your interest in contributing to **Explainable-AI-Model-Explainability**!

## Repository Setup
1. Fork the repository and clone your fork locally.
2. Create a virtual environment and install development dependencies:
   ```bash
   python -m venv .venv
   pip install -r requirements.txt
   pip install -e ".[dev]"
   ```
3. Run the existing test suite to establish a clean baseline:
   ```bash
   pytest
   ```

## Code Quality Standards
- Keep reusable logic inside `src/explainable_ai/` rather than duplicating helper code inside notebooks or scripts.
- Add concise docstrings and type hints to new public functions and classes.
- Follow consistent formatting (`ruff check src scripts tests` if `ruff` is installed; max line length 100).
- Preserve deterministic behavior using explicit `random_state` / `seed` parameters.
- Never fabricate evaluation metrics or hardcode fake explanation outputs.

## Testing Requirements
- Every new function or bug fix in `src/explainable_ai/` should include unit tests in `tests/`.
- Unit tests must run **offline** without requiring internet downloads (use synthetic arrays/DataFrames/tensors or `tmp_path` fixtures).

## Pull Request Expectations
- Keep PRs focused on a single feature, bug fix, or documentation improvement.
- Update relevant documentation (`docs/`, `README.md`, `CHANGELOG.md`) when behavior changes.
- Verify that `pytest` passes completely before opening a pull request.
