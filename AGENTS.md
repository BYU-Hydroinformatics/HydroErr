# Project Guidelines

## Python Commands

- Run inline Python snippets with `uv run python -c '...'` so they use the
  project's selected interpreter and environment.
- Use `uv run` without `--no-managed-python` for local commands; that flag is
  intended for CI.

## Validation Before Committing

CI (`.github/workflows/ci.yml`) runs Ruff lint, Ruff format check, ty type
checking, deptry dependency checking, and pytest. Run the same checks before
every commit:

- Run `uvx prek run --files <changed-paths>`, including new files. For staged
  changes, use `uvx prek run`. This runs the checks in `prek.toml`: file
  hygiene, Ruff linting and formatting, ty, and deptry.
- If a hook modifies files, review the edits and rerun prek until it passes.
  Keep the protected-branch check enabled; work on a feature branch.
- For Python or behavior changes, run `uv run pytest -q` before finishing.
  Documentation-only changes do not require pytest.
- Fix failures introduced by your changes. Report unrelated existing failures
  or unavailable checks explicitly; do not silently skip them or claim they
  passed.
