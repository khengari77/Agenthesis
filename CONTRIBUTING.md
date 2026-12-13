# Contributing to Agenthesis

Thanks for helping. This page covers how to set up, what CI checks, and how
pull requests are reviewed.

## Setup

Agenthesis uses [uv](https://docs.astral.sh/uv/) and Python 3.12 or newer.

```bash
git clone https://github.com/khengari77/agenthesis
cd agenthesis
uv sync --locked --all-extras
uv run pre-commit install   # optional: run the checks on every commit
```

`uv.lock` pins every dependency, the check tools included, so CI and your
machine run the same versions. Commit it whenever you change dependencies
(`uv lock`). Dependabot proposes weekly updates to the lock and to the pinned
GitHub Actions.

## Checks

Every push and pull request to `main` runs these jobs, and the workflow also
runs weekly so new security advisories show up without a push. Every job is
expected to pass before a PR is merged.

| Check | Command | What it covers |
|-------|---------|----------------|
| Lint and format | `uv run ruff check .` and `uv run ruff format --check .` | Style, imports, common bugs, formatting |
| Type check | `uv run mypy` | Types in `src/agenthesis` |
| Tests | `uv run pytest` | Full suite on Python 3.12 and 3.13, with all extras installed |
| Tests without optional extras | `uv sync --no-default-groups --group test`, then `uv run pytest` | The core install; tests that need an extra must skip, not fail |
| Tests with lowest declared versions | `uv sync --resolution lowest-direct --all-extras` (no `--locked`), then `uv run pytest` | The minimum versions in `pyproject.toml` really work |
| Examples import and collect | `uv sync --all-extras --group examples`, then `uv run pytest examples --collect-only` | Every example imports |
| Dependency audit | `pip-audit` over `uv export --all-extras --all-groups` | Known vulnerabilities in locked packages |
| CI passed | | Passes only when every job above succeeded |

Any warning raised during the tests fails the run (`filterwarnings = ["error"]`).
If a warning can't be fixed, silence that one warning in `pyproject.toml` with
a comment saying why.

`pytest-randomly` is installed but switched off (`-p no:randomly` in
`addopts`) until test state stops leaking between tests (#1). Once that's
fixed, shuffled order becomes the default. To try it now:
`uv run pytest -p randomly`.

Run them locally before you push:

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest
```

`uv run ruff check --fix .` and `uv run ruff format .` fix most lint and
formatting findings for you.

### Baselines

Some files predate these checks. `pyproject.toml` lists them in three
baselines: `[tool.ruff.lint.per-file-ignores]`, `[tool.ruff.format] exclude`
and the `[[tool.mypy.overrides]]` blocks. New files and new code are held to
the full rules.

The baselines should only shrink. When you clean a listed file, remove its
entry in the same PR. Please don't add new entries to get a PR passing. Fix
the finding, or explain in the PR why it can't be fixed.

Reformatting a whole file touches many lines and conflicts easily with other
open work, so put reformats in their own PR rather than mixing them into a
behaviour change.

## Pull requests

- Branch from `main`. Name branches by purpose, for example
  `fix/02-per-example-invariants` or `feat/http-strategies`.
- Keep each PR to one change. Link the issue it closes.
- Add or update tests for any change in behaviour. Bug fixes should come with
  a test that fails without the fix.
- Update `README.md` when the public API changes.
- Fill in the PR template.
- Write commit messages in the imperative ("Scope invariant state per test"),
  with a short summary line and a body that says why when it isn't obvious.

## Review and merging

Every PR is expected to pass CI and gets the maintainer's review. Only the
maintainer merges into `main`.
