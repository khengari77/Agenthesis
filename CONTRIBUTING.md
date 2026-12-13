# Contributing to Agenthesis

Thanks for helping. This page covers how to set up, what CI checks, and how
pull requests are reviewed.

## Setup

Agenthesis uses [uv](https://docs.astral.sh/uv/) and Python 3.12 or newer.

```bash
git clone https://github.com/khengari77/agenthesis
cd agenthesis
uv sync --locked --all-extras
uv run pre-commit install   # runs the static checks on every commit
```

`uv.lock` pins every dependency, the check tools included, so CI and your
machine run the same versions. Commit it whenever you change dependencies
(`uv lock`). Dependabot proposes weekly updates to the lock and to the pinned
GitHub Actions.

## Checks

Every push and pull request to `main` runs the CI workflow, and it also runs
weekly so new security advisories show up without a push. Every job is
expected to pass before a PR is merged.

| Job | What it checks | Run it locally |
|-----|----------------|----------------|
| Static analysis | Every hook in `.pre-commit-config.yaml`: file hygiene, `uv.lock` in sync, pyproject validity, deptry, ruff lint and format, codespell, strict mypy, basedpyright, vulture, actionlint and zizmor | `uv run pre-commit run --all-files` |
| Tests | The full suite with all extras, on Linux with Python 3.12, 3.13 and 3.14, and on macOS and Windows with 3.13 | `uv run pytest` |
| Coverage | Branch coverage across all test runs, which must stay at or above `fail_under` in `pyproject.toml` | `uv run coverage run -m pytest && uv run coverage combine && uv run coverage report` |
| Tests without optional extras | The core install. Tests that need an extra must skip, not fail | `uv sync --no-default-groups --group test`, then `uv run pytest` |
| Tests with lowest declared dependency versions | The minimum versions in `pyproject.toml` really work | `uv sync --resolution lowest-direct --all-extras --no-default-groups --group test`, then `uv run pytest` (this rewrites `uv.lock`; don't commit that) |
| Examples import and collect | Every example imports and its tests collect | `uv sync --all-extras --group examples`, then `uv run pytest examples --collect-only` |
| Build and check the package | The sdist and wheel build, their metadata passes `twine check`, and the suite passes against the installed wheel | `uv build --no-sources` |
| Dependency vulnerability audit | `pip-audit` over every locked package | See the `audit` job in `ci.yml` |
| CI passed | Passes only when every job above succeeded | |

Two more workflows don't gate PRs: **CodeQL** scans the Python code and the
workflows, and **Upstream dependencies** runs the tests weekly against the
newest release of every dependency, so a breaking upstream release shows up
before a user reports it.

Any warning raised during the tests fails the run (`filterwarnings = ["error"]`).
If a warning can't be fixed, silence that one warning in `pyproject.toml` with
a comment saying why.

`pytest-randomly` is installed but switched off (`-p no:randomly` in
`addopts`) until test state stops leaking between tests (#1). Once that's
fixed, shuffled order becomes the default. To try it now:
`uv run pytest -p randomly`.

### Baselines

Some code predates these checks. Its existing findings are recorded so that
only new ones fail:

- Ruff lint: the baseline entries in `[tool.ruff.lint.per-file-ignores]`
- Ruff format: `[tool.ruff.format] exclude`
- mypy (strict): `mypy-baseline.txt`, matched by file and message rather than line
- basedpyright: `.basedpyright/baseline.json`
- vulture: `vulture-allowlist.py`

New files and new code are held to the full rules. The baselines should only
shrink. When you fix a recorded finding, remove its entry in the same PR
(`uv run mypy | uv run mypy-baseline sync` and
`uv run basedpyright --writebaseline` regenerate the two type-checker files).
Please don't add new entries to get a PR passing. Fix the finding, or explain
in the PR why it can't be fixed.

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
