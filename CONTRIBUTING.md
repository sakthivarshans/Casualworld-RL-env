# Contributing to CausalWorld

## Development setup

```bash
python -m venv .venv
.venv/Scripts/activate  # Windows
pip install -e .[dev]
```

## Checks

```bash
python -m ruff check .
python -m ruff format --check .
python -m mypy
python -m pytest
```

## Rules

- Dev salt is public; eval salt is in secrets/ (git-ignored).
- Do not commit secrets/ or *.salt files.
- All design decisions go in SPEC.md before code.
- No placeholders or fake results.
