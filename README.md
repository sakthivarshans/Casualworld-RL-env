# CausalWorldEnv (working name)

An environment where AI agents discover cause and effect by experimenting, are examined on the
same hidden world, and can learn from feedback. Status: Parts 1–9 built and tested at level L1;
the Part 10 pilot is ready and waits for approval of its cost. Details: [docs/STATUS.md](docs/STATUS.md).

* Specification: [docs/SPEC.md](docs/SPEC.md) · related work: [docs/RELATED.md](docs/RELATED.md)
* Connecting your own agent: [docs/AGENTS.md](docs/AGENTS.md)
* Optional Claude API adapter: `pip install -e ".[llm]"`

## Development

```
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"   # Windows; use .venv/bin/python elsewhere
python -m ruff check . && python -m ruff format --check . && python -m mypy && python -m pytest
```

Note: "CausalWorld" is already the name of a robotics benchmark (Ahmed et al. 2020); rename before release.

## Research question

Does **counterfactual experiment replay** (arm E) teach a causal skill that transfers to unseen graph shapes better than a written procedure (arm D)? A negative result will be published.
