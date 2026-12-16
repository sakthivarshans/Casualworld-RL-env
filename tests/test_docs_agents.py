"""The example in docs/AGENTS.md runs as written (Part 8 done-criterion)."""

import re
from pathlib import Path

DOC = Path(__file__).resolve().parents[1] / "docs" / "AGENTS.md"


def test_agents_doc_example_runs(capsys: object) -> None:
    text = DOC.read_text(encoding="utf-8")
    m = re.search(r"<!-- run: agent-example -->\s*```python\n(.*?)```", text, re.DOTALL)
    assert m, "example block not found"
    namespace: dict[str, object] = {}
    exec(compile(m.group(1), str(DOC), "exec"), namespace)
    result = namespace["result"]
    card = result.scorecard  # type: ignore[attr-defined]
    assert 0.0 <= card.reward <= 1.0
    assert card.budget.invalid_actions == 0
    assert card.predict.n_answered == card.predict.n_questions
