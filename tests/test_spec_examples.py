"""Every JSON example in docs/SPEC.md must validate against the schema it is labelled with.

An example is a fenced ```json block directly preceded by ``<!-- example: ModelName -->``.
This keeps the spec and the code from drifting apart.
"""

import json
import re
from pathlib import Path

import pytest
from pydantic import BaseModel

from causalworld.episode import schemas as episode_schemas
from causalworld.feedback import schemas as feedback_schemas

SPEC = Path(__file__).resolve().parent.parent / "docs" / "SPEC.md"
PATTERN = re.compile(r"<!-- example: (\w+) -->\s*```json\n(.*?)```", re.DOTALL)
MODELS: dict[str, type[BaseModel]] = {
    **episode_schemas.EXAMPLE_MODELS,
    **feedback_schemas.EXAMPLE_MODELS,
}


def _examples() -> list[tuple[str, str]]:
    return [(m.group(1), m.group(2)) for m in PATTERN.finditer(SPEC.read_text(encoding="utf-8"))]


def test_spec_has_examples_for_every_model() -> None:
    labelled = {name for name, _ in _examples()}
    assert labelled == set(MODELS), (
        f"missing: {set(MODELS) - labelled}, unknown: {labelled - set(MODELS)}"
    )


@pytest.mark.parametrize(("name", "body"), _examples(), ids=lambda v: v if len(v) < 40 else "")
def test_spec_example_validates(name: str, body: str) -> None:
    model = MODELS[name]
    parsed = model.model_validate_json(body)
    assert model.model_validate(json.loads(parsed.model_dump_json())) == parsed
