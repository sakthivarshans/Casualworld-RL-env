# Connecting an agent

An agent is anything with one method, `act(observation) -> action`. Both sides are plain JSON
objects, defined in `docs/SPEC.md` §5–§6 and exported as JSON Schema from
`causalworld/episode/schemas.py` (`ACTION_ADAPTER`, `OBSERVATION_ADAPTER`). How the agent is
built does not matter. It can be a Python class, an LLM loop, or a process behind a socket
(Part 11 adds the server and MCP adapters, which wrap the same engine).

## The smallest working agent

This agent observes once, finishes, answers every exam question with a range midpoint (or the
first option, or an empty graph), and submits. It scores badly, but it is a complete agent.
`tests/test_docs_agents.py` runs this exact block.

<!-- run: agent-example -->
```python
from causalworld.agents.base import run_episode
from causalworld.episode.engine import CausalWorldEnv


class MidpointAgent:
    def act(self, observation: dict) -> dict:
        kind = observation["type"]
        if kind == "reset":
            self.ranges = {v["name"]: v["range"] for v in observation["variables"]}
            return {"type": "observe", "n": 20}
        if kind == "exam":
            self.todo = list(observation["questions"])
        if observation["status"]["phase"] == "explore":
            return {"type": "finish"}
        if not getattr(self, "todo", None):
            return {"type": "submit"}
        q = self.todo.pop(0)
        if q["type"] == "graph":
            value = {"edges": []}
        elif q["type"] == "decide":
            value = {"option_id": q["options"][0]["option_id"]}
        else:
            lo, hi = self.ranges[q["target"]]
            value = (lo + hi) / 2
        return {"type": "answer", "question_id": q["question_id"], "value": value}


result = run_episode(CausalWorldEnv(), MidpointAgent(), seed=0)
print(result.scorecard.reward, result.scorecard.predict.skill)
```

`run_episode` resets the environment, passes each observation to `act`, and steps with the reply.
It returns the harness scorecard. To drive the loop yourself, call `env.reset(...)` and then
`env.step(action)` until `env.done`. `step` never raises: an invalid action comes back as an
`error` observation, with a code and a cost.

## Rules an agent can rely on

* An episode has two phases. During **explore** you can `observe`, `experiment` (one experiment may
  set several variables) and `finish`. During **exam** you can `answer` and `submit`.
* Questions exist only after `finish`. They are generated from a separate random stream, so they do
  not depend on what you did during explore.
* Every action costs budget, an invalid one included. Answers are final, and an unanswered question
  scores 0.
* No observation, error or state contains the hidden model.

## An LLM agent

`causalworld/agents/llm.py` holds a provider-agnostic `LLMAgent`. It needs a `ChatModel`: any
object with `complete(system, messages) -> Completion`. The Claude adapter is
`causalworld/agents/anthropic_model.py`, installed with `pip install -e .[llm]`:

```python
from causalworld.agents.anthropic_model import AnthropicChatModel
from causalworld.agents.llm import LLMAgent

agent = LLMAgent(AnthropicChatModel(effort="medium"), note="")
```

Running it calls a paid API. See `docs/STATUS.md` for cost estimates before any real run.

## Local open-weight model (Ollama)

```bash
ollama pull qwen2.5:3b
ollama serve
python -m causalworld.bench.model_check --model qwen2.5:3b --episodes 10
```
