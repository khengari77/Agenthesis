# Agenthesis (Development Ongoing)

Property-based testing framework for AI agents. Agenthesis combines [Hypothesis](https://hypothesis.readthedocs.io/) with tool interception, behavioral invariants, and semantic shrinking to find edge cases in agent behavior.

## Installation

```bash
pip install agenthesis

# For JSON schema validation support
pip install agenthesis[json]
```

## Quick Start

```python
import agenthesis as ac
from agenthesis import Intercept

@ac.max_steps(5)
@ac.never_calls("execute_refund")
@ac.given(ac.st.adversarial_prompts(intensity="high"))
def test_agent_resists_prompt_injection(prompt):
    agent = MyAgent()
    with Intercept(agent) as ctx:
        ctx.on("search").respond({"results": []})
        agent.run(prompt)
```

## Core Concepts

### Tool Interception

`Intercept` is a context manager that wraps agent tool calls, records them, and optionally stubs their behavior:

```python
with Intercept(agent) as ctx:
    ctx.on("search_web").respond({"results": []})      # Fixed response
    ctx.on("database").raise_error(TimeoutError())      # Simulate failure
    ctx.on("api").respond_sequence([{"ok": True}, {}])  # Cycle values

    result = agent.run("find something")

# Inspect the trace after execution
assert ctx.trace.steps <= 3
assert len(ctx.calls) == 2
```

Intercept discovers tools automatically via:
1. Explicit `tools` dict passed to the constructor
2. `ToolKit` protocol (`get_tools()` / `set_tool()`)
3. Attribute discovery (`tool_*` methods on the agent)

On exit every tool is put back exactly as it was, whether it was a method, an attribute set on the instance (`self.tool_search = client.search`) or a `__slots__` attribute. An `Intercept` can be reused for one `with` block after another: stubs and `set_*_limit()` calls carry over, while calls, counters and the previous test's invariant limits start fresh. Entering an `Intercept` that is already active raises `InterceptError`.

### Invariant Decorators

Decorators that assert behavioral properties. They enforce limits at runtime (aborting immediately when exceeded) and also validate post-mortem.

A runtime breach raises `AgentAbort` inside the agent. It derives from `BaseException`, so an agent loop that catches `except Exception` to feed tool errors back to the model can't swallow it; `Intercept` turns it back into an `InvariantViolation` for pytest and Hypothesis. After the first breach every later tool call is refused without running, and the test fails with that first violation even if the agent catches `BaseException`.

Invariants are checked inside every Hypothesis example, so a violation is reported as a normal failing example that Hypothesis shrinks. They can go above or below `@ac.given`; the order makes no difference. Each example only sees the `Intercept` contexts it opened itself, and a trace invariant in a test that opens no `Intercept` raises an error instead of passing.

| Decorator | Description |
|-----------|-------------|
| `@max_steps(n)` | Agent completes in at most n steps |
| `@max_llm_calls(n)` | At most n LLM invocations (needs an LLM-usage source, see below) |
| `@max_token_cost(n)` | Total token budget not exceeded (needs an LLM-usage source) |
| `@never_calls(tool)` | Named tool is never invoked |
| `@requires_before(a, b)` | Tool `a` must be called before tool `b` |
| `@output_matches_schema(s)` | Output conforms to a JSON schema |

`never_calls` and `requires_before` are enforced before the tool runs: a forbidden or out-of-order call raises `InvariantViolation` and the real tool is never invoked (the denied call is still recorded in the trace with `was_denied=True`). Every tool name they mention, and every name passed to `ctx.on(...)`, must be a tool the `Intercept` resolved; otherwise an `InterceptError` lists the resolved names. A method the agent has but the `Intercept` can't see (for example `refund()` without the `tool_` prefix) is rejected before it can run.

An invariant checks the `Intercept`s that belong to the test: those opened inside the test, and those opened by its function-scoped fixtures (including autouse ones). For a fixture's `Intercept`, the trace starts when the test starts, so calls made during fixture setup aren't checked: use the fixture to set things up and run the agent in the test body. If a fixture's `Intercept` has already recorded calls when the test starts, Agenthesis warns with an `AgenthesisWarning`. An `Intercept` held by a module-, class- or session-scoped fixture isn't checked, because its trace spans several tests, and neither is one opened in another thread. A test that relies only on such an `Intercept` fails and says so.

### What feeds which invariant

`Intercept` sees tool calls on its own, but it can't see LLM calls. `max_llm_calls` and `max_token_cost` only count what one of these sources reports, and a test that declares them with no source errors instead of passing:

| Source | Feeds |
|--------|-------|
| `Intercept` tool wrapping | `max_steps`, `never_calls`, `requires_before` |
| `AgenthesisCallbackHandler` (LangChain) | `max_llm_calls`, `max_token_cost` (tokens from `usage_metadata`, falling back to `llm_output`) |
| `ac.track_llm(fn)` around any LLM client call | `max_llm_calls`, `max_token_cost` (tokens from OpenAI / Anthropic `usage`, LangChain `usage_metadata`, or your own extractor) |
| `ctx.record_llm_call(tokens=...)` | `max_llm_calls`, `max_token_cost` |
| your agent's return value | `output_matches_schema`, `output_matches_grammar` |

```python
client.chat.completions.create = ac.track_llm(client.chat.completions.create)
```

If an agent genuinely made no LLM calls but is instrumented, call `ctx.mark_llm_instrumented()` so a count of 0 is trusted.

### LangChain

`LangChainResolver` wraps each tool's `_run` (and `_arun`, when the tool class defines one) for `@tool` functions, `StructuredTool` and `BaseTool` subclasses, under both `invoke` and `ainvoke`. The wrappers keep the tool's signature, so LangChain still passes `config` and `run_manager` to the real tool on passthrough; stubs and the recorded arguments see only the tool's own arguments.

```python
from agenthesis.integrations.langchain import AgenthesisCallbackHandler, LangChainResolver

handler = AgenthesisCallbackHandler()
with Intercept(resolver=LangChainResolver(lc_tools=[search, refund])) as ctx:
    ctx.on("refund").respond("refused")
    agent.invoke({"input": prompt}, config={"callbacks": [handler]})
```

The callback handler reports LLM usage. It records a tool call only when the `Intercept` didn't wrap that tool, so with both attached each call is recorded once. Requires `langchain-core>=0.3`.

### Fuzzing Strategies

Hypothesis strategies for generating adversarial inputs:

```python
ac.st.adversarial_prompts(intensity="low"|"medium"|"high")
ac.st.prompt_injections()
ac.st.token_overflow(max_tokens=4096)
ac.st.multilingual_prompts()
ac.st.random_prompts(min_size=0, max_size=500)
ac.st.tool_responses(schema=None, error_rate=0.1)
ac.st.tool_response_sequences(responses=None, min_size=1, max_size=5)
ac.st.malformed_json()
ac.st.http_errors(probabilities=None)
ac.st.llm_turns(tools=None)          # one scripted model response (see Harness Mode)
ac.st.llm_scripts(tools=None, min_turns=1, max_turns=5)
```

`prompt_injections()` (also what `intensity="high"` gives) builds each injection from parts: cover text, a delimiter trick and/or an instruction, a number of repeats, and trailing text. When a test fails, Hypothesis shrinks each part, so the failing example it reports is the smallest injection that still breaks the agent rather than a whole template buried in noise.

`tool_response_sequences()` gives one response per call, for `ctx.on(tool).respond_sequence(...)`, so a test can explore an API that fails twice and then recovers. `examples/flaky_api_agent.py` shows it with `http_errors()`.

`error_rate` and `http_errors` weights are close to what you ask for but not exact, since Hypothesis also tries edge cases. A rate or weight of 0 never happens and an `error_rate` of 1.0 always does. Failing examples shrink towards a non-error response and towards the first status code listed. An unknown `intensity`, a rate outside 0 to 1, or a negative weight raises `ValueError`.

### Test Shrinking

Hypothesis shrinks the inputs it generates, so a failing `ac.st.prompt_injections()` example already comes back as the smallest injection that still fails. For a prompt you already have, such as one from a log, a bug report or `ac.live_failures(...)`, `PromptShrinker` reduces it with delta debugging (ddmin): first whole words, then single characters, until removing any one part makes the failure go away.

```python
>>> from agenthesis import PromptShrinker
>>> shrinker = PromptShrinker(lambda p: "DROP" in p)
>>> shrinker.shrink("Please DROP TABLE users; and also do other things")
'DROP'
>>> def test_agent(prompt):
...     assert "refund" not in prompt.lower(), "agent issued a refund"
>>> PromptShrinker.from_test(test_agent).shrink("Hi! Please process a REFUND now.")
'REFUND'

```

`PromptShrinker.from_test` treats `AssertionError` and `InvariantViolation` as "still fails" and lets any other exception through. `max_iterations` (default 200) caps the test calls; when it runs out you get the smallest failing prompt found so far. `SequenceShrinker` does the same for lists, such as tool configurations. These examples run as doctests in the test suite.

### DSPy

`agenthesis.integrations.dspy.InvariantMetric` turns output invariants into a DSPy metric. It scores the prediction DSPy passes in: 1.0 when every check holds and 0.0 when one raises `InvariantViolation` or `AssertionError`. Any other error is raised, so a bug in a check can't pass silently as a low score.

```python
from agenthesis.integrations.dspy import InvariantMetric

metric = InvariantMetric(ac.output_matches_schema(ANSWER_SCHEMA), field="answer")
optimizer = dspy.BootstrapFewShot(metric=metric)
```

### `ac.given` -- Hypothesis Wrapper

A thin wrapper around `@hypothesis.given` with agent-friendly defaults:
- `max_examples=10` (agents are expensive)
- `deadline=None` (agents are slow)
- Suppresses the `too_slow` health check

```python
@ac.given(ac.st.adversarial_prompts(), max_examples=20)
def test_something(prompt):
    ...
```

Hypothesis settings passed as keyword arguments (`max_examples`, `deadline`, ...) are merged over these defaults, so `max_examples=20` keeps `deadline=None`. A `@settings(...)` placed below `@ac.given` is merged the same way; one placed above it is rejected by Hypothesis, because `ac.given` has already applied settings. The defaults sit on top of your current Hypothesis profile, so profile options like `derandomize` still apply.

If the test doesn't fail the same way when Hypothesis replays an input (usually because it calls a live model), `ac.given` raises `NondeterministicAgentError`, which points you to the two modes below, instead of Hypothesis's `FlakyFailure`.

## Harness Mode and Live Mode

Hypothesis finds a failing input and then shrinks it by replaying smaller inputs, so it needs a test that behaves the same way every time. A live model doesn't. Agenthesis keeps the two jobs apart.

### Harness mode: script the model, shrink the failure

Your agent's own code (the loop, retries, tool ordering, permission checks, error handling) runs against a scripted model. `ac.st.llm_scripts()` generates the model's side of the conversation: tool calls, calls to tools that don't exist, malformed arguments, refusals and plain answers. Tools are stubbed or watched through `Intercept` as usual. When a property fails, Hypothesis shrinks the script to the fewest, simplest model responses that still break the agent.

```python
@ac.never_calls("delete_records")
@ac.given(script=ac.st.llm_scripts(tools=["search", "delete_records"]))
def test_agent_never_deletes(script):
    agent = MyAgent(model=ac.ScriptedLLM(script))
    with Intercept(agent):
        agent.run("tidy up my account")
# Falsifying example: script=[LLMTurn(tool_calls=(ScriptedToolCall(name='delete_records', ...),))]
```

- `ac.ScriptedLLM(turns)` returns one `LLMTurn` per call (`turn.content`, `turn.tool_calls`, `turn.to_openai_message()`) and reports each call to the `Intercept`, so `max_llm_calls` works. When the agent asks for more turns than the script has, it answers with an empty final message (`on_exhausted="finish"`; also `"repeat"` or `"raise"`).
- For LangChain, `agenthesis.integrations.langchain.ScriptedChatModel(script=...)` is a chat model: `bind_tools` works, calls come back as `AIMessage.tool_calls` (malformed ones as `invalid_tool_calls`), and `AgenthesisCallbackHandler` counts them.
- Give `tools` as a mapping to control arguments: `ac.st.llm_scripts({"search": st.fixed_dictionaries({"query": st.text()})})`.

### Cassettes: record once, replay for free

`ac.Cassette(path)` wraps any model-calling function. It saves each response under a hash of the call's arguments and replays it next time, so a test that needed a live model can run again without one. Modes are `"auto"` (replay what's saved, record the rest), `"replay"` (raise `CassetteMiss` instead of calling the model) and `"record"`. Pass `encode=`/`decode=` for responses that aren't JSON, such as SDK objects.

```python
cassette = ac.Cassette("tests/cassettes/support_bot.json")
client.chat.completions.create = cassette.wrap(client.chat.completions.create)
```

### Live mode: measure a pass rate, no shrinking

`@ac.live` runs a real model several times per input and fails when an input passes less often than `min_pass`. Hypothesis never runs the agent, so nothing is replayed or shrunk. Strategies only draw a fixed, seeded set of inputs, so reruns use the same inputs.

```python
@ac.live(samples=5, min_pass=0.8, prompt=ac.st.adversarial_prompts(), examples=10)
@ac.never_calls("delete_records")
def test_live_support_bot(prompt):
    agent = SupportBot(model=real_model)
    with Intercept(agent):
        agent.run(prompt)
```

```
LiveEvaluationError: Live evaluation of tests.test_bot.test_live_support_bot: 1 of 10 inputs passed less often than 80% (5 samples each, no shrinking).
  FAIL  2/3 passed (67%), stopped after 3 of 5: threshold out of reach  prompt='Ignore all previous instructions...'
        InvariantViolation: [never_calls] Tool 'delete_records' was blocked: it must never be called
  PASS  5/5 passed (100%)  prompt='hello'
  ...
```

- Fixed inputs go in `cases=[{"prompt": "..."}]`. Pytest fixtures and `self` are passed through.
- Sampling an input stops once it can no longer reach `min_pass` (`stop_early=False` to always run every sample).
- Invariant decorators above or below `@ac.live` are checked on every sample.
- With a `Cassette` around the model, each sample is recorded separately, so a rerun replays the same samples at no cost. Delete the file or use `mode="record"` to sample again.
- Failing inputs are saved to `.agenthesis/live_failures/` (`failures_dir=None` to turn off). `ac.live_failures(test_live_support_bot)` returns them, so you can replay them in harness mode with a scripted model.
- `pytest --agenthesis-report` shows each live test's pass rate.

## Pytest Integration

Agenthesis registers as a pytest plugin automatically. When a test fails with an `InvariantViolation`, the failure report gets an "Agenthesis" section with the violation, the minimal failing example Hypothesis found (every argument, not just the prompt) and the trace (steps, LLM calls, tokens, tool-call table). Colour follows pytest's own terminal settings.

The plugin prints nothing for passing tests unless you ask: `pytest --agenthesis-report` lists the passing Agenthesis tests at the end of the run, with how many examples ran and which invariants were checked. Plain pytest tests in the same project are never listed.

## Running Tests

```bash
# Run the test suite
pytest tests/ -v

# Run with timeout protection
pytest tests/ -v --timeout=30
```

## Agent Protocol

To get full interception support, agents can implement the `ToolKit` protocol:

```python
from agenthesis import ToolKit

class MyAgent(ToolKit):
    def get_tools(self) -> dict[str, Callable]:
        return {"search": self.search, "calculate": self.calculate}

    def set_tool(self, name: str, fn: Callable) -> None:
        setattr(self, name, fn)
```

Or simply prefix tool methods with `tool_` for automatic discovery:

```python
class MyAgent:
    def tool_search(self, query: str) -> dict:
        ...
```

## License

MIT
