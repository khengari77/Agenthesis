"""Vulture allowlist: names vulture reports as unused that are kept on purpose.

Generate entries with `uv run vulture src/agenthesis --make-whitelist`.
Remove an entry once the code that triggers it is fixed.
"""

# Required by the context-manager protocol.
exc_type  # unused variable (src/agenthesis/intercept.py)
exc_val  # unused variable (src/agenthesis/intercept.py)
exc_tb  # unused variable (src/agenthesis/intercept.py)

# Pre-existing findings, kept until fixed:
# InvariantMetric.__call__ ignores the prediction it scores (#12).
prediction  # unused variable (src/agenthesis/integrations/dspy.py)
# on_tool_error ignores the error it receives.
error  # unused variable (src/agenthesis/integrations/langchain/callback.py)
