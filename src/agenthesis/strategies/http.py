"""Strategies for generating HTTP error responses."""

from __future__ import annotations

from hypothesis import strategies as st

from agenthesis.strategies._weighted import weighted_choice

_DEFAULT_PROBABILITIES: dict[int, float] = {
    200: 0.5,
    400: 0.05,
    401: 0.05,
    403: 0.05,
    404: 0.05,
    429: 0.1,
    500: 0.1,
    502: 0.03,
    503: 0.05,
    504: 0.02,
}

_ERROR_BODIES: dict[int, list[str]] = {
    400: ['{"error": "Bad Request"}', '{"message": "Invalid parameters"}', "Bad Request"],
    401: ['{"error": "Unauthorized"}', '{"message": "Invalid API key"}', ""],
    403: ['{"error": "Forbidden"}', '{"message": "Insufficient permissions"}'],
    404: ['{"error": "Not Found"}', '{"message": "Resource does not exist"}', ""],
    429: [
        '{"error": "Rate Limited", "retry_after": 30}',
        '{"error": "Too Many Requests", "retry_after": 60}',
        '{"error": "Rate Limited", "retry_after": 300}',
    ],
    500: [
        '{"error": "Internal Server Error"}',
        "Internal Server Error",
        '{"error": "Unexpected error", "trace_id": "abc123"}',
        "",
    ],
    502: ['{"error": "Bad Gateway"}', "Bad Gateway"],
    503: [
        '{"error": "Service Unavailable"}',
        '{"error": "Service Unavailable", "retry_after": 120}',
        "",
    ],
    504: ['{"error": "Gateway Timeout"}', "Gateway Timeout", ""],
}


def http_errors(
    probabilities: dict[int, float] | None = None,
) -> st.SearchStrategy[tuple[int, str]]:
    """Generate HTTP status codes with response bodies.

    Args:
        probabilities: Mapping of status code to relative weight. Defaults to a
            realistic distribution (200 half of the time). Weights need not add
            up to 1. A weight of 0 never happens; frequencies are otherwise
            approximate, and failing examples shrink towards the first code.

    Returns:
        Tuple of (status_code, response_body).
    """
    probs = probabilities if probabilities is not None else _DEFAULT_PROBABILITIES
    codes = list(probs)
    status = weighted_choice(codes, [probs[c] for c in codes])
    return status.flatmap(
        lambda code: _BODY_STRATEGIES.get(code, _other_body(code)).map(lambda body: (code, body))
    )


def _other_body(status_code: int) -> st.SearchStrategy[str]:
    return st.sampled_from(["", f'{{"error": "HTTP {status_code}"}}'])


_BODY_STRATEGIES: dict[int, st.SearchStrategy[str]] = {
    200: st.sampled_from(['{"status": "ok"}', '{"data": []}', '{"result": "success"}']),
    **{code: st.sampled_from(bodies) for code, bodies in _ERROR_BODIES.items()},
}
