"""Rich terminal reporting for Agenthesis test results."""

from __future__ import annotations

import io
from typing import TYPE_CHECKING, Any

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

if TYPE_CHECKING:
    from agenthesis.types import InvariantViolation

# Rich detects whether stderr is a terminal; colour is never forced.
console = Console(stderr=True)


def _failure_renderables(
    test_name: str,
    violation: InvariantViolation,
    shrunk_input: Any | None,
    failing_example: str | None,
) -> list[Any]:
    trace = violation.trace
    title = Text(f" INVARIANT VIOLATION: {violation.invariant} ", style="bold white on red")

    lines: list[str] = [
        f"[bold]Test:[/bold] {escape(test_name)}",
        f"[bold]Violation:[/bold] {escape(str(violation))}",
    ]

    if failing_example is not None:
        lines.append("[bold]Failing example:[/bold]")
        lines.append(escape(failing_example))
    elif shrunk_input is not None:
        input_str = repr(shrunk_input)
        if len(input_str) > 200:
            input_str = input_str[:200] + "..."
        lines.append(f"[bold]Minimal failing input:[/bold] {escape(input_str)}")

    table: Table | None = None
    if trace is not None:
        lines.append("")
        lines.append(f"[bold]Steps:[/bold] {trace.steps}")
        lines.append(f"[bold]LLM calls:[/bold] {trace.llm_calls}")
        lines.append(f"[bold]Total tokens:[/bold] {trace.total_tokens}")
        lines.append(f"[bold]Duration:[/bold] {trace.duration_seconds:.3f}s")

        if trace.tool_calls:
            lines.append("")
            lines.append("[bold]Tool calls:[/bold]")
            table = Table(show_header=True, header_style="bold cyan", box=None, padding=(0, 1))
            table.add_column("#", style="dim", width=3)
            table.add_column("Tool", style="green")
            table.add_column("Arguments", max_width=40)
            table.add_column("Intercepted", style="yellow")
            table.add_column("Result", max_width=60)

            for i, tc in enumerate(trace.tool_calls, 1):
                args_str = repr(tc.arguments)
                if len(args_str) > 40:
                    args_str = args_str[:37] + "..."
                result_str = repr(tc.result)
                if len(result_str) > 60:
                    result_str = result_str[:57] + "..."
                status = "denied" if tc.was_denied else ("yes" if tc.was_intercepted else "no")
                table.add_row(str(i), tc.name, args_str, status, result_str)

    renderables: list[Any] = [Panel("\n".join(lines), title=title, border_style="red")]
    if table is not None:
        renderables.append(table)
    return renderables


def render_failure(
    test_name: str,
    violation: InvariantViolation,
    *,
    failing_example: str | None = None,
    markup: bool = False,
    width: int = 100,
) -> str:
    """Render the failure panel to a string (with ANSI colour only if ``markup``)."""
    buffer = io.StringIO()
    out = Console(
        file=buffer,
        force_terminal=markup,
        color_system="standard" if markup else None,
        width=width,
    )
    for renderable in _failure_renderables(test_name, violation, None, failing_example):
        out.print(renderable)
    return buffer.getvalue()


def report_failure(
    test_name: str,
    violation: InvariantViolation,
    shrunk_input: Any | None = None,
    *,
    failing_example: str | None = None,
) -> None:
    """Display a rich panel with failure details on stderr."""
    for renderable in _failure_renderables(test_name, violation, shrunk_input, failing_example):
        console.print(renderable)


def report_success(test_name: str, examples_run: int) -> None:
    """Display a brief success summary."""
    console.print(
        f"[bold green] PASSED [/bold green] {escape(test_name)} "
        f"[dim]({examples_run} examples)[/dim]"
    )


def report_shrinking(iteration: int, prompt_length: int, still_fails: bool) -> None:
    """Display shrinking progress."""
    status = "[red]fails[/red]" if still_fails else "[green]passes[/green]"
    console.print(
        f"  [dim]shrink #{iteration}:[/dim] {prompt_length} chars -> {status}"
    )
