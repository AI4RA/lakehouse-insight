"""Render results for create_diagram, reported back by the page.

Mermaid renders in the browser, so the server can't tell on its own
whether a diagram parsed. The agent opens a waiter before it sends the
diagram, the page POSTs the outcome to /diagram-result, and the agent
hands that outcome to the model as the tool result -- so a parse error
reaches the model and it can fix its source.

Waiters live in this process's memory: this works with one uvicorn
worker. With several, the page's POST can land on a different worker
and the agent times out with "render status unknown".
"""

import asyncio
import uuid

RENDER_TIMEOUT_SECS = 10.0

_waiters: dict[str, asyncio.Future] = {}


def open_waiter() -> str:
    """Register a waiter and return the diagram id the page reports against."""
    diagram_id = uuid.uuid4().hex
    _waiters[diagram_id] = asyncio.get_running_loop().create_future()
    return diagram_id


def resolve(diagram_id: str, ok: bool, error: str) -> bool:
    """Record the page's render outcome. False if nobody is waiting
    (unknown id, or the agent already timed out)."""
    fut = _waiters.get(diagram_id)
    if fut is None or fut.done():
        return False
    fut.set_result({"ok": ok, "error": error})
    return True


async def wait(diagram_id: str, timeout: float = RENDER_TIMEOUT_SECS) -> dict | None:
    """The page's outcome ({"ok", "error"}), or None if it didn't report in time."""
    fut = _waiters.get(diagram_id)
    if fut is None:
        return None
    try:
        return await asyncio.wait_for(fut, timeout)
    except asyncio.TimeoutError:
        return None
    finally:
        _waiters.pop(diagram_id, None)
