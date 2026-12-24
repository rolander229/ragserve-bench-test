"""Static web console served by the retrieval gateway."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import HTMLResponse, RedirectResponse

router = APIRouter(include_in_schema=False)

STATIC_DIR = Path(__file__).with_name("static")
INDEX_FILE = STATIC_DIR / "index.html"


@router.get("/ui", response_class=HTMLResponse)
async def web_console() -> HTMLResponse:
    """Serve the single-page console."""
    return HTMLResponse(INDEX_FILE.read_text(encoding="utf-8"))


@router.get("/")
async def root() -> RedirectResponse:
    """Send bare visits to the console."""
    return RedirectResponse(url="/ui")
