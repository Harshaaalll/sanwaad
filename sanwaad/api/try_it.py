"""The public "type your own complaint" endpoint: one complaint in, what happened out.

Separate from server.py because its reader is a stranger. The console has cases,
accounts and a store behind it; this has none of them to leak. Every request runs
the real graph in its own throwaway sandbox (`evals.harness.isolated`), stops
where a person would be asked, and the sandbox is deleted. Nothing typed here is
kept, and nothing can be approved from here.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ..evals.harness import isolated
from ..llm import is_offline
from ..models import AuthorMeta, Channel, Complaint
from ..pipeline import close_sessions, run_case
from ..tools.ledger import BACKEND

# The visitor borrows a customer from the mock ledger, so a refund has something
# real to be checked against. "stranger" owns no payment at all.
WHO = {
    "karthik": "u/karthik_rn",
    "rohit": "u/rohit_mhrs",
    "asha": "u/asha_v",
    "stranger": "u/just_visiting",
}

# The free host pauses the whole account when its monthly compute runs out, so
# one enthusiastic script must meet a refusal well before that.
MAX_PER_HOUR = 200
_recent: deque[float] = deque()

# isolated() swaps module-level paths, so two sandboxes cannot be open at once.
_one_at_a_time = asyncio.Lock()

app = FastAPI(title="Sanwaad: try it", docs_url=None, redoc_url=None, openapi_url=None)


class Try(BaseModel):
    text: str = Field(min_length=3, max_length=400)
    who: Literal["karthik", "rohit", "asha", "stranger"] = "stranger"


def _admit(now: float) -> None:
    while _recent and now - _recent[0] > 3600:
        _recent.popleft()
    if len(_recent) >= MAX_PER_HOUR:
        raise HTTPException(429, "Too many people are trying this right now. Please come back in an hour.")
    _recent.append(now)


async def run_once(text: str, who: str) -> dict:
    complaint = Complaint(
        external_id=uuid.uuid4().hex, channel=Channel.MOCK, author=WHO[who], text=text,
        created_at=datetime.now(timezone.utc).isoformat(),
        author_meta=AuthorMeta(account_age_days=900, karma=1500, post_count=130))
    async with _one_at_a_time:
        with isolated():
            try:
                out = await run_case(complaint)
                moved = sum(r["amount_inr"] for r in BACKEND._load()["reversals"].values())
            finally:
                # Before the sandbox is deleted: the connection holds its file open.
                await close_sessions()
    state = out["state"]
    draft = state.get("draft") or {}
    cited = draft.get("citations") or []
    return {
        "category": state["triage"]["category"],
        "severity": state["triage"]["severity"],
        "reply": draft.get("text"),
        "rules": [{"id": c["clause_id"], "heading": c["heading"]}
                  for c in state.get("citations") or [] if c["clause_id"] in cited],
        "fixes": [{"kind": a["proposal"]["kind"], "amount_inr": a["proposal"]["amount_inr"],
                   "ok": a["validation"]["ok"], "checks": a["validation"]["checks"]}
                  for a in state.get("actions") or []],
        "held_because": (out["pending"] or {}).get("reason"),
        "moved_inr": moved,
        "live_model": not is_offline(),
    }


@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.post("/try")
async def try_it(body: Try) -> dict:
    text = body.text.strip()
    if len(text) < 3:
        raise HTTPException(422, "Type a complaint first.")
    _admit(time.monotonic())
    return await run_once(text, body.who)
