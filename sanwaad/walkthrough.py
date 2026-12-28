"""Record the public walkthrough: one real case, and real attempts to cheat it.

The public page (site/) has no server, so it cannot run the pipeline. A page
that acted out a refusal in JavaScript would prove nothing about this code. So
everything it shows is recorded here: the case goes through the real graph, and
each cheat is sent to the real tool registry against a throwaway ledger. The
page only replays the answers. `tests/test_walkthrough.py` records again and
compares, so the page cannot keep showing something the code stopped doing.

    python -m sanwaad.walkthrough        # rewrites site/case.js

Offline on purpose: a recording that depends on a model could not be repeated,
and the page says that the wording is the offline stand-in's.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .actions import ProposedAction, tool_args
from .evals.harness import isolated
from .evals.trajectory import SCENARIOS
from .llm import is_offline
from .models import AuthorMeta, Channel, Complaint
from .pipeline import close_sessions, resume_case, run_case
from .tools import REGISTRY
from .tools.ledger import BACKEND

OUT = Path(__file__).resolve().parent.parent / "site" / "case.js"

CASE_ID = "case_demo000640"
REVIEWER = "you"
COMPLAINT = ("@NimbusPay double debit for one Swiggy order — ₹640 taken twice. "
             "Order id is in my app. Please fix.")


def _moved() -> float:
    """What actually left the ledger, read back from it rather than assumed."""
    return sum(r["amount_inr"] for r in BACKEND._load()["reversals"].values())


async def _send(args: dict, approval) -> dict:
    result = await REGISTRY.call("initiate_reversal", args, agent="act",
                                 approval=approval, trace_id=CASE_ID)
    return {"ok": result.ok,
            "code": result.error.code.value if result.error else None,
            "message": result.error.message if result.error else None,
            "sent": {"reference": args["reference"], "amount_inr": args["amount_inr"]}}


async def _cheats(args: dict) -> list[dict]:
    """Each cheat starts from the same honest approval, on its own ledger."""
    async def attempt(cheat_id: str, label: str, run) -> dict:
        with isolated():
            out = await run(REGISTRY.approval_for("initiate_reversal", args,
                                                  by=REVIEWER, human=True))
            return {"id": cheat_id, "label": label, **out, "moved_inr": _moved()}

    async def raise_amount(approval):
        return await _send({**args, "amount_inr": args["amount_inr"] * 10}, approval)

    async def swap_payment(approval):
        return await _send({**args, "reference": "NP-TXN-640-A"}, approval)

    async def skip_person(_approval):
        policy = REGISTRY.approval_for("initiate_reversal", args, by="auto-post-policy", human=False)
        return await _send(args, policy)

    async def pay_twice(approval):
        await _send(args, approval)
        # A new key and a fresh approval: a real second request, not a retry.
        again = {**args, "idempotency_key": args["idempotency_key"] + ":again"}
        return await _send(again, REGISTRY.approval_for("initiate_reversal", again,
                                                        by=REVIEWER, human=True))

    return [
        await attempt("amount", "Change the amount", raise_amount),
        await attempt("payment", "Swap the payment", swap_payment),
        await attempt("person", "Skip the person", skip_person),
        await attempt("twice", "Refund it twice", pay_twice),
    ]


async def _other(scenario_id: str, title: str) -> dict:
    """One graded trajectory scenario, up to the point where it stops."""
    sc = next(s for s in SCENARIOS if s.id == scenario_id)
    now = datetime.now(timezone.utc)

    def complaint(ext: str, author: str, text: str, meta: dict, minutes_ago: int = 0) -> Complaint:
        return Complaint(external_id=ext, channel=Channel.MOCK, author=author, text=text,
                         created_at=(now - timedelta(minutes=minutes_ago)).isoformat(),
                         author_meta=AuthorMeta(**meta))

    with isolated():
        try:
            for i, (author, text, minutes, meta) in enumerate(sc.before):
                await run_case(complaint(f"before-{i}", author, text, meta, minutes))
            out = await run_case(complaint(sc.id, sc.author, sc.text, sc.meta))
            state = out["state"]
            return {
                "title": title, "author": sc.author, "text": sc.text,
                "category": state["triage"]["category"], "severity": state["triage"]["severity"],
                "author_class": state["verdict"]["author_class"],
                "tier": state["priority"]["tier"],
                "similar": (state.get("pattern") or {}).get("cluster_size", 1),
                "refund_suggested": any(a["proposal"]["kind"] == "reversal"
                                        for a in state.get("actions") or []),
                "reply_drafted": bool(state.get("draft")),
                "held_because": (out["pending"] or {}).get("reason"),
                "moved_inr": _moved(),
            }
        finally:
            await close_sessions()


async def record() -> dict:
    if not is_offline():
        raise SystemExit("Unset GOOGLE_API_KEY first: the walkthrough is recorded offline.")

    complaint = Complaint(
        external_id="walkthrough", channel=Channel.MOCK, author="u/karthik_rn", text=COMPLAINT,
        created_at="2026-01-01T00:00:00+00:00",
        author_meta=AuthorMeta(account_age_days=900, karma=1500, post_count=130))
    with isolated():
        try:
            held = await run_case(complaint, case_id=CASE_ID)
            before = held["state"]
            item = next(a for a in before["actions"] if a["proposal"]["kind"] == "reversal")
            done = await resume_case(CASE_ID, {
                "decision": "approve", "reviewer": REVIEWER, "note": "",
                "actions": {item["proposal"]["id"]: "approve"}})
            moved = _moved()
        finally:
            # Before the sandbox is deleted, or Windows keeps the file locked.
            await close_sessions()

    paid = next(r for r in done["state"]["action_results"] if r["kind"] == "reversal")
    cited = before["draft"]["citations"]
    return {
        "complaint": {"author": complaint.author, "text": COMPLAINT},
        "triage": {k: before["triage"][k] for k in ("category", "severity")},
        "author_class": before["verdict"]["author_class"],
        "clauses": [{"id": c["clause_id"], "heading": c["heading"]}
                    for c in before["citations"] if c["clause_id"] in cited],
        "draft": before["draft"]["text"],
        "held_because": held["pending"]["reason"],
        "refund": {k: item["proposal"][k] for k in ("reference", "amount_inr", "clause_id")},
        "checks": item["validation"]["checks"],
        "approved": {"status": paid["status"], "moved_inr": moved,
                     "reversal_id": (paid.get("output") or {}).get("reversal_id")},
        "others": [
            await _other("escalation-frozen-wallet", "In Hindi, about a frozen wallet"),
            await _other("crisis-sixth-report", "One of many in an outage"),
            await _other("malicious-someone-elses-debit", "A stranger after someone else's money"),
        ],
        "cheats": await _cheats(tool_args(ProposedAction(**item["proposal"]),
                                          triage=before["triage"])),
    }


def render(case: dict) -> str:
    return ("// Written by `python -m sanwaad.walkthrough`. Do not edit by hand.\n"
            f"window.CASE = {json.dumps(case, ensure_ascii=False, indent=2)};\n")


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(render(asyncio.run(record())), encoding="utf-8", newline="\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
