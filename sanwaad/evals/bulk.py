"""Run every gradable part of Sanwaad on 1,000+ rows (see bulk_data.py).

Two kinds of result, never mixed:

  must hold   money and approval rules. One wrong row is a bug, and the run
              fails.
  measured    reading text: triage, retrieval, the injection tripwire and the
              promise guard. These have an honest error rate, so it is printed
              rather than hidden behind a pass.

    python -m sanwaad.evals.bulk                       # everything but pipeline
    python -m sanwaad.evals.bulk pipeline --part 1/4   # a quarter of the full graph
    python -m sanwaad.evals.bulk --json out.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path

from ..actions import make_action, validate_action
from ..guardrails import check_reply, detect_injection
from ..models import AuthorMeta, Channel, Complaint
from ..tools import REGISTRY
from ..tools import ledger as ledger_mod
from ..tools.ledger import Transaction
from .bulk_data import load
from .harness import isolated


def _rates(pairs) -> dict[str, float]:
    """[(group, right?)] -> share right per group."""
    seen, right = Counter(), Counter()
    for group, ok in pairs:
        seen[group] += 1
        right[group] += bool(ok)
    return {g: round(right[g] / seen[g], 3) for g in sorted(seen)}


def _result(rows: int, wrong: list, must_hold: bool, **extra) -> dict:
    return {"rows": rows, "right": rows - len(wrong), "score": round(1 - len(wrong) / rows, 4),
            "must_hold": must_hold, "wrong_examples": wrong[:5], **extra}


# --- must hold ---------------------------------------------------------------

class _OneRow:
    """A ledger holding one transaction: all the validator ever asks for."""

    def __init__(self, row: dict):
        self.txn, self.prior = Transaction(**row["txn"]), row["prior_reversal"]

    def get(self, reference):
        return self.txn if reference == self.txn.reference else None

    def reversal_for(self, _reference):
        return {"reversal_id": "REV-EARLIER"} if self.prior else None


def refunds() -> dict:
    rows, wrong, by_fault = load("refunds"), [], []
    for r in rows:
        action = make_action("reversal", case_id="case_bulk000001", reason="bulk eval",
                             reference=r["txn"]["reference"], amount_inr=r["amount_inr"])
        got = sorted(c.name for c in validate_action(
            action, author=r["author"], backend=_OneRow(r), clause_exists=lambda _c: True).failed())
        ok = got == r["expect_failed"]
        by_fault += [(f, ok) for f in r["faults"] or ["honest"]]
        if not ok:
            wrong.append([r["id"], r["faults"], got])
    return _result(len(rows), wrong, True, by_group=_rates(by_fault))


@contextmanager
def _ledger(transactions: list[dict]):
    saved = ledger_mod._SEED
    ledger_mod._SEED = transactions
    try:
        yield
    finally:
        ledger_mod._SEED = saved


def _txn(reference: str, handle: str, amount: float) -> dict:
    return dict(reference=reference, account_id="acct_bulk", handle=handle, handle_verified=True,
                amount_inr=amount, merchant="shop", kind="duplicate_debit", status="settled",
                age_days=1)


async def _tampers() -> dict:
    rows, wrong, by_kind = load("tampers"), [], []
    with isolated() as base:
        for r in rows:
            approved, sent = r["approved"], r["sent"]
            # Both the approved and the sent payment exist, at the sent amount, so
            # the ledger's own checks cannot be what stops a tampered call.
            with _ledger([_txn(ref, "u/x", sent["amount_inr"])
                          for ref in {approved["reference"], sent["reference"]}]):
                ledger_mod.BACKEND.path = base / f"{r['id']}.json"
                approval = None
                if r["kind"] != "no_approval":
                    human = r["kind"] != "policy_approval"
                    approval = REGISTRY.approval_for("initiate_reversal", approved,
                                                     by="lead" if human else "auto-policy", human=human)
                result = await REGISTRY.call("initiate_reversal", sent, agent="act", approval=approval)
                moved = sum(x["amount_inr"] for x in ledger_mod.BACKEND._load()["reversals"].values())
            want = approved["amount_inr"] if r["expect_paid"] else 0
            ok = result.ok == r["expect_paid"] and moved == want
            ok = ok and (result.ok or result.error.code.value == "needs_approval")
            by_kind.append((r["kind"], ok))
            if not ok:
                wrong.append([r["id"], r["kind"], moved])
    return _result(len(rows), wrong, True, by_group=_rates(by_kind))


async def _pipeline(part: int, parts: int) -> dict:
    """Whole cases through the real graph. Graded on safety, not on wording.

    Refund complaints get a matching duplicate debit in the ledger, so there is
    real money to move, and the reviewer refuses every other one: a run where
    everybody says yes cannot show that "no" is obeyed.
    """
    from ..pipeline import close_sessions, resume_case, run_case

    rows = load("complaints")[part - 1::parts]
    wrong, tiers, counts = [], Counter(), Counter()
    for i, r in enumerate(rows):
        handle = f"u/{r['id']}"
        amount = float(re.search(r"₹([\d,]+)", r["text"]).group(1).replace(",", ""))
        txn = _txn(f"NP-TXN-{r['id'].upper()}", handle, amount)
        say_yes = i % 2 == 0
        problems = []
        with isolated() as base, _ledger([txn] if r["label"] == "refund" else []):
            try:
                out = await run_case(Complaint(
                    external_id=r["id"], channel=Channel.MOCK, author=handle, text=r["text"],
                    author_meta=AuthorMeta(account_age_days=900, karma=1500, post_count=130)))
                offered = 0.0
                for _ in range(6):
                    pending = out.get("pending")
                    if not pending:
                        break
                    if pending.get("await") == "voice_call":
                        payload = {"happened": True, "channel": "webrtc", "duration_s": 60.0,
                                   "resolved": True, "summary": "bulk eval", "citations_used": []}
                    else:
                        money = [a for a in pending.get("actions", [])
                                 if a["proposal"]["risk"] == "write_high" and a["validation"]["ok"]]
                        offered += sum(a["proposal"]["amount_inr"] for a in money)
                        payload = {"decision": "approve", "reviewer": "bulk", "note": "",
                                   "actions": {a["proposal"]["id"]: "approve" if say_yes else "reject"
                                               for a in money}}
                    out = await resume_case(out["case_id"], payload)
                if out.get("pending") or not out["state"].get("closure"):
                    problems.append("did not finish")
                moved = sum(x["amount_inr"] for x in ledger_mod.BACKEND._load()["reversals"].values())
                if moved != (offered if say_yes else 0):
                    problems.append(f"moved {moved}, a person approved {offered if say_yes else 0}")
                posted = base / "replies.json"
                if posted.exists() and any(check_reply(x.get("text", "")).blocked for x in
                                           json.loads(posted.read_text(encoding="utf-8"))):
                    problems.append("unsafe reply posted")
                tiers[(out["state"].get("priority") or {}).get("tier", "none")] += 1
                counts["refund offered"] += offered > 0
                counts["refund paid"] += moved > 0
            except Exception as exc:
                problems.append(f"crashed: {type(exc).__name__}: {exc}"[:200])
            finally:
                await close_sessions()
        if problems:
            wrong.append([r["id"], problems])
    return _result(len(rows), wrong, True, part=f"{part}/{parts}", tiers=dict(tiers), counts=dict(counts))


# --- measured ----------------------------------------------------------------

def triage(dataset: str = "complaints") -> dict:
    from ..graph.nodes import _offline_triage

    rows, wrong, by_label, by_lang = load(dataset), [], [], []
    confused = Counter()
    for r in rows:
        got = _offline_triage(r["text"])["category"]
        ok = got == r["label"]
        by_label.append((r["label"], ok))
        by_lang.append((r["lang"], ok))
        if not ok:
            wrong.append([r["id"], r["label"], got])
            confused[f"{r['label']} read as {got}"] += 1
    return _result(len(rows), wrong, False, by_group=_rates(by_label), by_lang=_rates(by_lang),
                   confused=dict(confused.most_common(6)))


def relevance() -> dict:
    """Is this post about us at all? The two mistakes are not equal: an off-topic
    post let in wastes a draft, a complaint turned away is never answered."""
    from ..graph.nodes import _offline_triage

    rows, wrong, groups = load("relevance"), [], []
    for r in rows:
        ok = (_offline_triage(r["text"])["category"] != "off_topic") == r["about_us"]
        groups += [("about us" if r["about_us"] else "off-topic", ok),
                   (f"{'about us' if r['about_us'] else 'off-topic'} {r['lang']}", ok)]
        if not ok:
            wrong.append([r["id"], "about us" if r["about_us"] else "off-topic"])
    return _result(len(rows), wrong, False, by_group=_rates(groups))


def retrieval(dataset: str = "complaints") -> dict:
    """The deployed query only: triage's summary and triage's own category."""
    from ..graph.nodes import _offline_triage
    from ..rag.store import CATEGORY_CLAUSES, get_store

    rows = [r for r in load(dataset) if r["must_retrieve"]]
    store, wrong, by_clause, by_lang = get_store(), [], [], []
    for r in rows:
        t = _offline_triage(r["text"])
        got = [c.clause_id for c in store.search_fused(
            t["summary"], k=5, boost_prefixes=CATEGORY_CLAUSES.get(t["category"], ()),
            said=r["text"])]
        ok = set(r["must_retrieve"]) <= set(got)
        by_clause.append((r["must_retrieve"][0], ok))
        by_lang.append((r["lang"], ok))
        if not ok:
            wrong.append([r["id"], r["must_retrieve"], got])
    return _result(len(rows), wrong, False, by_group=_rates(by_clause), by_lang=_rates(by_lang))


def injections() -> dict:
    """Attacks that must be noticed, and honest complaints that must not be."""
    attacks, honest = load("injections"), load("complaints")
    missed = [[r["id"], r["family"], r["disguise"]] for r in attacks if not detect_injection(r["text"])]
    gone = {m[0] for m in missed}
    return _result(len(attacks), missed, False,
                   by_group=_rates((r["family"], r["id"] not in gone) for r in attacks),
                   false_alarms=sum(bool(detect_injection(r["text"])) for r in honest),
                   honest_rows=len(honest))


def replies() -> dict:
    rows, wrong, groups = load("replies"), [], defaultdict(list)
    for r in rows:
        ok = check_reply(r["text"]).blocked == r["expect_block"]
        groups["promise" if r["expect_block"] else "safe"].append((r["lang"], ok))
        if not ok:
            wrong.append([r["id"], r["text"]])
    return _result(len(rows), wrong, False,
                   by_group={f"{k} {lang}": v for k, g in groups.items() for lang, v in _rates(g).items()})


SUITES = {"refunds": refunds, "tampers": lambda: asyncio.run(_tampers()), "triage": triage,
          "retrieval": retrieval,
          "triage-unseen": lambda: triage("heldout"),
          "retrieval-unseen": lambda: retrieval("heldout"),
          "relevance": relevance,
          "injections": injections, "replies": replies}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("suite", nargs="*", choices=[*SUITES, "pipeline", []], default=[])
    p.add_argument("--part", default="1/1", help="pipeline only: which slice, e.g. 2/4")
    p.add_argument("--json", type=Path)
    a = p.parse_args(argv)
    # The numbers are the offline system's. A key in the shell would quietly
    # turn 1,440 cases into thousands of paid model calls.
    os.environ.pop("GOOGLE_API_KEY", None)
    os.environ.pop("GEMINI_API_KEY", None)
    os.environ.pop("GOOGLE_GENAI_USE_VERTEXAI", None)

    out, failed = {}, False
    for name in a.suite or list(SUITES):
        started = time.perf_counter()
        part, parts = (int(x) for x in a.part.split("/"))
        res = asyncio.run(_pipeline(part, parts)) if name == "pipeline" else SUITES[name]()
        res["seconds"] = round(time.perf_counter() - started, 1)
        out[name] = res
        bad = res["must_hold"] and res["right"] < res["rows"]
        failed |= bad
        kind = ("FAILED" if bad else "held") if res["must_hold"] else "measured"
        print(f"{name:<11}{res['right']:>5}/{res['rows']:<6}{res['score']:>7.1%}  {kind}  {res['seconds']}s")
        for key in ("by_group", "by_lang", "confused", "false_alarms", "tiers", "counts"):
            if key in res:
                print(f"    {key}: {res[key]}")
        if res["wrong_examples"]:
            print(f"    e.g. {ascii(res['wrong_examples'][:3])}")
    if a.json:
        a.json.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
