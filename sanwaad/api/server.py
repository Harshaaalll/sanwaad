"""FastAPI surface: ingestion, the review queue, and WebRTC signalling.

Runs on port 7870 by default (SANWAAD_PORT), leaving the common 7860 free for
other local services during a demo.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse
from loguru import logger
from pydantic import BaseModel

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from sanwaad import auth, policy_store  # noqa: E402
from sanwaad.autonomy import LEDGER as AUTONOMY  # noqa: E402
from sanwaad.connectors import get_connector  # noqa: E402
from sanwaad.delivery import DEAD, DELIVERY  # noqa: E402
from sanwaad.limits import CALLS, CASES  # noqa: E402
from sanwaad.limits import report as pool_report  # noqa: E402
from sanwaad.models import Citation, Complaint  # noqa: E402
from sanwaad.pipeline import (  # noqa: E402
    case_states,
    close_sessions,
    get_case,
    list_cases,
    resume_case,
    run_case,
)
from sanwaad.rag.store import get_store  # noqa: E402
from sanwaad.tools import REGISTRY  # noqa: E402
from sanwaad.triage_backends import status as triage_status  # noqa: E402

_BOOTED_AT = time.time()

# What readiness actually depends on. The policy index is the only hard one:
# without it there is no retrieval, and an ungrounded reply is precisely what
# this system exists to prevent.
_READY: dict[str, Any] = {"index": "cold", "clauses": 0, "error": None}


async def _warm_index() -> None:
    """Build or load the policy index, off the event loop.

    First run downloads the ONNX embedding model (~470MB) and takes about a
    minute; later starts are quick because the index is cached to disk. This
    warms in the background rather than blocking startup, so during that minute
    the process answers /health while /ready says it is still warming — an
    orchestrator can then tell "coming up" from "broken", which is the whole
    reason to have two probes. `get_store` holds a lock, so a request arriving
    mid-warm waits for this same build instead of starting a second one.
    """
    try:
        store = await asyncio.to_thread(get_store)
        # The first search also embeds the example phrases; do it before a customer does.
        await asyncio.to_thread(store.search_fused, "warm up")
        _READY.update(index="ready", clauses=len(store.clauses), error=None)
        logger.info(f"Policy index ready: {len(store.clauses)} clauses")
    except Exception as exc:
        _READY.update(index="failed", error=f"{type(exc).__name__}: {exc}")
        logger.exception("policy index failed to build")


async def _prune_forever(hours: float) -> None:
    """Retention that depends on someone remembering to run it is a promise the
    system does not keep. Runs at start, then every `hours`."""
    from .. import memory

    while True:
        try:
            report = await asyncio.to_thread(memory.prune)
            gone = {r["tier"]: r["removed"] for r in report if r["removed"]}
            if gone:
                logger.info(f"retention pruned {gone}")
        except Exception:
            # A failed pass is retried next cycle; it must not take the console down.
            logger.exception("retention pruning failed")
        await asyncio.sleep(hours * 3600)


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    # Policy changes made through the console survive a restart: replay them
    # before the first case is decided.
    for problem in policy_store.replay():
        logger.error(f"policy override skipped, default kept: {problem}")
    try:
        created = auth.bootstrap_admin_from_env()
        if created:
            logger.warning(f"created the first admin, {created.email}, from SANWAAD_ADMIN_EMAIL")
    except auth.AuthError as exc:
        # A weak or malformed secret must not take the console down; it stays
        # open-mode and says why.
        logger.error(f"SANWAAD_ADMIN_EMAIL/PASSWORD not used: {exc}")
    warm = asyncio.create_task(_warm_index())
    prune_hours = float(os.environ.get("SANWAAD_PRUNE_HOURS", "24") or 0)
    pruner = asyncio.create_task(_prune_forever(prune_hours)) if prune_hours > 0 else None
    try:
        yield
    finally:
        warm.cancel()
        if pruner:
            pruner.cancel()
        await close_sessions()


app = FastAPI(title="Sanwaad", version="0.1.0", lifespan=_lifespan)
# No CORS middleware, on purpose. The console and the call page are served from
# this same origin. The old allow_origins=["*"] with allow_credentials=True made
# Starlette echo any Origin back, which was harmless with no logins and, with a
# session cookie, would let any website act as whoever is signed in.


def require(role: str):
    """Endpoint guard: the signed-in user, if they hold at least `role`.

    With no accounts yet the console runs open (returns None), as it always
    has, so a first install and the demo work. Once the first account exists
    there is no open path: no session is 401, too low a role is 403.
    """
    def guard(request: Request) -> Optional[auth.User]:
        if not auth.has_users():
            return None
        user = auth.user_for(request.cookies.get(auth.COOKIE))
        if user is None:
            raise HTTPException(401, "sign in to continue")
        if not user.can(role):
            raise HTTPException(403, f"this needs the {role} role")
        return user
    return guard


AGENT, LEAD, ADMIN = Depends(require("agent")), Depends(require("lead")), Depends(require("admin"))

# Live WebRTC calls, keyed by case. A case can only be on one call at a time.
_calls: dict[str, Any] = {}
# Strong references to the tasks driving them, because asyncio does not keep any.
_call_tasks: set = set()


async def _close_quietly(connection: Any) -> None:
    """Let go of a peer connection without letting the attempt raise.

    A leaked connection holds a port and an ICE agent for the life of the
    process, and this runs on the path where something already went wrong.
    """
    for method in ("disconnect", "close"):
        closer = getattr(connection, method, None)
        if closer is None:
            continue
        try:
            result = closer()
            if asyncio.iscoroutine(result):
                await result
            return
        except Exception:
            logger.warning(f"could not {method}() a webrtc connection", exc_info=True)
            return


# ---------------------------------------------------------------------------
# Probes
#
# Two endpoints, because they answer different questions and a deployment
# needs both. /health asks "is this process alive", and must stay cheap and
# dependency-free — a liveness probe that touches a database restarts the
# container every time the database hiccups. /ready asks "should traffic come
# here yet", and is allowed to say no.
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    return {"status": "ok", "version": app.version,
            "uptime_s": round(time.time() - _BOOTED_AT, 1)}


@app.get("/ready")
async def ready():
    """503 until the policy index is loaded, and after it has failed.

    Returning 200 while retrieval is unavailable would let a load balancer send
    real complaints to a process that can only answer ungrounded.
    """
    state = {
        "ready": _READY["index"] == "ready",
        "index": _READY["index"],
        "clauses": _READY["clauses"],
        "uptime_s": round(time.time() - _BOOTED_AT, 1),
        # Not a dependency: without a key the models degrade to offline stubs
        # by design, so it is reported, never a reason to fail the probe.
        "models": "live" if os.getenv("GOOGLE_API_KEY") else "offline",
    }
    if _READY["error"]:
        state["error"] = _READY["error"]

    # Also reported, also not a reason to fail: an open circuit means a tool is
    # down and the system is deliberately degrading around it, which is working
    # as designed. Refusing traffic here would turn one dead dependency into a
    # dead service, which is the thing the breaker exists to avoid.
    tripped = [c for c in REGISTRY.breaker.report() if c["state"] != "closed"]
    if tripped:
        state["circuits"] = tripped

    # A saturated pool and an idle one look identical from outside until
    # something reports the queue. By the time the only signal is latency, it
    # is too late to act on.
    state["concurrency"] = pool_report()
    # Reported, never a reason to fail: the text pipeline is complete without
    # the voice leg, and a deployment that never places calls is a valid one.
    from sanwaad.voice.agent import missing_requirements

    lacking = missing_requirements()
    state["voice"] = "ready" if not lacking else f"not configured ({', '.join(lacking)})"
    # What the system may currently do without anyone: the number an operator
    # actually wants when they ask "is this thing running itself yet".
    earned = [r for r in AUTONOMY.report() if r["level"] in ("SUPERVISED", "AUTONOMOUS")]
    state["autonomous_capabilities"] = earned
    state["auth"] = "accounts" if auth.has_users() else "open"
    # Which model reads every comment first. Reported, never a reason to fail:
    # an unavailable decision model falls back to Gemini per case.
    live = triage_status()
    state["triage"] = {"live": live["live"],
                       "available": live["backends"][live["live"]]["available"],
                       "detail": live["backends"][live["live"]]["detail"]}
    return JSONResponse(state, status_code=200 if state["ready"] else 503)


@app.get("/api/delivery")
async def api_delivery(_user=AGENT):
    """The dead-letter queue, for the console.

    Excerpts were redacted when they were written, so this is safe to render.
    """
    return {"dead": [asdict(f) for f in DELIVERY.dead()],
            "retrying": [asdict(f) for f in DELIVERY.retrying()]}


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------

class IngestRequest(BaseModel):
    channel: str = "mock"
    limit: int = 8


@app.post("/api/ingest")
async def ingest(req: IngestRequest, _user=LEAD):
    """Pull inbound items and run each through the graph until it needs a human."""
    connector = get_connector(req.channel)
    complaints = await connector.fetch(limit=req.limit)

    async def _one(complaint: Complaint) -> dict:
        # A known-dead item is not retried here either. Without this, clicking
        # Ingest against a poisoned feed runs the whole graph on it again every
        # time and drives its attempt count past the limit that declared it
        # dead in the first place.
        if DELIVERY.is_dead(complaint):
            return {"external_id": complaint.external_id, "status": DEAD,
                    "error": "dead-lettered; requeue it first"}
        try:
            out = await run_case(complaint)
            # The listener clears a past failure on success and this did not,
            # so an item that failed once through the API stayed in the queue
            # forever, and its next two failures anywhere dead-lettered it after
            # what an operator experiences as two attempts, not three.
            DELIVERY.clear(complaint)
            return {
                "case_id": out["case_id"],
                "author": complaint.author,
                "pending": bool(out["pending"]),
                "triage": out["state"].get("triage"),
            }
        except Exception as exc:  # one bad item must not stall the batch
            # Recorded in the same place the listener records its failures, so
            # there is one queue to read rather than one per entry point.
            failure = DELIVERY.record_failure(complaint, exc)
            logger.exception(f"case failed for {complaint.external_id}")
            return {"external_id": complaint.external_id, "error": str(exc),
                    "attempts": failure.attempts, "status": failure.status}

    # Concurrent, but bounded: `run_case` holds a slot in the CASES pool, so a
    # batch of fifty runs four at a time rather than fifty at once or one after
    # another. The bound lives at the choke point, not here, so every other
    # caller gets it too.
    results = list(await asyncio.gather(*(_one(c) for c in complaints)))
    return {"ingested": len(results), "cases": results,
            "concurrency": CASES.report()}


# ---------------------------------------------------------------------------
# Cases and review
# ---------------------------------------------------------------------------

@app.get("/api/cases")
async def api_cases(_user=AGENT):
    return {"cases": await list_cases()}


@app.get("/api/cases/{case_id}")
async def api_case(case_id: str, _user=AGENT):
    case = await get_case(case_id)
    if not case:
        raise HTTPException(404, "no such case")
    from sanwaad.explain import explain

    try:
        case["explain"] = explain(case["state"], case.get("pending"))
    except Exception as exc:     # an explanation must never cost the reviewer the case
        logger.warning(f"explain failed for {case_id}: {type(exc).__name__}: {exc}")
        case["explain"] = None
    return case


class ReviewRequest(BaseModel):
    decision: str          # approve | edit | reject
    final_text: Optional[str] = None
    reviewer: str = "human"
    note: str = ""
    actions: dict[str, str] = {}   # action_id -> approve | reject


@app.post("/api/cases/{case_id}/review")
async def api_review(case_id: str, req: ReviewRequest, user=AGENT):
    if req.decision not in ("approve", "edit", "reject"):
        raise HTTPException(400, "decision must be approve, edit or reject")
    bad = {k: v for k, v in req.actions.items() if v not in ("approve", "reject")}
    if bad:
        raise HTTPException(400, f"each action decision must be approve or reject: {bad}")
    if user is not None:
        # Recorded under the signed-in person, never a name the browser sent.
        req.reviewer = user.name
    out = await resume_case(case_id, req.model_dump())
    return {"case_id": case_id, "pending": out["pending"],
            "state": _thin(out["state"])}


class VoiceOutcomeRequest(BaseModel):
    happened: bool = True
    channel: str = "webrtc"
    duration_s: float = 0.0
    resolved: bool = False
    summary: str = ""
    citations_used: list[str] = []
    costs: list[dict] = []


@app.post("/api/cases/{case_id}/voice-outcome")
async def api_voice_outcome(case_id: str, req: VoiceOutcomeRequest, _user=AGENT):
    """Close the voice leg and let the graph finish."""
    out = await resume_case(case_id, req.model_dump())
    return {"case_id": case_id, "state": _thin(out["state"])}


def _thin(state: dict) -> dict:
    """Trim clause bodies out of API responses; the console fetches those separately."""
    thin = dict(state)
    if "citations" in thin:
        thin["citations"] = [
            {k: v for k, v in c.items() if k != "text"} for c in thin["citations"]
        ]
    return thin


# ---------------------------------------------------------------------------
# Policy search (useful on its own, and it makes retrieval debuggable)
# ---------------------------------------------------------------------------

@app.get("/api/policy/search")
async def api_policy_search(q: str, k: int = 5, _user=AGENT):
    return {"results": [c.model_dump() for c in get_store().search(q, k=k)]}


# ---------------------------------------------------------------------------
# Overview and policy — the operator's views
# ---------------------------------------------------------------------------

@app.get("/api/overview")
async def api_overview(_user=LEAD):
    from sanwaad import feedback
    from sanwaad.overview import summarise

    out = summarise(await list_cases(), dead_letters=len(DELIVERY.dead()),
                    autonomy=AUTONOMY.report())
    out["learning"] = feedback.learning_report(feedback.load())
    return out


@app.get("/api/settings")
async def api_settings(user=LEAD):
    """Every threshold that decides a case's state, read from the live objects.

    Read-only by design: these decide what goes out without a person, so they
    change through code review and a deploy, not a form.
    """
    from dataclasses import fields

    from sanwaad import config
    from sanwaad.graph.nodes import AUTONOMY_MAX_SEVERITY
    from sanwaad.limits import CALLS as calls_pool

    def policy(obj) -> dict:
        # Docstrings use *emphasis*; the page renders plain text.
        return {"doc": " ".join((type(obj).__doc__ or "").replace("*", "").split()),
                "values": {f.name: getattr(obj, f.name) for f in fields(obj)}}

    return {
        "policies": {
            "Review — when a reply may post without a person": policy(config.REVIEW),
            "Judge — reading the author": policy(config.JUDGE),
            "Crisis — when complaints become an incident": policy(config.CRISIS),
            "Actions — limits on what the executor may do": policy(config.ACTIONS),
        },
        "fixed": {
            "autonomy_max_severity": AUTONOMY_MAX_SEVERITY,
            "max_case_cost_inr": config.MAX_CASE_COST_INR,
            "concurrent_cases": CASES.limit,
            "concurrent_calls": calls_pool.limit,
        },
        "models": {"triage": config.TIER_TRIAGE, "draft": config.TIER_DRAFT,
                   "reasoning": config.TIER_REASONING, "embeddings": config.EMBED_MODEL,
                   "triage_backend": triage_status()["live"]},
        "where": "sanwaad/config.py (policies), environment variables in .env.example",
        "editable": policy_store.describe(),
        # Editing needs an admin account; with no accounts the policy is read-only.
        "editing_enabled": bool(user and user.can("admin")),
        "history": list(reversed(policy_store.history()))[:50],
    }


def _policy_editor(user: Optional[auth.User]) -> auth.User:
    """Changing what posts without a person needs a named admin. In open mode,
    with no accounts, there is nobody to hold responsible, so it is refused."""
    if user is None:
        raise HTTPException(403, "create an admin account to change policy: "
                                 "python -m sanwaad.auth add-user --role admin ...")
    return user


class PolicyChange(BaseModel):
    policy: str
    field: str
    value: Any
    reason: str = ""
    actor: str = ""


class PolicyRevert(BaseModel):
    change_id: str
    reason: str = ""
    actor: str = ""


@app.post("/api/settings/preview")
async def api_settings_preview(req: PolicyChange, _user=LEAD):
    """Read-only: which stored cases the candidate value would decide differently."""
    try:
        return policy_store.preview(req.policy, req.field, req.value, await case_states())
    except policy_store.PolicyError as exc:
        raise HTTPException(400, str(exc)) from None


@app.post("/api/settings/change")
async def api_settings_change(req: PolicyChange, user=ADMIN):
    editor = _policy_editor(user)
    try:
        entry = policy_store.apply(req.policy, req.field, req.value,
                                   reason=req.reason, actor=editor.name)
    except policy_store.PolicyError as exc:
        raise HTTPException(400, str(exc)) from None
    logger.warning(f"policy change {entry['id']}: {entry['policy']}.{entry['field']} "
                   f"{entry['old']} -> {entry['new']} by {entry['actor']}: {entry['reason']}")
    return entry


@app.post("/api/settings/revert")
async def api_settings_revert(req: PolicyRevert, user=ADMIN):
    editor = _policy_editor(user)
    try:
        entry = policy_store.revert(req.change_id, reason=req.reason, actor=editor.name)
    except policy_store.PolicyError as exc:
        raise HTTPException(400, str(exc)) from None
    logger.warning(f"policy revert {entry['id']} of {req.change_id} by {entry['actor']}")
    return entry


# ---------------------------------------------------------------------------
# Explore any company (insight only; never drafts replies)
# ---------------------------------------------------------------------------

@app.get("/api/explore/search")
async def api_explore_search(q: str, _user=LEAD):
    from sanwaad import explore

    try:
        return {"results": await explore.find_apps(q)}
    except Exception as exc:     # a changed Play Store page must read as a message, not a 500
        raise HTTPException(502, f"couldn't search the Play Store right now ({type(exc).__name__})") from None


@app.get("/api/explore")
async def api_explore_reports(_user=LEAD):
    from sanwaad import explore

    return {"reports": explore.list_reports()}


@app.post("/api/explore/{app_id}")
async def api_explore_start(app_id: str, _user=LEAD):
    from sanwaad import explore

    if not re.fullmatch(r"[A-Za-z0-9_.]{3,200}", app_id):
        raise HTTPException(400, "that doesn't look like a Play Store app id")
    return explore.job_status(explore.start(app_id)["app_id"])


@app.get("/api/explore/{app_id}/status")
async def api_explore_status(app_id: str, _user=LEAD):
    from sanwaad import explore

    return explore.job_status(app_id) or {"app_id": app_id, "state": "none"}


@app.get("/api/explore/{app_id}")
async def api_explore_report(app_id: str, _user=LEAD):
    from sanwaad import explore

    report = explore.load_report(app_id)
    if report is None:
        raise HTTPException(404, "no report for that app yet")
    return report


# ---------------------------------------------------------------------------
# Model comparison
# ---------------------------------------------------------------------------

@app.get("/api/evals/triage")
async def api_triage_comparison(_user=LEAD):
    """The latest triage comparison, and which backends can run here.

    The comparison is produced offline by `python -m sanwaad.evals.triage_compare`
    rather than on request: it runs every labelled complaint through every
    model, which takes minutes and, for Gemini, money — not something a page
    load should start.
    """
    from sanwaad.evals.triage_compare import RESULTS_PATH

    body: dict[str, Any] = {"status": triage_status(), "result": None}
    if RESULTS_PATH.exists():
        try:
            body["result"] = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            body["error"] = f"could not read {RESULTS_PATH.name}: {type(exc).__name__}"
    return body


# ---------------------------------------------------------------------------
# WebRTC signalling
# ---------------------------------------------------------------------------

class OfferRequest(BaseModel):
    case_id: str
    sdp: str
    type: str


@app.post("/api/offer")
async def api_offer(req: OfferRequest, _user=AGENT):
    """Browser SDP offer -> answer, and start the voice pipeline for the case."""
    # Asked first, because the question "can this deployment place a call at
    # all" is answerable without importing anything — and importing pipecat to
    # find out it is not installed raises ModuleNotFoundError, which reaches the
    # browser as a 500 and tells it nothing.
    from sanwaad.voice.agent import missing_requirements

    lacking = missing_requirements()
    if lacking:
        raise HTTPException(503, "the voice leg is not configured here — missing "
                                 + ", ".join(lacking))

    from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection

    from sanwaad.voice.agent import run_voice_call

    case = await get_case(req.case_id)
    if not case:
        raise HTTPException(404, "no such case")
    state = case["state"]
    if not (case.get("pending") or {}).get("await") == "voice_call":
        raise HTTPException(409, "case is not waiting on a voice call")

    brief = case["pending"]["brief"]
    citations = [Citation(**c) for c in state.get("citations", [])]

    if req.case_id in _calls:
        # Overwriting would strand the live connection with no one holding it.
        raise HTTPException(409, "this case is already on a call")

    # The slot is taken HERE, before an SDP answer exists. The first version
    # checked capacity here and took the slot inside the background task, so
    # three offers arriving in one tick all passed the check, all got a valid
    # answer, and the third was refused after the browser had already negotiated
    # a session — a caller connected to nobody, which is the dead air a busy
    # signal exists to prevent. Refusing before there is anything to connect to
    # is the only ordering that keeps that promise.
    if not await CALLS.acquire_now():
        raise HTTPException(503, f"all {CALLS.limit} call slots are busy; try again shortly")

    try:
        connection = SmallWebRTCConnection(ice_servers=["stun:stun.l.google.com:19302"])
        await connection.initialize(sdp=req.sdp, type=req.type)
    except Exception:
        CALLS.release_slot()      # never hold a slot for a call that never began
        raise
    _calls[req.case_id] = connection

    async def _drive():
        try:
            outcome = await run_voice_call(
                connection,
                case_id=req.case_id,
                complaint=state["complaint"]["text"],
                public_reply=(state.get("review") or {}).get("final_text", ""),
                summary=brief["summary"],
                category=brief["category"],
                language=brief["language"],
                citations=citations,
            )
            await resume_case(req.case_id, outcome.model_dump(mode="json"))
        except Exception:
            logger.exception(f"voice call failed for {req.case_id}")
        finally:
            _calls.pop(req.case_id, None)
            CALLS.release_slot()
            await _close_quietly(connection)

    # Held in a set, not fire-and-forget: asyncio keeps only a weak reference to
    # a running task, so a bare create_task can be collected mid-call.
    task = asyncio.create_task(_drive())
    _call_tasks.add(task)
    task.add_done_callback(_call_tasks.discard)

    answer = connection.get_answer()
    return JSONResponse({"sdp": answer["sdp"], "type": answer["type"]})


# ---------------------------------------------------------------------------
# Accounts
# ---------------------------------------------------------------------------

def _me(user: Optional[auth.User]) -> dict:
    if user is None:
        return {"mode": "accounts" if auth.has_users() else "open", "user": None}
    return {"mode": "accounts", "user": {"id": user.id, "email": user.email, "name": user.name, "role": user.role}}


@app.get("/api/me")
async def api_me(request: Request):
    return _me(auth.user_for(request.cookies.get(auth.COOKIE)))


class LoginRequest(BaseModel):
    email: str
    password: str


@app.post("/api/login")
async def api_login(req: LoginRequest, request: Request, response: Response):
    try:
        user = auth.authenticate(req.email, req.password)
    except auth.AuthError as exc:
        status = 429 if "too many" in str(exc) else 401
        raise HTTPException(status, str(exc)) from None
    response.set_cookie(auth.COOKIE, auth.start_session(user), max_age=auth.SESSION_HOURS * 3600,
                        httponly=True, samesite="strict", secure=request.url.scheme == "https")
    logger.info(f"sign-in: {user.email} ({user.role})")
    return _me(user)


@app.post("/api/logout")
async def api_logout(request: Request, response: Response):
    auth.end_session(request.cookies.get(auth.COOKIE))
    response.delete_cookie(auth.COOKIE)
    return {"mode": "accounts" if auth.has_users() else "open", "user": None}


class NewUser(BaseModel):
    email: str
    name: str
    role: str = "agent"
    password: str


class UserUpdate(BaseModel):
    role: Optional[str] = None
    disabled: Optional[bool] = None
    password: Optional[str] = None


def _account_admin(user: Optional[auth.User]) -> auth.User:
    if user is None:
        raise HTTPException(403, "create the first admin from the command line: "
                                 "python -m sanwaad.auth add-user --role admin ...")
    return user


@app.get("/api/users")
async def api_users(user=ADMIN):
    _account_admin(user)
    return {"users": [{"id": u.id, "email": u.email, "name": u.name, "role": u.role, "disabled": u.disabled}
                      for u in auth.list_users()]}


@app.post("/api/users")
async def api_add_user(req: NewUser, user=ADMIN):
    admin = _account_admin(user)
    try:
        new = auth.add_user(req.email, req.name, req.role, req.password)
    except auth.AuthError as exc:
        raise HTTPException(400, str(exc)) from None
    logger.warning(f"account created: {new.email} as {new.role} by {admin.email}")
    return {"id": new.id, "email": new.email, "name": new.name, "role": new.role, "disabled": False}


@app.patch("/api/users/{user_id}")
async def api_update_user(user_id: int, req: UserUpdate, user=ADMIN):
    admin = _account_admin(user)
    try:
        updated = auth.update_user(user_id, role=req.role, disabled=req.disabled, password=req.password)
    except auth.AuthError as exc:
        raise HTTPException(400, str(exc)) from None
    logger.warning(f"account {updated.email} changed by {admin.email}: "
                   f"{req.model_dump(exclude_none=True, exclude={'password'})}"
                   f"{' (password reset)' if req.password else ''}")
    return {"id": updated.id, "email": updated.email, "name": updated.name, "role": updated.role,
            "disabled": updated.disabled}


# ---------------------------------------------------------------------------
# Console
# ---------------------------------------------------------------------------

_STATIC = Path(__file__).resolve().parent / "static"


@app.get("/", response_class=HTMLResponse)
async def console():
    return (_STATIC / "console.html").read_text(encoding="utf-8")


@app.get("/call/{case_id}", response_class=HTMLResponse)
async def call_page(case_id: str):
    html = (_STATIC / "call.html").read_text(encoding="utf-8")
    return html.replace("__CASE_ID__", case_id)


def main():
    import uvicorn
    from dotenv import load_dotenv

    load_dotenv(_ROOT / ".env")
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("SANWAAD_PORT", "7870")))


if __name__ == "__main__":
    main()
