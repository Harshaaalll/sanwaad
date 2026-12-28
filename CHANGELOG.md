# Changelog

All notable changes. The full history is `git log --oneline`; the
project log at the end has the early entries with the reasoning.

## Unreleased

### Fixed
- The amount check could accept a refund one paisa off, because `4123.46 - 4123.45`
  is just under `0.01` in floats. The 1,200-row refund set found it.
- The money-promise guardrail blocks "Expect ₹320 back in your account" and
  "Your ₹320 is coming back to you".
- `facts_traced` no longer accepts an amount or reference just because the
  customer typed it. A value must trace to tool output, a tool-call argument,
  a sub-agent result or a memory note. Verifier feedback, which quotes the value
  it rejected, no longer counts as a source, so a retry cannot launder it.
- `Rs`, `INR` and "rupees" amounts are checked, not only `₹`.
- The money-promise guardrail now blocks "₹5000 is on its way" and Hinglish and
  Devanagari promises such as "paise wapas mil jayenge".
- Offline keyword triage anchors the right word edge: "fee" no longer fires
  inside "feedback", "charge" no longer fires inside "charger".
- A proposed action's id includes the amount, so a corrected proposal is not
  confused with the original. The idempotency key is unchanged, so a correction
  still cannot reverse the same debit twice.
- The console JavaScript test no longer assumes a US number format.

### Changed
- Offline triage and policy search now compare a complaint with examples of how
  customers talk, not only keywords. On 1,440 unseen rows by a separate author:
  topic 41% to 77%, right policy in the top five 45% to 92%. Off-topic posts got
  worse, 90 of 90 to 25 of 90.
- The retrieval eval also runs on the deployed path (triage summary and
  predicted category), not only the oracle path (raw text, gold category). Offline,
  RRF scores 0.79 strict@5 there against 1.00 on the oracle path.
- The golden set gains ten real Hindi and Hinglish Play Store reviews, labelled
  from the policy before retrieval was run. RRF drops to 0.83 on the oracle path
  and the old score blend (0.90) now beats it. The sample is small.

### Added
- A public "type your own complaint" page. It runs the real graph in a throwaway
  sandbox, stops where a person would be asked, and keeps nothing.
- `relevance`: 1,200 unseen rows asking only "is this post about us?". Off-topic
  posts recognised went from 13% to 55%; real posts kept went from 99.7% to 95.8%.
- Amounts written after the number ("640 rupees", "640 रुपये") are read.
- An About page and link previews; the README is short and `GUIDE.md` has the rest.
- `sanwaad.evals.bulk`: every gradable part on 1,000+ synthetic rows. Money rules
  must hold on every row; reading text is measured and its errors are printed.
- `LICENSE` (MIT), `CONTRIBUTING.md`, issue templates.
- A public walkthrough page (`site/`): approve one refund, then try to cheat it.
  It replays recorded runs of the real code.
- `scripts/test_wsl.sh` runs the full suite from Windows, where app control
  blocks a library LangGraph needs.

## 0.1.0 (proposed first tag)

The system as it stood on 29 September 2026.

- 2026-09-15 Standalone repo: listener, pattern, judge and ghostwriter agents,
  the LangGraph case graph, hybrid RAG over the policy index, typed tools with
  human-approved money actions, trace-level evals, `DESIGN.md` Part I.
- 2026-09-16 Loop engineering: the support agent loop, the MINT ladder, a
  13-scenario loop eval, `DESIGN.md` Part II.
- 2026-09-21 Voice input harness: spoken-number normaliser for English, Hinglish
  and Devanagari; per-call ASR hotwords.
- 2026-09-23 Deployable image with `/ready` probe; dead-letter queue for items
  that fail three times; latency budgets; per-tool circuit breaker; bounded
  concurrency; CI on every push; per-case cost ceiling; health strip in the
  console; earned autonomy per reply type.
- 2026-09-24 Outage hygiene: no degraded result is cached or reported as real;
  UPI addresses are redacted. Missions. `DEMO.md`.
- 2026-09-29 Checkpoint concurrency fix; pluggable triage backends and
  `triage_compare`; the console explains every case; policy thresholds editable
  with a bounded, logged, revertible history.
- Later, before this release: accounts and roles; deployable to a free Hugging
  Face Space; Explore any company's public complaints.

## Project log

| Date | Commit | What landed |
|---|---|---|
| 2026-09-15 | `1a3af80` | Sanwaad as a standalone repo: the four agents (listener, pattern, judge, ghostwriter), the LangGraph case graph, hybrid RAG over the policy index, typed tools with human-approved money actions, trace-level evals, and DESIGN.md Part I (12 lessons) |
| 2026-09-16 | `8fb9400` | Loop engineering: the support agent loop (kernel, stopping conditions, context window, verifiers, policy sub-agent), the MINT ladder, the three nested loops, a 13-scenario loop eval, and DESIGN.md Part II (8 lessons) |
| 2026-09-21 | `4123af7` | Input-side harness for the voice leg: a spoken-number normaliser (English, Hinglish, Devanagari; Indian scales; declines what it cannot read confidently) and per-call ASR hotwords derived from the complaint and its clauses, with nothing identifying sent |
| 2026-09-23 | `f8b5a99` | Deployable: a Dockerfile that bakes the embedding model and the policy index at build time, and split liveness/readiness probes — `/ready` returns 503 while the index is warming or failed, so an orchestrator can tell "coming up" from "broken" |
| 2026-09-23 | `551ef8c` | A floor under retrying: items that fail three times are dead-lettered with their errors and the customer's words instead of being refetched forever, with `--requeue` to put one back after a fix |
| 2026-09-23 | `2314057` | Latency budgets that something reads: every route declares `max_latency_ms`, the model layer records a breach without aborting the step, and `stage_stats` compares each step's p95 against it via a new `python -m sanwaad.obs` |
| 2026-09-23 | `e4c15e2` | A circuit breaker per tool: five timeouts or upstream errors in a minute and calls fail fast instead of each case re-discovering the outage, with a single half-open probe to recover unattended |
| 2026-09-23 | `fc6399a` | Bounded concurrency at the choke points: cases queue four at a time so a burst does not become a thundering herd, live calls are refused rather than queued, and both pools report their depth on `/ready` |
| 2026-09-23 | `708e5e3` | CI on every push: ruff, the 277 tests, both evals, and a Docker build that boots the image and waits for `/ready` — plus the 17 lint findings that had accumulated, including three `zip()` calls that would truncate silently |
| 2026-09-23 | `1d00dec` | A per-case cost ceiling checked before each model call, degrading the way an outage does so the grounding gate routes it to a person |
| 2026-09-23 | `e2ac06a` | A health strip in the console header: the index, model mode, both pools, any open circuit and any dead letter, red only when something is actually wrong |
| 2026-09-23 | `b8f1512` | Review findings closed: the breaker survives the outage it was written for, the concurrency bound can't disable itself, the dead-letter queue keeps its counters, the number normaliser stops inventing amounts |
| 2026-09-23 | `bc7032b` | Earned autonomy: each reply type moves from shadow to autonomous on measured agreement with reviewers and falls back on disagreement; severity above 3 and money never leave a person (DESIGN Lesson 21) |
| 2026-09-24 | `2adbd74` | Outage hygiene and an audit close-out: no degraded result is cached or reported as real, UPI addresses are redacted, a lost reply goes to the dead-letter queue, four false claims in the docs corrected |
| 2026-09-24 | `b48d4c8` | Missions: agents propose where work goes next and code decides whether they may, on a declared route table with a revisit rule (DESIGN Lesson 22) |
| 2026-09-24 | `cbfe59f` | `DEMO.md`, a tested eight-minute runbook; the call page says why a call can't be placed instead of failing with a 500 |
| 2026-09-29 | `7375811` | A burst of concurrent cases no longer loses checkpoints to "database is locked": one shared SQLite connection instead of one per call (0 failures in 90, from 1 in 45) |
| 2026-09-29 | `f14cf1b` | Triage backends (Gemini, Laya, Jev) behind one interface, a live switch with a confidence fallback, and `triage_compare` to score them on labelled data |
| 2026-09-29 | `b4ff13d` | The console explains every case, and gains Overview, Policy and Model comparison tabs; `CLAUDE.md` and a test gate for working on the repo with Claude Code |
| 2026-09-29 | `dfd00cc` | Policy thresholds editable from the console with an admin token: hard bounds, a reason, an impact preview, and an append-only, revertible log |

`git log --oneline` for the full history. The repo starts from a clean commit:
earlier exploratory work on speech-to-speech voice agents lives in a separate
private repository.
