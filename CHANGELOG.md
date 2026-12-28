# Changelog

All notable changes. The full history is `git log --oneline`; the README's
Project log has the same entries with the reasoning.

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
