# Contributing to Sanwaad

Thanks for looking. Small fixes and sharp bug reports are as welcome as features.

**Response time:** I aim to give every issue and pull request a first reply
within one day. A first reply may be a question, not a fix.

## Run it locally

```bash
git clone https://github.com/Harshaaalll/sanwaad && cd sanwaad
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m sanwaad.demo           # one case end to end, no API key needed
```

Every API key is optional. Without `GOOGLE_API_KEY` the models are offline
stubs, and the suite runs that way. To use real models, copy `.env.example` to
`.env` and fill in the key there. Never put a key in `.env.example`, which is
committed.

## Run the checks

```bash
pytest tests -q                  # full suite, offline, 1-3 minutes
ruff check sanwaad tests         # lint (CI pins ruff 0.15.4)
node --test tests/js/*.test.js   # console logic only (pytest runs it too)
```

A change is not done until all three pass.

## Open a pull request

1. Branch from `main`.
2. Make the smallest change that solves the problem. Match the surrounding
   style, and do not reformat or rename code you are not changing.
3. Add or change a test that pins the behaviour. Name it after what it
   guarantees, e.g. `test_a_burst_of_cases_all_reach_the_checkpoint`.
4. Write the commit subject as what now holds true ("Stop X doing Y"), and put
   the why in the body.
5. In the PR, say what you verified and what you did not.

## Rules the codebase does not bend

These are the reasons a PR gets sent back, so read them before you start.

- **The model suggests, code decides.** Money movement, escalation and
  auto-posting are decided by named checks in code, never by a prompt.
  `initiate_reversal` is never auto-approvable.
- A grounding check that could not run is *unverified*, never "grounded".
- A degraded or offline result is never cached or reported as a real one.
- Customer text reaches a prompt only inside `untrusted(...)`. Identifiers are
  redacted before anything is logged or saved.
- Nothing the console or an API returns claims more than the code measured.

`sanwaad/DESIGN.md` explains the reasoning behind the architecture.

## Where to start

Issues labelled
[good first issue](https://github.com/Harshaaalll/sanwaad/labels/good%20first%20issue)
are small and scoped. If you are unsure whether an idea fits, open an issue
before writing code.

## Reporting a security problem

Do not open a public issue for a way to move money, bypass an approval, or
leak data. Contact the maintainer privately through the email on their GitHub
profile.
