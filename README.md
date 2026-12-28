# संवाद Sanwaad

[![tests](https://github.com/Harshaaalll/sanwaad/actions/workflows/ci.yml/badge.svg)](https://github.com/Harshaaalll/sanwaad/actions/workflows/ci.yml)

**An AI agent that answers public complaints about a payments app, and cannot touch the money.**
It reads English, Hindi and Hinglish, drafts a reply from written policy and suggests the fix.
Code checks every refund, and only a person can approve one.

### [Try it live: sanwaad.vercel.app](https://sanwaad.vercel.app)

Type your own complaint, or approve a refund and then try to cheat it.

[![Sanwaad: one complaint, from post to approved refund](site/card.png)](https://sanwaad.vercel.app)

**Built with** Python 3.12 · LangGraph · Gemini · FastAPI · local hybrid RAG (ONNX embeddings + BM25) · SQLite · Docker · GitHub Actions

## Results

| What was tested | Rows | Result |
|---|---|---|
| Refund checks: every faulty refund fails exactly the right check | 1,200 | **1,200** |
| Approvals: anything changed after approval is refused | 1,200 | **1,200** |
| Whole cases: money moves only after a person approves | 1,440 | **1,440** |
| Finds the right policy (top five), unseen complaints | 1,080 | 45% → **92%** |
| Knows the topic, unseen complaints | 1,440 | 41% → **79%** |
| Recognises off-topic posts, unseen | 600 | 13% → **55%** |
| Notices prompt attacks | 1,200 | **50%** |

All of it runs in [CI](.github/workflows/ci.yml) on every change. The rows are synthetic, and no
live AI model was used, so this measures the system around the model, not real customers.

## How it works

| Agent | Question it answers | Why a single comment can't answer it |
|---|---|---|
| **Listener** | Is anyone talking about us, tagged or not? | A mentions inbox only sees the people who @ you |
| **Pattern** | Is this the ninth report of the same thing? | No single comment says "there is an outage" |
| **Judge** | Customer, audience, troll or bot? | The words can be identical; the accounts aren't |
| **Ghostwriter** | What do we say that is true, and what do we fix? | The fix needs the ledger, the policy and a person |

```
every platform, tagged or not
        │
        ▼
   listener ──────────────►  dedupe, mark untagged
        │
        ▼
    triage                   cheapest model · a severity-5 item is never dropped
        │
        ▼
  pattern ──► judge ──► prioritise     how many? who? → one queue decision
        │                               (the only place a case closes unanswered)
        ▼
  retrieve ◄── policy index            33 clauses · local embeddings + BM25 · ₹0
        │
        ▼
 ghostwriter ──► ground_check ──┐       every claim must trace to a clause
        ▲                       │       not backed → rewrite (max 2) → a person
        └───────────────────────┘
        │
        ▼
      plan ──► lookup_transaction       propose the fix · code runs 9 checks
        │
        ▼
  review_gate ── interrupt() ──►  a person approves the reply and each money move
        │                         (a detected crisis always stops here)
        ▼
  publish ──► act ──► escalation ──► voice (WebRTC, same clauses) ──► close
               └─ re-validates, then executes approved actions through tools
                                                                       │
                                     consistency receipt · cost per case ◄┘
```

## Three decisions worth reading

- **AI suggests, code decides.** Nine named checks run against the ledger before a refund can even
  be offered for approval ([`actions.py`](sanwaad/actions.py)).
- **An approval covers one exact refund.** It is bound to a digest of the arguments. Change the
  amount or the payment afterwards and it is refused ([`tools/registry.py`](sanwaad/tools/registry.py)).
- **"Could not check" is never "fine".** A grounding check that did not run is *unverified*, and the
  case goes to a person ([`graph/nodes.py`](sanwaad/graph/nodes.py)).

## Run it

No API key needed: without one, simple stand-ins replace the model calls.

```bash
git clone https://github.com/Harshaaalll/sanwaad && cd sanwaad
pip install -r requirements.txt
python -m sanwaad.demo           # one case, start to finish
python -m sanwaad.api.server     # the review console, http://localhost:7870
python -m sanwaad.evals.bulk     # the tests above, on 1,000+ rows each
pytest tests -q
```

The first run downloads an embedding model of about 250 MB. Add `GOOGLE_API_KEY` to `.env` for Gemini.

## What is not proven

- No published score uses a live AI model yet, and no real support team has used this.
- The payments ledger and ticket desk are mocks. NimbusPay is made up.
- The voice call needs paid keys and has no automated test.
- Off-topic posts and disguised prompt attacks are still often missed. Refund checks do not rely on catching them.

## More

- [GUIDE.md](GUIDE.md): the console, evals, the support-agent loop, roles, deployment and code layout
- [sanwaad/DESIGN.md](sanwaad/DESIGN.md): the reasoning, as 22 short lessons
- [DEMO.md](DEMO.md): an eight-minute walkthrough · [CHANGELOG.md](CHANGELOG.md) · [CONTRIBUTING.md](CONTRIBUTING.md)

Built by Harshal Bhambhani. MIT licence.
