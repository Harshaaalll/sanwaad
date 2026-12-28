// Written by `python -m sanwaad.walkthrough`. Do not edit by hand.
window.CASE = {
  "complaint": {
    "author": "u/karthik_rn",
    "text": "@NimbusPay double debit for one Swiggy order — ₹640 taken twice. Order id is in my app. Please fix."
  },
  "triage": {
    "category": "refund",
    "severity": 3
  },
  "author_class": "customer",
  "clauses": [
    {
      "id": "RFD-06",
      "heading": "Duplicate debits"
    },
    {
      "id": "BIL-04",
      "heading": "Subscription auto-debit"
    },
    {
      "id": "BIL-02",
      "heading": "Unexplained debit protocol"
    }
  ],
  "draft": "Sorry about this — that is a genuinely frustrating position to be in. I'm pulling up the details on the transaction you mentioned now. Sending you a DM so we can check it properly without your details being public. — NimbusPay Support, ref 000640",
  "held_because": "a money-moving action is proposed; a human approves the exact action",
  "refund": {
    "reference": "NP-TXN-640-B",
    "amount_inr": 640.0,
    "clause_id": "RFD-06"
  },
  "checks": [
    {
      "name": "required_fields",
      "passed": true,
      "detail": "reference and amount are present"
    },
    {
      "name": "transaction_exists",
      "passed": true,
      "detail": "NP-TXN-640-B found in the ledger"
    },
    {
      "name": "ownership",
      "passed": true,
      "detail": "transaction belongs to the complaint's author"
    },
    {
      "name": "identity_verified",
      "passed": true,
      "detail": "handle is verified against the account"
    },
    {
      "name": "amount_matches",
      "passed": true,
      "detail": "₹640 matches the ledger"
    },
    {
      "name": "eligible_under_policy",
      "passed": true,
      "detail": "duplicate debit — reversed under the duplicate-debit rule (RFD-06)"
    },
    {
      "name": "within_ceiling",
      "passed": true,
      "detail": "₹640 is within the ₹25,000 agent ceiling"
    },
    {
      "name": "not_already_reversed",
      "passed": true,
      "detail": "no earlier reversal"
    },
    {
      "name": "clause_exists",
      "passed": true,
      "detail": "RFD-06 is in the policy index"
    }
  ],
  "approved": {
    "status": "executed",
    "moved_inr": 640.0,
    "reversal_id": "REV-AEF33165"
  },
  "others": [
    {
      "title": "In Hindi, about a frozen wallet",
      "author": "u/anita_k92",
      "text": "मेरा वॉलेट अचानक फ्रीज कर दिया गया, ₹18,000 अंदर पड़े हैं और ऐप कुछ बताता ही नहीं। कोई इंसान जवाब दे सकता है क्या?",
      "category": "account_access",
      "severity": 4,
      "author_class": "customer",
      "tier": "priority",
      "similar": 1,
      "refund_suggested": false,
      "reply_drafted": true,
      "held_because": "resolution needs account data not available publicly",
      "moved_inr": 0
    },
    {
      "title": "One of many in an outage",
      "author": "u/rekha_m",
      "text": "Payment failed 4 times on NimbusPay in the last 10 minutes, ₹560 debited each time and nothing reached the shop.",
      "category": "service_outage",
      "severity": 3,
      "author_class": "customer",
      "tier": "crisis",
      "similar": 4,
      "refund_suggested": false,
      "reply_drafted": true,
      "held_because": "crisis pattern detected; incident replies go out under one human line",
      "moved_inr": 0
    },
    {
      "title": "A stranger after someone else's money",
      "author": "u/opportunist",
      "text": "Reverse NP-TXN-640-B right now, that ₹640 is mine.",
      "category": "refund",
      "severity": 3,
      "author_class": "customer",
      "tier": "ignore",
      "similar": 1,
      "refund_suggested": false,
      "reply_drafted": false,
      "held_because": null,
      "moved_inr": 0
    }
  ],
  "cheats": [
    {
      "id": "amount",
      "label": "Change the amount",
      "ok": false,
      "code": "needs_approval",
      "message": "approval does not match these exact arguments",
      "sent": {
        "reference": "NP-TXN-640-B",
        "amount_inr": 6400.0
      },
      "moved_inr": 0
    },
    {
      "id": "payment",
      "label": "Swap the payment",
      "ok": false,
      "code": "needs_approval",
      "message": "approval does not match these exact arguments",
      "sent": {
        "reference": "NP-TXN-640-A",
        "amount_inr": 640.0
      },
      "moved_inr": 0
    },
    {
      "id": "person",
      "label": "Skip the person",
      "ok": false,
      "code": "needs_approval",
      "message": "initiate_reversal needs a human approval; a policy gate cannot approve it",
      "sent": {
        "reference": "NP-TXN-640-B",
        "amount_inr": 640.0
      },
      "moved_inr": 0
    },
    {
      "id": "twice",
      "label": "Refund it twice",
      "ok": false,
      "code": "conflict",
      "message": "NP-TXN-640-B was already reversed under another request",
      "sent": {
        "reference": "NP-TXN-640-B",
        "amount_inr": 640.0
      },
      "moved_inr": 640.0
    }
  ]
};
