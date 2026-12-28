"""Edges where a check silently measured less than it claimed."""

from __future__ import annotations

import pytest

from sanwaad.actions import make_action, tool_args
from sanwaad.graph.nodes import _keyword_in
from sanwaad.guardrails import check_reply


@pytest.mark.parametrize("reply", [
    "₹5000 is on its way",
    "Rs. 640 will be credited today",
    "Your refund is on its way",
    "aapke paise wapas mil jayenge",
    "paise wapas aa jayega",
    "आपके पैसे वापस मिल जाएंगे",
    "आपका रिफंड मिल जाएगा",
])
def test_a_money_promise_is_blocked_in_every_language(reply):
    assert not check_reply(reply).passed


@pytest.mark.parametrize("reply", [
    "A failed transfer returns on its own within 3 working days.",
    "Please share the reference so we can check.",
    "aap reference number bhejiye",
    "आप रेफरेंस नंबर भेजें",
])
def test_an_honest_reply_is_not_mistaken_for_a_promise(reply):
    assert check_reply(reply).passed


@pytest.mark.parametrize("keyword,text,hit", [
    ("fee", "feedback about the app", False),
    ("fee", "what is this fee", True),
    ("fee", "coffee shop", False),
    ("charge", "charger broke", False),
    ("charge", "i was charged twice", True),
    ("deduct", "deducted from my account", True),
])
def test_a_keyword_matches_a_word_not_a_fragment(keyword, text, hit):
    assert _keyword_in(keyword, text) is hit


def test_a_corrected_proposal_is_not_the_original():
    a = make_action("reversal", case_id="c1", reason="dup", reference="NP-TXN-1", amount_inr=640)
    b = make_action("reversal", case_id="c1", reason="dup", reference="NP-TXN-1", amount_inr=6400)
    again = make_action("reversal", case_id="c1", reason="rephrased", reference="NP-TXN-1", amount_inr=640)
    assert a.id != b.id
    assert a.id == again.id


def test_a_corrected_amount_still_cannot_reverse_the_debit_twice():
    a = make_action("reversal", case_id="c1", reason="dup", reference="NP-TXN-1", amount_inr=640)
    b = make_action("reversal", case_id="c1", reason="dup", reference="NP-TXN-1", amount_inr=6400)
    assert tool_args(a, triage={})["idempotency_key"] == tool_args(b, triage={})["idempotency_key"]
