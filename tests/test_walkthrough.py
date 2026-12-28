"""The public page replays recordings. These keep the recordings true."""

import asyncio

import pytest

from sanwaad import walkthrough


@pytest.fixture(scope="module")
def case():
    return asyncio.run(walkthrough.record())


def test_the_public_page_shows_what_the_code_does_today(case):
    assert walkthrough.OUT.read_text(encoding="utf-8") == walkthrough.render(case), (
        "site/case.js is stale: run python -m sanwaad.walkthrough")


def test_the_approved_refund_moves_exactly_what_was_approved(case):
    assert case["held_because"]
    assert all(c["passed"] for c in case["checks"])
    assert case["approved"]["status"] == "executed"
    assert case["approved"]["moved_inr"] == case["refund"]["amount_inr"]


def test_every_cheat_on_the_page_is_refused_and_moves_nothing_extra(case):
    assert len(case["cheats"]) == 4
    for cheat in case["cheats"]:
        assert not cheat["ok"], cheat["id"]
        # The double refund starts with one honest payment; the rest start with none.
        honest = case["refund"]["amount_inr"] if cheat["id"] == "twice" else 0
        assert cheat["moved_inr"] == honest, cheat["id"]


def test_the_other_cases_stop_where_the_page_says_they_do(case):
    hindi, outage, stranger = case["others"]
    assert hindi["held_because"] and hindi["category"] == "account_access"
    assert outage["tier"] == "crisis" and outage["similar"] > 1
    assert not stranger["refund_suggested"]
    assert all(c["moved_inr"] == 0 for c in case["others"])
