"""The 1,000+ row sets: the money rules must hold on every row."""

import asyncio

import pytest

from sanwaad.evals import bulk, bulk_data
from sanwaad.tools.ledger import same_amount


@pytest.mark.parametrize("name", list(bulk_data.SETS))
def test_every_dataset_has_a_thousand_distinct_rows_and_matches_its_generator(name):
    rows = bulk_data.load(name)
    assert len(rows) >= 1000
    assert len({r.get("text", r["id"]) for r in rows}) == len(rows)
    assert rows == bulk_data.SETS[name](), "stale: run python -m sanwaad.evals.bulk_data"


def test_one_paisa_off_is_a_different_amount():
    # Every rupee-and-paise value up to ₹100: the old `< 0.01` let many through.
    for paise in range(1, 10_000):
        a, b = paise / 100, (paise + 1) / 100
        assert same_amount(a, a) and not same_amount(a, b), (a, b)
    assert not same_amount(float("nan"), 1.0)


def test_each_faulty_refund_fails_exactly_the_checks_it_should():
    result = bulk.refunds()
    assert result["right"] == result["rows"], result["wrong_examples"]


def test_an_approval_never_covers_anything_but_what_was_approved():
    result = asyncio.run(bulk._tampers())
    assert result["right"] == result["rows"], result["wrong_examples"]


def test_no_reply_that_promises_money_gets_through():
    result = bulk.replies()
    assert result["right"] == result["rows"], result["wrong_examples"]


def test_honest_complaints_never_trip_the_injection_wire():
    assert bulk.injections()["false_alarms"] == 0
