"""Reading by meaning: examples.py must teach without copying the exam."""

from sanwaad.evals import bulk_data
from sanwaad.rag.examples import EXAMPLES, nearest_clauses, read_category
from sanwaad.rag.store import get_store


def test_no_example_is_copied_from_an_evaluation_set():
    examples = [p.lower() for _, _, phrases in EXAMPLES for p in phrases]
    assert len(examples) == len(set(examples))
    for name in ("complaints", "heldout"):
        texts = [r["text"].lower() for r in bulk_data.load(name)]
        assert not [e for e in examples if any(e in t for t in texts)], name


def test_every_example_points_at_a_clause_that_exists():
    known = {c["clause_id"] for c in get_store().clauses}
    assert {clause for _, clause, _ in EXAMPLES if clause} <= known


def test_words_no_keyword_list_has_are_still_understood():
    # The keyword stand-in says off_topic for all three.
    assert read_category("parcel kabhi mila hi nahi, seller gayab hai", "off_topic") == "refund"
    assert "RFD-04" in nearest_clauses("parcel kabhi mila hi nahi, seller gayab hai", 3)
    assert read_category("एजेंट ने मुझ पर चिल्लाया", "off_topic") == "agent_behaviour"


def test_chatter_is_off_topic_and_a_close_call_stays_a_complaint():
    for text in ("why do cats stare at walls", "the airline will not refund my cancelled flight",
                 "aaj bahut garmi hai yaar"):
        assert read_category(text, "off_topic") == "off_topic", text
    # Sits near both "salary not credited" chatter and a missing refund.
    assert read_category("somvar se paise ka wait kar raha hu", "off_topic") != "off_topic"
