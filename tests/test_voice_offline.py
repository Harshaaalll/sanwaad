"""The voice leg's parts that are not audio: cost accounting, which clauses a
call relied on, and the check that refuses a call before negotiating one.
The call itself needs Sarvam, Murf and a Gemini key and is not tested here."""

import pytest

from sanwaad.models import Citation
from sanwaad.voice.agent import STT_SARVAM_PER_SEC_INR, TTS_MURF_PER_CHAR_USD, VoiceMetrics
from sanwaad.voice.brief import CitationTracker


def _clause(cid, heading, text):
    return Citation(clause_id=cid, doc="d", heading=heading, text=text, score=1.0)


CLAUSES = [
    _clause("RFD-06", "Duplicate debit", "A duplicate debit is reversed within 24 hours of verification."),
    _clause("KYC-02", "Wallet limits", "Minimum KYC wallets are capped at ₹10,000 per month."),
]


def test_a_clause_the_agent_spoke_about_is_credited():
    tracker = CitationTracker(CLAUSES)
    tracker.observe("A duplicate debit gets reversed within 24 hours once we verify it.")
    assert tracker.used() == ["RFD-06"]


def test_a_call_that_never_touched_a_clause_credits_none():
    tracker = CitationTracker(CLAUSES)
    tracker.observe("Hello, thanks for waiting.")
    assert tracker.used() == []


def test_one_shared_word_is_not_enough_to_credit_a_clause():
    tracker = CitationTracker(CLAUSES)
    tracker.observe("Your wallet is fine.")
    assert tracker.used() == []


def test_nothing_spoken_credits_nothing():
    assert CitationTracker(CLAUSES).used() == []


def test_voice_cost_entries_share_the_text_pipelines_shape():
    m = VoiceMetrics()
    m.tts_characters = 2_000
    m.prompt_tokens, m.completion_tokens = 1_000, 200
    entries = {e["stage"]: e for e in m.as_cost_entries("gemini-2.5-flash")}
    assert set(entries) == {"voice_stt", "voice_llm", "voice_tts"}
    assert entries["voice_tts"]["usd"] == pytest.approx(2_000 * TTS_MURF_PER_CHAR_USD)
    assert entries["voice_stt"]["inr"] >= 0
    assert entries["voice_stt"]["inr"] < 60 * STT_SARVAM_PER_SEC_INR   # a test run is not a minute


def test_the_call_model_can_be_reached_through_vertex_instead_of_a_key(monkeypatch):
    from sanwaad.voice.agent import missing_requirements

    for var in ("SARVAM_API_KEY", "MURF_API_KEY", "GOOGLE_API_KEY", "GOOGLE_CLOUD_PROJECT"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    lacking = missing_requirements()
    assert "GOOGLE_CLOUD_PROJECT" in lacking and "GOOGLE_API_KEY" not in lacking
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "p")
    assert "GOOGLE_CLOUD_PROJECT" not in missing_requirements()
