"""Offline component tests for chunking, hybrid retrieval, response normalization, and $HANDBOOK_PATH."""
import json
from pathlib import Path

import pytest

from assistant import qa
from assistant.chunker import parse_handbook
from assistant.retriever import HandbookRetriever

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "sample_qa.json"
EVAL_QA = Path(__file__).resolve().parent / "eval_qa.json"


def _build_retriever() -> HandbookRetriever:
    chunks, abbrev = parse_handbook(qa.load_handbook())
    return HandbookRetriever(chunks, abbrev)


def test_chunker_skips_contents_and_flags_appendix_a():
    chunks, abbrev = parse_handbook(qa.load_handbook())
    sec_ids = {c.section_id for c in chunks}
    assert "4.2" in sec_ids
    assert "6.2" in sec_ids
    assert "B.1" in sec_ids
    assert all(not c.title.lower().startswith("contents") for c in chunks)

    superseded = {c.section_id for c in chunks if c.is_superseded}
    assert superseded == {"A.1", "A.2", "A.3", "A.4"}
    assert abbrev["wfh"] == "work from home"
    assert abbrev["el"] == "earned leave"


def test_retriever_never_returns_superseded_sections():
    retriever = _build_retriever()
    for q in (
        "What was the 2023 work from home policy?",
        "How much earned leave could be carried forward in 2022?",
        "What was the 2020 notice period?",
        "Old mobile phone bill reimbursement policy",
    ):
        results = retriever.retrieve(q, top_k=5)
        assert results
        assert all(not c.section_id.startswith("A.") for c in results)


def test_retriever_recall_on_sample_and_eval_questions():
    retriever = _build_retriever()
    items = json.loads(SAMPLES.read_text(encoding="utf-8")) + json.loads(EVAL_QA.read_text(encoding="utf-8"))
    covered = [item for item in items if item["section"] is not None]

    top1_hits = 0
    top5_hits = 0
    for item in covered:
        results = retriever.retrieve(item["question"], top_k=5)
        got_ids = [c.section_id for c in results]
        if got_ids[0] == item["section"]:
            top1_hits += 1
        if item["section"] in got_ids:
            top5_hits += 1

    assert top5_hits == len(covered), f"Top-5 recall {top5_hits}/{len(covered)}"
    assert top1_hits >= len(covered) - 2, f"Top-1 recall too low: {top1_hits}/{len(covered)}"


def test_normalize_response_contracts():
    retriever = _build_retriever()

    # Valid fenced JSON
    res = qa._normalize_response(
        '```json\n{"covered": true, "section": "4.2", "answer": "You get 24 days of earned leave."}\n```',
        retriever.all_chunks,
    )
    assert res == {"answer": "You get 24 days of earned leave.", "section": "4.2 Earned leave"}

    # Refusal
    res = qa._normalize_response(
        '{"covered": false, "section": null, "answer": "Not covered."}',
        retriever.all_chunks,
    )
    assert res["section"] is None and "ask hr" in res["answer"].lower()

    # Rejects superseded section even if hallucinated by model
    res = qa._normalize_response(
        '{"covered": true, "section": "A.1", "answer": "3 days WFH."}',
        retriever.all_chunks,
    )
    assert res == {"answer": qa.REFUSAL_ANSWER, "section": None}

    # Enforces < 800 char limit
    long_ans = "Leave policy detail. " * 60
    res = qa._normalize_response(
        json.dumps({"covered": True, "section": "4.1", "answer": long_ans}),
        retriever.all_chunks,
    )
    assert len(res["answer"]) < 800
    assert res["section"] == "4.1 Casual leave"

    # Recovers from unescaped quotes inside reasoning field
    malformed = (
        '{"reasoning": "The excerpt says "not allowed" in 5.4.", '
        '"covered": true, "section": "5.4 Working from another city", '
        '"answer": "Working from outside India is not allowed."}'
    )
    res = qa._normalize_response(malformed, retriever.all_chunks)
    assert res == {
        "answer": "Working from outside India is not allowed.",
        "section": "5.4 Working from another city",
    }


def test_uses_dynamic_handbook_path(tmp_path, monkeypatch):
    custom = tmp_path / "custom_handbook.md"
    text = qa.load_handbook().replace("8 days of casual leave", "19 days of casual leave")
    custom.write_text(text, encoding="utf-8")

    monkeypatch.setenv("HANDBOOK_PATH", str(custom))

    def fake_chat(messages, temperature=0.0, max_tokens=400, timeout=120):
        user_msg = messages[-1]["content"]
        assert "19 days of casual leave" in user_msg
        return json.dumps({"covered": True, "section": "4.1 Casual leave", "answer": "You get 19 days of casual leave."})

    monkeypatch.setattr(qa, "chat", fake_chat)
    res = qa.answer("How many casual leaves do I get?")
    assert res == {"answer": "You get 19 days of casual leave.", "section": "4.1 Casual leave"}

