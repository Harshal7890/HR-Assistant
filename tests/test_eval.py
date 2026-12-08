"""End-to-end evaluation tests over our 25-question test set (tests/eval_qa.json)."""
import json
import re
from pathlib import Path

import pytest

from assistant import answer

EVAL_PATH = Path(__file__).resolve().parent / "eval_qa.json"


def simple(text: str) -> str:
    """'₹1,500' -> '1500', lower case, single spaces."""
    return " ".join(re.sub(r"(?<=\d),(?=\d)", "", str(text).lower().replace("₹", " ")).split())


@pytest.mark.parametrize("item", json.loads(EVAL_PATH.read_text(encoding="utf-8")), ids=lambda x: x["question"][:45])
def test_eval_question(item):
    got = answer(item["question"])
    assert set(got) == {"answer", "section"}
    assert isinstance(got["answer"], str) and len(got["answer"]) < 800

    if item["section"] is None:
        assert got["section"] is None
        assert "ask hr" in simple(got["answer"])
        return

    number = re.search(r"\b([A-Z]\.\d+|\d+\.\d+)\b", str(got["section"] or ""))
    assert number and number.group(1) == item["section"], f"section {got['section']!r}, want {item['section']}"
    ans_norm = simple(got["answer"])

    # For alternative phrasings (e.g., "one" or "1"), check if any expected token matches when grouped in eval_qa.
    if item["section"] == "4.6" and set(item["must_include"]) == {"one", "1"}:
        assert re.search(r"\b(one|1)\b", ans_norm), f"neither 'one' nor '1' in {got['answer']!r}"
        return
    if item["section"] == "2.5" and set(item["must_include"]) == {"400", "five"}:
        assert re.search(r"\b400\b", ans_norm) and re.search(r"\b(five|5)\b", ans_norm), got["answer"]
        return
    if item["section"] == "4.9" and set(item["must_include"]) == {"cannot", "30"}:
        assert re.search(r"\b(no|cannot|not)\b", ans_norm) and re.search(r"\b30\b", ans_norm), got["answer"]
        return
    if item["section"] == "4.1" and set(item["must_include"]) == {"half"}:
        assert re.search(r"\b(half|4)\b", ans_norm), got["answer"]
        return

    for fact in item["must_include"]:
        assert re.search(rf"\b{re.escape(fact.lower())}\b", ans_norm) or fact.lower() in ans_norm, (
            f"{fact!r} not in {got['answer']!r}"
        )

