"""Tests for evaluate.py. Run with: python -m tests.test_evaluate

Retrieval and the model are replaced, so no key is needed and nothing is sent.
The chunk files from chunk.py are read to check the expected chunk IDs.
"""

import contextlib
import io
import json
import logging
import tempfile
from pathlib import Path

import anthropic
import httpx2

import answer
import embed
import evaluate
from tests.test_answer import fake_client, reply, retrieval

# The passages that the replaced retrieval of test_answer returns.
ITEM = evaluate.question(1, "What is Cash?", "answered", [["a:01"]])


def check_the_questions_match_the_document():
    items = evaluate.QUESTIONS
    assert [item["number"] for item in items] == list(range(1, 11))
    refused = [item["number"] for item in items
               if item["status"] == evaluate.REFUSED]
    assert refused == [8, 9, 10], refused
    chunks, _ = embed.load_chunks()
    known = {chunk["chunk_id"] for chunk in chunks}
    named = {chunk_id for item in items for group in item["need"]
             for chunk_id in group}
    assert named <= known, named - known
    path = evaluate.extract.ROOT / "docs" / "evaluation.md"
    text = path.read_text(encoding="utf-8")
    for item in items:
        heading = f"### Q{item['number']}. {item['question']}\n"
        assert heading in text, heading


def check_retrieval_verdicts():
    cases = [([["a"], ["b", "c"]], ["a", "c"], "Pass"),
             ([["a"], ["b", "c"]], ["a"], "Fail"),
             ([["a"]], [], "Fail"),
             ([], ["a"], "N/A")]
    for need, ids, expected in cases:
        result = evaluate.retrieval_verdict(need, ids)
        assert result == expected, (need, ids, result)


def check_a_record_keeps_what_was_retrieved_and_answered():
    client = fake_client("end_turn", [{"type": "text", "text": reply()}], [])
    with retrieval():
        record = evaluate.run_one(ITEM, None, client)
    assert [p["chunk_id"] for p in record["retrieved"]] == ["b:02", "a:01"]
    assert [c["chunk_id"] for c in record["citations"]] == ["a:01"]
    assert (record["status"], record["answer"]) == ("answered", "Cash.")
    assert record["retrieval"] == "Pass"
    assert record["status_as_expected"] and record["needed_cited"]

    refusal = evaluate.question(2, "What is Cash?", evaluate.REFUSED, [])
    with retrieval():
        record = evaluate.run_one(refusal, None, client)
    assert record["retrieval"] == "N/A"
    assert not record["status_as_expected"] and record["needed_cited"] is None


def check_a_run_stops_on_a_failed_call_and_is_saved():
    def handle(request):
        return httpx2.Response(401, json={"type": "error", "error": {
            "type": "authentication_error", "message": "bad key"}})

    client = anthropic.Anthropic(
        api_key="not-a-real-key", max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(handle)))
    with retrieval(), tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "run.json"
        with contextlib.redirect_stdout(io.StringIO()):
            records = evaluate.run([ITEM, ITEM], None, client, path)
        saved = json.loads(path.read_text(encoding="utf-8"))
    assert [r["status"] for r in records] == ["model_unavailable"]
    assert saved["records"] == records
    assert saved["settings"]["model"] == answer.MODEL


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    checks = [value for name, value in list(globals().items())
              if name.startswith("check_")]
    for check in checks:
        check()
    print(f"{len(checks)} checks passed")
