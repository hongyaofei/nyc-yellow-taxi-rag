"""Tests for compare_models.py. Run with: python -m tests.test_compare_models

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
import compare_models as compare
import embed
import retrieve
from tests.test_answer import USAGE, fake_client, reply, retrieval

OPUS, SONNET = compare.MODELS


def check_the_questions_are_as_agreed():
    items = compare.QUESTIONS
    assert [item["number"] for item in items] == list(range(1, 11))
    refused = [item["number"] for item in items
               if item["status"] == "insufficient_evidence"]
    assert refused == [9, 10], refused
    for item in items:
        assert bool(item["need"]) == (item["status"] == "answered"), item
    chunks, _ = embed.load_chunks()
    known = {chunk["chunk_id"] for chunk in chunks}
    named = [chunk_id for item in items for group in item["need"]
             for chunk_id in group]
    assert set(named) <= known, set(named) - known


def check_scores():
    two = compare.question(1, "q", "answered", [["a"], ["b", "c"]], "")
    none = compare.question(2, "q", "insufficient_evidence", [], "")
    cases = [
        (two, "answered", ["a", "c"], True, True, []),
        (two, "answered", ["a", "b", "d"], True, True, ["d"]),
        (two, "answered", ["a"], True, False, []),
        (two, "insufficient_evidence", [], False, False, []),
        (none, "insufficient_evidence", [], True, True, []),
        (none, "answered", ["a"], False, False, ["a"]),
        (none, "invalid_response", [], False, False, []),
    ]
    for item, status, cited, status_ok, citations_ok, extra in cases:
        result = compare.score(item, status, cited)
        assert result == {"status_ok": status_ok,
                          "citations_ok": citations_ok,
                          "extra": extra}, (status, cited, result)


def check_costs():
    million = {"input_tokens": 1_000_000, "output_tokens": 1_000_000}
    assert compare.cost(OPUS, million) == 24.0
    assert compare.cost(SONNET, million) == 12.0
    assert compare.cost(OPUS, None) == 0.0


def record(model, number, expected, status, seconds, ok=True):
    return {"model": model, "number": number, "expected": expected,
            "status": status, "status_ok": expected == status,
            "citations_ok": ok and expected == status, "seconds": seconds,
            "usage": USAGE, "cost": compare.cost(model, USAGE)}


def check_the_summary_and_reruns():
    no = "insufficient_evidence"
    records = [
        record(OPUS, 1, "answered", "answered", 2.0),
        record(SONNET, 1, "answered", no, 1.0),
        record(OPUS, 9, no, no, 4.0),
        record(SONNET, 9, no, "answered", 1.0),
        record(OPUS, 2, "answered", "answered", 3.0),
        record(SONNET, 2, "answered", "answered", 1.0),
    ]
    summary = compare.summarize(records)
    assert summary[OPUS] == {
        "runs": 3, "status_ok": 3, "citations_ok": 3,
        "correct_refusals": "1/1", "false_refusals": 0,
        "missed_refusals": 0, "no_usable_reply": 0, "mean_seconds": 3.0,
        "max_seconds": 4.0, "input_tokens": 3600, "output_tokens": 900,
        "cost": 0.0324}, summary[OPUS]
    other = summary[SONNET]
    assert other["correct_refusals"] == "0/1", other
    assert (other["false_refusals"], other["missed_refusals"]) == (1, 1), other
    assert compare.to_rerun(records) == [1, 9], compare.to_rerun(records)


def quietly(function, *arguments):
    """Call a function and return its result and what it printed."""
    with contextlib.redirect_stdout(io.StringIO()) as output:
        result = function(*arguments)
    return result, output.getvalue()


def check_a_run_takes_turns_and_saves():
    sent = []
    client = fake_client("end_turn", [{"type": "text", "text": reply()}], sent)
    items = compare.QUESTIONS[:2]
    with tempfile.TemporaryDirectory() as temp, retrieval():
        path = Path(temp, "result.json")
        records, _ = quietly(compare.run, items, 2, None, client, path)
        saved = json.loads(path.read_text(encoding="utf-8"))
    assert [request["model"] for request in sent] == [OPUS, SONNET] * 4
    assert [r["number"] for r in records] == [1, 1, 2, 2] * 2
    assert saved["records"] == records
    assert saved["summary"] == compare.summarize(records)
    assert records[0]["answer"] == "Cash." and records[0]["cited"] == ["a:01"]
    assert records[0]["cost"] == compare.cost(OPUS, USAGE)


def check_an_api_error_stops_the_run():
    sent = []

    def refuse(request):
        sent.append(request)
        return httpx2.Response(401, json={"type": "error", "error": {
            "type": "authentication_error", "message": "bad key"}})

    client = anthropic.Anthropic(
        api_key="not-a-real-key", max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(refuse)))
    with tempfile.TemporaryDirectory() as temp, retrieval():
        path = Path(temp, "result.json")
        records, _ = quietly(compare.run, compare.QUESTIONS, 1, None, client,
                             path)
    assert len(sent) == 1, len(sent)
    [only] = records
    assert only["status"] == "model_unavailable", only
    assert only["message"] == "AuthenticationError 401", only["message"]
    assert only["cost"] == 0.0 and not only["status_ok"], only


def check_nothing_is_sent_without_run():
    def forbidden():
        raise AssertionError("a client was created")

    def every_passage(query, index=None):
        chunks, _ = embed.load_chunks()
        return {"results": chunks}

    originals = (retrieve.load_index, retrieve.get_passages,
                 anthropic.Anthropic)
    retrieve.load_index = lambda: None
    retrieve.get_passages = every_passage
    anthropic.Anthropic = forbidden
    try:
        status, output = quietly(compare.main, [])
    finally:
        (retrieve.load_index, retrieve.get_passages,
         anthropic.Anthropic) = originals
    assert status == 0, output
    assert "Nothing was sent. --run would make 20 API calls." in output, output


def check_missing_evidence_stops_before_any_call():
    original = retrieve.load_index
    retrieve.load_index = lambda: None
    try:
        with retrieval():  # finds only the two made-up passages
            status, output = quietly(compare.main, ["--run", "--only", "1"])
    finally:
        retrieve.load_index = original
    assert status == 1 and "Nothing was sent" in output, output


CHECKS = [
    check_the_questions_are_as_agreed,
    check_scores,
    check_costs,
    check_the_summary_and_reruns,
    check_a_run_takes_turns_and_saves,
    check_an_api_error_stops_the_run,
    check_nothing_is_sent_without_run,
    check_missing_evidence_stops_before_any_call,
]


def main():
    # Keep the expected warnings off the screen.
    answer.logger.addHandler(logging.NullHandler())
    failures = 0
    for check in CHECKS:
        try:
            check()
        except Exception as error:  # a failed check can raise several types
            failures += 1
            print(f"FAIL [{check.__name__}]\n  {error!r}")
    print(f"{len(CHECKS) - failures} of {len(CHECKS)} checks passed.")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
