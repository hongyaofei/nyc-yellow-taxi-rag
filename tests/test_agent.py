"""Tests for agent.py. Run with: python -m tests.test_agent

The model is replaced by a fake network layer under the real SDK client, so no
request leaves the machine and no key is needed. Its replies are written by
hand, so these tests do not show which tool the real model picks. Retrieval is
replaced too; trips are read from the January 2024 files.
"""

import contextlib
import json
import logging
from types import SimpleNamespace
from unittest import TestCase, mock

import anthropic
import httpx2

import agent
import answer
import retrieve
from trip_lookup import get_trip

QUESTION = "Tell me about zebra trip 2024-01:0."
MODEL_TEXT = "Zebra words from the model."
USAGE = {"input_tokens": 100, "output_tokens": 20}
THINKING = {"type": "thinking", "thinking": "", "signature": "sig"}
PASSAGES = [
    {"chunk_id": "a:01", "source_file": "a.pdf",
     "document_date": "2019-09-23", "text": "Cash – 2", "pages": [1],
     "match_type": "semantic", "similarity": 0.7},
]


def text_block(text=MODEL_TEXT):
    return {"type": "text", "text": text}


def tool_block(name, block_id="toolu_1", **arguments):
    return {"type": "tool_use", "id": block_id, "name": name,
            "input": arguments}


def called(name, **arguments):
    """A first reply that calls one tool."""
    return "tool_use", [THINKING, tool_block(name, **arguments)]


WORDED = ("end_turn", [text_block("The trip took 0h 19m 48s.")])


def fake_client(replies, sent):
    """Return a client that answers its requests with replies, in order."""
    queue = list(replies)

    def handle(request):
        sent.append(json.loads(request.content))
        reply = queue.pop(0)
        if isinstance(reply, int):
            return httpx2.Response(reply, json={"type": "error", "error": {
                "type": "error", "message": QUESTION}})
        stop_reason, content = reply
        return httpx2.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant",
            "model": "claude-opus-5-6", "content": content,
            "stop_reason": stop_reason, "stop_sequence": None,
            "usage": USAGE})

    return anthropic.Anthropic(
        api_key="not-a-real-key", max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(handle)))


def ask(*replies, question=QUESTION):
    """Ask a question of a model that gives these replies.

    Return the result and the requests that were sent.
    """
    sent = []
    return agent.ask(question, fake_client(replies, sent)), sent


def total(calls):
    return {key: value * calls for key, value in USAGE.items()}


@contextlib.contextmanager
def retrieval(status="ok", message=None):
    """Make retrieval return PASSAGES, or fail. Yield what it was asked."""
    asked = []

    def get_passages(query, index=None, request_id=None):
        asked.append((query, request_id))
        return {"request_id": request_id, "status": status,
                "message": message,
                "results": PASSAGES if status == "ok" else []}

    with mock.patch.object(retrieve, "get_passages", get_passages):
        yield asked


@contextlib.contextmanager
def no_lookup():
    """Fail the check if a trip is looked up."""
    with mock.patch.object(agent, "get_trip") as lookup:
        yield
    lookup.assert_not_called()


def check_the_tools_are_strict_and_closed():
    assert [item["name"] for item in agent.TOOLS] == [
        "get_trip_by_id", "get_trip_by_position", "search_documents",
        "cannot_answer"]
    for item in agent.TOOLS:
        schema = item["input_schema"]
        assert item["strict"] is True, item["name"]
        assert schema["additionalProperties"] is False, item["name"]
        assert schema["required"] == list(schema["properties"]), item["name"]
    assert agent.SCHEMAS["search_documents"]["properties"] == {}
    assert agent.SCHEMAS["cannot_answer"]["properties"]["reason"]["enum"] == [
        "missing_trip_reference", "multiple_requests", "out_of_scope"]


def check_an_explicit_id_is_not_changed():
    trip, position = agent.look_up_trip("get_trip_by_id",
                                        {"trip_id": "2024-01:5"})
    assert position is None
    assert trip == get_trip("2024-01:5") and trip["trip_id"] == "2024-01:5"


def check_a_position_counts_from_one():
    for asked, trip_id in [(1, "2024-01:0"), (5, "2024-01:4")]:
        trip, position = agent.look_up_trip(
            "get_trip_by_position", {"month": "2024-01", "position": asked})
        assert (position, trip["trip_id"]) == (asked, trip_id), trip
        assert trip == get_trip(trip_id), trip
    assert agent.look_up_trip(
        "get_trip_by_position",
        {"month": "2024-01", "position": 1})[0]["duration_seconds"] == 1188


def check_a_position_without_a_month_is_not_looked_up():
    with no_lookup():
        trip, _ = agent.look_up_trip("get_trip_by_position",
                                     {"month": None, "position": 5})
    assert trip == {"error": "The month and year are missing. Available "
                             "months: 2024-01."}, trip


def check_a_position_below_one_is_not_looked_up():
    for position in [0, -1]:
        with no_lookup():
            trip, _ = agent.look_up_trip(
                "get_trip_by_position",
                {"month": "2024-01", "position": position})
        assert "1 or more" in trip["error"], trip


def check_lookup_errors_are_passed_on():
    cases = [
        ("get_trip_by_id", {"trip_id": "trip five"}, "Invalid trip ID"),
        ("get_trip_by_id", {"trip_id": "2023-05:1"}, "No data for month"),
        ("get_trip_by_position", {"month": "2024-01", "position": 10 ** 8},
         "out of range"),
    ]
    for name, arguments, expected in cases:
        trip, _ = agent.look_up_trip(name, arguments)
        assert expected in trip["error"], (arguments, trip)


def check_tool_calls_are_checked_against_their_definition():
    agent.check_call("get_trip_by_position", {"month": None, "position": 5})
    agent.check_call("search_documents", {})
    bad = [
        ("run_sql", {}),
        ("get_trip_by_id", {}),
        ("get_trip_by_id", {"trip_id": "2024-01:0", "path": "/etc"}),
        ("get_trip_by_id", {"trip_id": 5}),
        ("get_trip_by_id", None),
        ("get_trip_by_position", {"month": "2024-01", "position": "5"}),
        ("get_trip_by_position", {"month": "2024-01", "position": 5.0}),
        ("get_trip_by_position", {"month": "2024-01", "position": True}),
        ("get_trip_by_position", {"month": "2024-01", "position": None}),
        ("cannot_answer", {"reason": "bored"}),
        ("search_documents", {"question": "?"}),
    ]
    for name, arguments in bad:
        try:
            agent.check_call(name, arguments)
        except ValueError:
            continue
        raise AssertionError(f"accepted: {name} {arguments}")


def check_free_text_is_not_logged_as_an_argument():
    assert agent.safe_arguments({"trip_id": "my zebra"}) == {
        "trip_id": "<invalid>"}
    assert agent.safe_arguments({"month": "zebra", "position": 5}) == {
        "month": "<invalid>", "position": 5}
    for arguments in [{"trip_id": "2024-01:0"},
                      {"month": None, "position": 5},
                      {"reason": "out_of_scope"}]:
        assert agent.safe_arguments(arguments) == arguments


def check_the_request_has_the_agreed_settings():
    _, [request] = ask(called("cannot_answer", reason="out_of_scope"))
    assert request == {
        "model": "claude-opus-5-6", "max_tokens": 16000,
        "system": agent.SYSTEM_PROMPT, "tools": agent.TOOLS,
        "tool_choice": {"type": "auto"},
        "output_config": {"effort": "medium"},
        "messages": [{"role": "user", "content": QUESTION}]}, request


def check_a_trip_is_looked_up_and_worded():
    first = called("get_trip_by_id", trip_id="2024-01:0")
    result, sent = ask(first, WORDED)
    trip = get_trip("2024-01:0")
    assert result == {
        "request_id": result["request_id"], "status": "answered",
        "message": None, "route": "get_trip_by_id",
        "answer": "The trip took 0h 19m 48s.", "citations": [], "trip": trip,
        "usage": total(2)}, result

    route, word = sent
    assert {**word, "messages": None} == {**route, "messages": None}
    question, reply, returned = word["messages"]
    assert question == route["messages"][0]
    # Thinking and tool call go back exactly as they came.
    assert reply == {"role": "assistant", "content": first[1]}, reply
    [block] = returned["content"]
    assert returned["role"] == "user"
    assert block["type"] == "tool_result" and block["is_error"] is False
    assert block["tool_use_id"] == "toolu_1"
    assert json.loads(block["content"]) == trip


def check_a_position_is_told_to_the_model():
    result, sent = ask(
        called("get_trip_by_position", month="2024-01", position=5), WORDED)
    [block] = sent[1]["messages"][2]["content"]
    assert json.loads(block["content"]) == {
        "position": 5, **get_trip("2024-01:4")}
    assert result["trip"] == get_trip("2024-01:4"), result["trip"]


def check_a_lookup_error_is_worded_as_an_error():
    wording = "Which month and year? Please send the whole question again."
    result, sent = ask(
        called("get_trip_by_position", month=None, position=5),
        ("end_turn", [text_block(wording)]))
    [block] = sent[1]["messages"][2]["content"]
    assert block["is_error"] is True, block
    assert result["status"] == "trip_error", result
    assert result["answer"] == wording, result
    assert result["message"].startswith("The month and year"), result


def check_only_one_tool_is_run():
    first = called("get_trip_by_id", trip_id="2024-01:0")
    again = called("get_trip_by_id", trip_id="2024-01:1")
    with mock.patch.object(agent, "get_trip", wraps=get_trip) as lookup:
        result, sent = ask(first, again)
    assert lookup.call_count == 1 and len(sent) == 2
    assert result["status"] == "invalid_response", result
    assert result["answer"] is None, result
    assert result["trip"] == get_trip("2024-01:0"), result


def check_an_unusable_wording_gives_no_answer():
    cases = [
        (("max_tokens", [text_block()]), "invalid_response"),
        (("refusal", [text_block()]), "model_refused"),
        (("schema_enforcement_failed", []), "invalid_response"),
        (("end_turn", []), "invalid_response"),
        (("end_turn", [text_block("  ")]), "invalid_response"),
    ]
    for second, status in cases:
        result, _ = ask(called("get_trip_by_id", trip_id="2024-01:0"), second)
        assert result["status"] == status, (second, result)
        assert result["answer"] is None, result
        assert result["trip"] == get_trip("2024-01:0"), result
        assert result["usage"] == total(2), result


def check_a_document_question_keeps_its_answer_and_citations():
    reply = json.dumps({"status": "answered", "answer": "Cash.",
                        "evidence_ids": ["a:01"]})
    question = "What does payment_type 2 mean?"
    with retrieval() as asked:
        result, sent = ask(called("search_documents"),
                           ("end_turn", [text_block(reply)]),
                           question=question)
    # The question reaches retrieval as typed, under the same request ID.
    assert asked == [(question, result["request_id"])], asked
    assert result == {
        "request_id": result["request_id"], "status": "answered",
        "message": None, "route": "search_documents", "answer": "Cash.",
        "citations": answer.build_citations(["a:01"], PASSAGES),
        "trip": None, "usage": total(2)}, result
    assert sent[1] == answer.build_request(question, PASSAGES), sent[1]


def check_missing_evidence_is_passed_on():
    reply = json.dumps({"status": "insufficient_evidence",
                        "answer": "The rate is missing.", "evidence_ids": []})
    with retrieval():
        result, _ = ask(called("search_documents"),
                        ("end_turn", [text_block(reply)]))
    assert result["status"] == "insufficient_evidence", result
    assert result["answer"] == "The rate is missing.", result
    assert result["citations"] == [], result


def check_a_failed_retrieval_is_passed_on():
    with retrieval("index_missing", "no knowledge base"):
        result, sent = ask(called("search_documents"))
    assert len(sent) == 1, sent
    assert result["status"] == "index_missing", result
    assert result["message"] == "no knowledge base", result
    assert result["answer"] is None and result["usage"] == total(1), result


def check_fixed_replies_do_not_use_model_text():
    for reason, fixed in agent.REPLIES.items():
        stop_reason, content = called("cannot_answer", reason=reason)
        with no_lookup():
            result, sent = ask((stop_reason, content + [text_block()]))
        assert len(sent) == 1, sent
        assert result["status"] == reason, result
        assert result["answer"] == fixed, result
        assert result["route"] == "cannot_answer", result
        assert MODEL_TEXT not in json.dumps(result), result


def check_text_without_a_tool_is_never_shown():
    result, sent = ask(("end_turn", [text_block()]))
    assert len(sent) == 1, sent
    assert result["status"] == "routing_failed", result
    assert result["answer"].endswith(agent.SCOPE), result
    assert result["route"] is None, result
    assert MODEL_TEXT not in json.dumps(result), result


def check_several_tool_calls_run_none():
    calls = [tool_block("get_trip_by_id", trip_id="2024-01:0"),
             tool_block("search_documents", "toolu_2")]
    with no_lookup(), retrieval() as asked:
        result, sent = ask(("tool_use", calls))
    assert len(sent) == 1 and asked == [], (sent, asked)
    assert result["status"] == "multiple_requests", result
    assert result["answer"] == agent.REPLIES["multiple_requests"], result
    assert result["route"] is None, result


def check_a_bad_tool_call_is_not_run():
    for block in [tool_block("run_sql", query="DROP TABLE trips"),
                  tool_block("get_trip_by_id", trip_id=1)]:
        with no_lookup():
            result, sent = ask(("tool_use", [block]))
        assert len(sent) == 1, sent
        assert result["status"] == "invalid_response", result
        assert result["answer"] is None and result["route"] is None, result


def check_no_tool_runs_after_an_abnormal_stop():
    call = tool_block("get_trip_by_id", trip_id="2024-01:0")
    cases = [("max_tokens", "invalid_response"),
             ("schema_enforcement_failed", "invalid_response"),
             ("pause_turn", "invalid_response"),
             ("refusal", "model_refused")]
    for stop_reason, status in cases:
        with no_lookup():
            result, _ = ask((stop_reason, [call]))
        assert result["status"] == status, (stop_reason, result)
        assert result["answer"] is None, result
    result, _ = ask(("tool_use", []))
    assert result["status"] == "invalid_response", result


def check_an_empty_question_is_not_sent():
    for question in ["", "  \n", None]:
        result, sent = ask(question=question)
        assert sent == [], sent
        assert result["status"] == "invalid_query", result
        assert result["usage"] is None, result


def check_api_errors_are_reported_without_their_text():
    result, _ = ask(429)
    assert result["status"] == "model_unavailable", result
    assert result["message"] == "RateLimitError 429", result
    assert result["answer"] is None and result["usage"] is None, result

    result, _ = ask(called("get_trip_by_id", trip_id="2024-01:0"), 500)
    assert result["status"] == "model_unavailable", result
    assert result["trip"] == get_trip("2024-01:0"), result
    assert result["answer"] is None and result["usage"] == total(1), result


def check_a_broken_lookup_is_reported_as_failed():
    error = OSError("cannot read /private/zebra.parquet")
    with mock.patch.object(agent, "get_trip", side_effect=error):
        result, sent = ask(called("get_trip_by_id", trip_id="2024-01:0"))
    assert len(sent) == 1, sent
    assert (result["status"], result["message"]) == ("failed", "OSError")
    assert result["answer"] is None and result["trip"] is None, result


def logged(*replies, question=QUESTION):
    """Ask a question and return the result and every line that was logged."""
    with TestCase().assertLogs(level="INFO") as logs:
        result, _ = ask(*replies, question=question)
    return result, [line for line in logs.output
                    if not line.startswith("INFO:httpx")]


def check_a_trip_is_traced_under_one_id():
    result, lines = logged(
        called("get_trip_by_id", trip_id="2024-01:0"), WORDED)
    steps = [line.split()[1] for line in lines]
    assert steps == ["step=route", "step=tool", "step=tool", "step=word",
                     "step=done"], lines
    for line in lines:
        assert f"request_id={result['request_id']}" in line, line
        assert "zebra" not in line.lower() and "19m" not in line, line
    assert "tool=get_trip_by_id arguments={'trip_id': '2024-01:0'}" in lines[1]
    assert "outcome=ok" in lines[2], lines
    assert "status=answered route=get_trip_by_id" in lines[4], lines


def check_a_document_question_is_traced_under_one_id():
    reply = json.dumps({"status": "answered", "answer": "Zebra cash.",
                        "evidence_ids": ["a:01"]})
    with retrieval():
        result, lines = logged(called("search_documents"),
                               ("end_turn", [text_block(reply)]))
    assert any(line.startswith("INFO:answer:") for line in lines), lines
    for line in lines:
        assert f"request_id={result['request_id']}" in line, line
        assert "zebra" not in line.lower(), line
    assert "cited=['a:01']" in lines[-1], lines


def check_failures_are_logged_without_text():
    for replies in [[("end_turn", [text_block()])], [429],
                    [("tool_use", [tool_block("zebra_tool")])]]:
        _, lines = logged(*replies)
        assert lines[-1].startswith("WARNING"), lines
        for line in lines:
            assert "zebra" not in line.lower(), line


def check_retrieval_logs_under_the_given_id():
    # An empty query is rejected before the model of the index is used.
    with TestCase().assertLogs(retrieve.logger, "INFO") as logs:
        found = retrieve.get_passages(
            "", SimpleNamespace(model=None),  # type: ignore[arg-type]
            "abc123")
    assert found["request_id"] == "abc123", found
    assert "request_id=abc123 status=invalid_query" in logs.output[0]


CHECKS = [
    check_the_tools_are_strict_and_closed,
    check_an_explicit_id_is_not_changed,
    check_a_position_counts_from_one,
    check_a_position_without_a_month_is_not_looked_up,
    check_a_position_below_one_is_not_looked_up,
    check_lookup_errors_are_passed_on,
    check_tool_calls_are_checked_against_their_definition,
    check_free_text_is_not_logged_as_an_argument,
    check_the_request_has_the_agreed_settings,
    check_a_trip_is_looked_up_and_worded,
    check_a_position_is_told_to_the_model,
    check_a_lookup_error_is_worded_as_an_error,
    check_only_one_tool_is_run,
    check_an_unusable_wording_gives_no_answer,
    check_a_document_question_keeps_its_answer_and_citations,
    check_missing_evidence_is_passed_on,
    check_a_failed_retrieval_is_passed_on,
    check_fixed_replies_do_not_use_model_text,
    check_text_without_a_tool_is_never_shown,
    check_several_tool_calls_run_none,
    check_a_bad_tool_call_is_not_run,
    check_no_tool_runs_after_an_abnormal_stop,
    check_an_empty_question_is_not_sent,
    check_api_errors_are_reported_without_their_text,
    check_a_broken_lookup_is_reported_as_failed,
    check_a_trip_is_traced_under_one_id,
    check_a_document_question_is_traced_under_one_id,
    check_failures_are_logged_without_text,
    check_retrieval_logs_under_the_given_id,
]


def main():
    # Keep the expected warnings off the screen.
    for name in [agent.__name__, answer.__name__, retrieve.__name__]:
        logging.getLogger(name).addHandler(logging.NullHandler())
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
