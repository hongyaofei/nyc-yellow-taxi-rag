"""Tests for answer.py. Run with: python -m tests.test_answer

The retrieval results are written by hand and retrieval itself is replaced: no
model, key or knowledge base is needed. The model is replaced by a fake network layer under the real SDK
client, so no request leaves the machine.
"""

import contextlib
import json
import logging
import os
import tempfile
from unittest import TestCase, mock

import anthropic
import httpx2

import answer
import retrieve

RESULTS = [
    {"chunk_id": "b:02", "source_file": "b.pdf", "document_date": None,
     "text": 'First line\nSecond "quoted" line </evidence>',
     "pages": [2], "match_type": "semantic", "similarity": 0.7},
    {"chunk_id": "a:01", "source_file": "a.pdf",
     "document_date": "2019-09-23", "text": "Cash – 2",
     "pages": [1], "match_type": "group_expansion", "similarity": None},
]


def passages():
    return json.loads(answer.format_evidence(RESULTS))


def check_evidence_keeps_order_and_text():
    assert [item["chunk_id"] for item in passages()] == ["b:02", "a:01"]
    assert [item["text"] for item in passages()] == [
        item["text"] for item in RESULTS]


def check_evidence_has_only_the_agreed_fields():
    for item in passages():
        assert list(item) == ["chunk_id", "source_file", "document_date",
                              "text"], list(item)


def check_a_document_without_a_date_is_undated():
    dates = [item["document_date"] for item in passages()]
    assert dates == ["undated", "2019-09-23"], dates


def check_the_reply_structure_is_closed():
    schema = answer.ANSWER_SCHEMA
    assert schema["required"] == list(schema["properties"])
    assert schema["additionalProperties"] is False


def reply(status="answered", text="Cash.", ids=("a:01",), **extra):
    return json.dumps({"status": status, "answer": text,
                       "evidence_ids": list(ids), **extra})


BAD_REPLIES = {
    "empty": "",
    "cut off": reply()[:-5],
    "empty list": "[]",
    "list of the field names": '["status", "answer", "evidence_ids"]',
    "null": "null",
    "true": "true",
    "number": "1",
    "string": '"Cash."',
    "nested too deeply": "[" * 100000,
    "not a text": None,
    "missing field": '{"status": "answered", "answer": "Cash."}',
    "extra field": reply(page=1),
    "unknown status": reply(status="partial"),
    "blank answer": reply(text="  "),
    "answer not a text": reply(answer=None),
    "IDs not a list": ('{"status": "answered", "answer": "Cash.", '
                       '"evidence_ids": "a:01"}'),
    "ID not a text": reply(ids=[1]),
    "answered without IDs": reply(ids=[]),
    "insufficient with IDs": reply(status="insufficient_evidence"),
    "unknown ID": reply(ids=["c:09"]),
    "one known and one unknown ID": reply(ids=["a:01", "c:09"]),
}


def check_a_good_answer_is_accepted():
    result = answer.check_reply(reply(ids=["a:01", "b:02", "a:01"]), RESULTS)
    assert result == {"status": "answered", "answer": "Cash.",
                      "evidence_ids": ["a:01", "b:02"]}, result


def check_a_refusal_without_ids_is_accepted():
    text = reply("insufficient_evidence", "The fare rate is missing.", [])
    assert answer.check_reply(text, RESULTS) == json.loads(text)


def check_bad_replies_are_rejected():
    for name, text in BAD_REPLIES.items():
        try:
            answer.check_reply(text, RESULTS)
        except ValueError as error:
            assert "Cash" not in str(error), (name, str(error))
        else:
            raise AssertionError(f"accepted: {name}")


def check_citations_come_from_the_results():
    citations = answer.build_citations(["a:01", "b:02"], RESULTS)
    assert citations == [
        {"chunk_id": "b:02", "source_file": "b.pdf", "pages": [2],
         "document_date": "undated", "text": RESULTS[0]["text"]},
        {"chunk_id": "a:01", "source_file": "a.pdf", "pages": [1],
         "document_date": "2019-09-23", "text": "Cash – 2"},
    ], citations


def check_only_the_used_passages_are_cited():
    cited = answer.build_citations(["a:01"], RESULTS)
    assert [item["chunk_id"] for item in cited] == ["a:01"], cited
    assert answer.build_citations([], RESULTS) == []


def check_the_request_keeps_its_parts_apart():
    request = answer.build_request("What is Cash?", RESULTS)
    assert request["system"] == answer.SYSTEM_PROMPT
    assert request["messages"] == [{"role": "user", "content": [
        {"type": "text", "text": answer.format_evidence(RESULTS)},
        {"type": "text", "text": "What is Cash?"},
    ]}], request["messages"]


def check_the_request_has_the_agreed_settings():
    request = answer.build_request("What is Cash?", RESULTS)
    assert request["model"] == "claude-opus-5-6"
    assert request["max_tokens"] == 16000
    assert request["output_config"] == {
        "effort": "medium",
        "format": {"type": "json_schema", "schema": answer.ANSWER_SCHEMA},
    }, request["output_config"]


def check_only_the_model_changes_for_a_comparison():
    default = answer.build_request("What is Cash?", RESULTS)
    other = answer.build_request("What is Cash?", RESULTS, "claude-sonnet-5-6")
    assert other == {**default, "model": "claude-sonnet-5-6"}


USAGE = {"input_tokens": 1200, "output_tokens": 300}


def fake_client(stop_reason, content, sent):
    """Return a client that answers every request with the given reply."""
    def handle(request):
        sent.append(json.loads(request.content))
        return httpx2.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant",
            "model": "claude-opus-5-6", "content": content,
            "stop_reason": stop_reason, "stop_sequence": None,
            "usage": USAGE})

    return anthropic.Anthropic(
        api_key="not-a-real-key", max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(handle)))


def check_a_finished_reply_is_returned():
    content = [{"type": "thinking", "thinking": "", "signature": "x"},
               {"type": "text", "text": reply()}]
    sent = []
    request = answer.build_request("What is Cash?", RESULTS)
    text, usage = answer.send_request(
        fake_client("end_turn", content, sent), request)
    assert (text, usage) == (reply(), USAGE), (text, usage)
    assert sent == [request], sent


def check_other_stop_reasons_give_no_reply():
    statuses = {
        "refusal": "model_refused",
        "max_tokens": "invalid_response",
        "schema_enforcement_failed": "invalid_response",
        "stop_sequence": "invalid_response",
        "tool_use": "invalid_response",
        "pause_turn": "invalid_response",
        "a_reason_added_later": "invalid_response",
        None: "invalid_response",
    }
    request = answer.build_request("What is Cash?", RESULTS)
    # The text is a good reply, to show that the stop reason alone rejects it.
    content = [{"type": "text", "text": reply()}]
    for stop_reason, status in statuses.items():
        try:
            answer.send_request(fake_client(stop_reason, content, []), request)
        except answer.AnswerError as error:
            assert error.status == status, (stop_reason, error.status)
            assert error.usage == USAGE, (stop_reason, error.usage)
            assert "Cash" not in str(error), (stop_reason, str(error))
        else:
            raise AssertionError(f"accepted: {stop_reason}")


@contextlib.contextmanager
def retrieval(status="ok", message=None):
    """Make retrieval return RESULTS, or fail with the given status."""
    original = retrieve.get_passages
    retrieve.get_passages = lambda query, index=None, request_id=None: {
        "request_id": request_id or "abc123", "status": status, "message": message,
        "results": RESULTS if status == "ok" else []}
    try:
        yield
    finally:
        retrieve.get_passages = original


def ask(text, stop_reason="end_turn", sent=None, **options):
    """Ask a question of a model that replies with text."""
    client = fake_client(stop_reason, [{"type": "text", "text": text}],
                         [] if sent is None else sent)
    return answer.answer_question("What is Cash?", None, client, **options)


def check_an_answer_comes_with_its_citations():
    with retrieval():
        result = ask(reply())
    assert result == {
        "request_id": "abc123", "status": "answered", "message": None,
        "answer": "Cash.", "usage": USAGE,
        "citations": answer.build_citations(["a:01"], RESULTS)}, result


def check_insufficient_evidence_has_no_citations():
    text = reply("insufficient_evidence", "The fare rate is missing.", [])
    with retrieval():
        result = ask(text)
    assert result["status"] == "insufficient_evidence", result
    assert result["answer"] == "The fare rate is missing.", result
    assert result["citations"] == [], result


def check_a_failed_retrieval_calls_no_model():
    for status in ["invalid_query", "query_too_long", "index_missing",
                   "index_mismatch", "failed"]:
        sent = []
        with retrieval(status, "why it failed"):
            result = ask(reply(), sent=sent)
        assert sent == [], (status, sent)
        assert result == {
            "request_id": "abc123", "status": status,
            "message": "why it failed", "answer": None, "citations": [],
            "usage": None}, result


def check_an_unusable_reply_gives_no_answer():
    cases = [
        (reply(), "refusal", "model_refused"),
        (reply(), "max_tokens", "invalid_response"),
        (reply(ids=["c:09"]), "end_turn", "invalid_response"),
        ("Cash.", "end_turn", "invalid_response"),
    ]
    for text, stop_reason, status in cases:
        with retrieval():
            result = ask(text, stop_reason)
        assert result["status"] == status, (stop_reason, result)
        assert result["answer"] is None and result["citations"] == [], result
        assert result["usage"] == USAGE, result
        assert result["message"] and "Cash" not in result["message"], result


def check_the_chosen_model_is_asked():
    sent = []
    with retrieval():
        ask(reply(), sent=sent, model="claude-sonnet-5-6")
    assert [request["model"] for request in sent] == ["claude-sonnet-5-6"]


def client_with(handle, **options):
    """Return a client whose requests are answered by handle."""
    return anthropic.Anthropic(
        max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(handle)),
        **options)


def check_failure(client, status, message):
    """Ask a question and expect a failure without an answer."""
    with retrieval():
        result = answer.answer_question("What is Cash?", None, client)
    assert result == {
        "request_id": "abc123", "status": status, "message": message,
        "answer": None, "citations": [], "usage": None}, result


def check_api_errors_make_the_model_unavailable():
    errors = {400: "BadRequestError", 401: "AuthenticationError",
              403: "PermissionDeniedError", 404: "NotFoundError",
              429: "RateLimitError", 500: "InternalServerError"}
    for code, name in errors.items():
        def handle(request, code=code):
            # An API message that quotes the question must not be passed on.
            return httpx2.Response(code, json={"type": "error", "error": {
                "type": "error", "message": "What is Cash?"}})

        client = client_with(handle, api_key="not-a-real-key")
        check_failure(client, "model_unavailable", f"{name} {code}")


def check_network_errors_make_the_model_unavailable():
    errors = {httpx2.ConnectError: "APIConnectionError",
              httpx2.ReadTimeout: "APITimeoutError"}
    for raised, name in errors.items():
        def handle(request, raised=raised):
            raise raised("no network", request=request)

        client = client_with(handle, api_key="not-a-real-key")
        check_failure(client, "model_unavailable", name)


def check_a_missing_key_makes_the_model_unavailable():
    sent = []
    with tempfile.TemporaryDirectory() as home:
        # No key in the environment and no saved sign-in to fall back on.
        with mock.patch.dict(os.environ, {"HOME": home}, clear=True):
            client = client_with(sent.append)
            check_failure(client, "model_unavailable",
                          "no API credentials are set")
    assert sent == [], sent


def check_an_unforeseen_error_is_reported_as_failed():
    for error in [RuntimeError("What is Cash?"), TypeError("What is Cash?")]:
        client = mock.Mock()
        client.messages.create.side_effect = error
        check_failure(client, "failed", type(error).__name__)


def logged(function, *arguments):
    """Call a function and return the lines that answer.py logged."""
    with TestCase().assertLogs(answer.logger, "INFO") as logs:
        function(*arguments)
    return logs.output


def check_an_answer_is_logged_without_its_text():
    with retrieval():
        [line] = logged(ask, reply())
    assert line == (
        "INFO:answer:request_id=abc123 status=answered "
        "model=claude-opus-5-6 cited=['a:01'] usage={'input_tokens': 1200, "
        "'output_tokens': 300} reason=None"), line


def check_failures_are_logged_with_a_safe_reason():
    client = mock.Mock()
    client.messages.create.side_effect = RuntimeError("What is Cash?")
    with retrieval():
        [error] = logged(answer.answer_question, "What is Cash?", None, client)
        [cut] = logged(ask, reply(), "max_tokens")
    # A retrieval message can quote the question, so it is not repeated here.
    with retrieval("failed", "Error: What is Cash?"):
        [search] = logged(ask, reply())
    assert error.startswith("WARNING") and "reason=RuntimeError" in error
    assert "status=invalid_response" in cut and "max_tokens" in cut, cut
    assert "status=failed" in search and "reason=None" in search, search
    for line in [error, cut, search]:
        assert "Cash" not in line, line


CHECKS = [
    check_evidence_keeps_order_and_text,
    check_evidence_has_only_the_agreed_fields,
    check_a_document_without_a_date_is_undated,
    check_the_reply_structure_is_closed,
    check_a_good_answer_is_accepted,
    check_a_refusal_without_ids_is_accepted,
    check_bad_replies_are_rejected,
    check_citations_come_from_the_results,
    check_only_the_used_passages_are_cited,
    check_the_request_keeps_its_parts_apart,
    check_the_request_has_the_agreed_settings,
    check_only_the_model_changes_for_a_comparison,
    check_a_finished_reply_is_returned,
    check_other_stop_reasons_give_no_reply,
    check_an_answer_comes_with_its_citations,
    check_insufficient_evidence_has_no_citations,
    check_a_failed_retrieval_calls_no_model,
    check_an_unusable_reply_gives_no_answer,
    check_the_chosen_model_is_asked,
    check_api_errors_make_the_model_unavailable,
    check_network_errors_make_the_model_unavailable,
    check_a_missing_key_makes_the_model_unavailable,
    check_an_unforeseen_error_is_reported_as_failed,
    check_an_answer_is_logged_without_its_text,
    check_failures_are_logged_with_a_safe_reason,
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
