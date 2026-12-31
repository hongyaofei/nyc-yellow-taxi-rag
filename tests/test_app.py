"""Tests for app.py. Run with: python -m tests.test_app

The page runs in Streamlit's AppTest, without a browser. No request leaves the
machine and no key is needed. Most checks replace agent.ask, the index and the
client. The last two run the real agent with a fake network layer, and need the
knowledge base and the January 2024 files. How the page looks in a browser is
not tested.
"""

import contextlib
import json
import logging
import threading
import time
import tomllib
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, mock

import anthropic
import streamlit as st
from streamlit.testing.v1 import AppTest

import agent
import answer
import app
import retrieve
from tests.test_agent import called, fake_client, text_block
from trip_lookup import get_trip

FOLDER = Path(__file__).parent.parent
SECRET = "sk-ant-zebra-secret"
INDEX, CLIENT = object(), object()
CITATION = {"chunk_id": "a:01", "source_file": "a_b.pdf", "pages": [1],
            "document_date": "2019-09-23", "text": "Cash  $2\n2 = *Cash*"}
TRIP = {"trip_id": "2024-01:0", "total_amount": 22.7, "notes": []}

case = TestCase()


def result(status="answered", **fields):
    """A result of agent.ask."""
    return {"request_id": "abc123def456", "status": status, "message": None,
            "route": None, "answer": None, "citations": [], "trip": None,
            "usage": None, **fields}


class Records(logging.Handler):
    """Collect what the app logs."""

    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, record):
        self.lines.append(self.format(record))


@contextlib.contextmanager
def page(*replies, load_index=None):
    """Yield a page on a fake agent, and the calls made to it.

    Each reply is the result of one question, or an exception to raise.
    """
    queue, calls = list(replies), []

    def ask(question, client, index=None):
        calls.append((question, client, index))
        reply = queue.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    st.cache_resource.clear()
    with mock.patch.object(agent, "ask", ask), \
            mock.patch.object(retrieve, "load_index",
                              load_index or (lambda: INDEX)), \
            mock.patch.object(anthropic, "Anthropic", lambda: CLIENT):
        at = AppTest.from_file(str(FOLDER / "app.py"), default_timeout=30)
        yield at.run(), calls


def ask(at, question):
    at.text_input[0].input(question)
    at.button[0].click()
    return at.run()


def shown(at):
    """All text of the results on the page."""
    texts = [item.value for kind in [at.markdown, at.info, at.warning,
                                     at.error, at.caption, at.code, at.json,
                                     at.subheader] for item in kind]
    texts += [item.label for item in at.expander]
    texts += [item.message for item in at.exception]
    return "\n".join(texts)


def values(elements):
    return [element.value for element in elements]


def check_empty_question():
    with page() as (at, calls):
        for question in ["", "   "]:
            ask(at, question)
            case.assertEqual(values(at.warning), ["Please type a question."])
        case.assertEqual(calls, [])


def check_question_reaches_agent():
    question = "  Is the fee $1.75 for trip 2024-01:0?  "
    with page(result("out_of_scope", answer="No.")) as (at, calls):
        ask(at, question)
        case.assertEqual(calls, [(question, CLIENT, INDEX)])


def check_trip_answer():
    reply = result(answer="Total $22.70, tip $0.", trip=TRIP,
                   route="get_trip_by_id")
    with page(reply) as (at, calls):
        ask(at, "Trip?")
        case.assertIn("Total \\$22.70, tip \\$0.", values(at.markdown))
        case.assertEqual([item.label for item in at.expander],
                         ["Trip record (raw data)"])
        case.assertIn('"total_amount": 22.7', at.json[0].value)
        case.assertEqual(values(at.subheader), [])
        case.assertIn("Request ID: abc123def456", values(at.caption))
        # The same page again, without a new question: no second call.
        at.run()
        case.assertIn("Total \\$22.70, tip \\$0.", values(at.markdown))
        case.assertEqual(len(calls), 1)


def check_document_answer():
    other = {**CITATION, "chunk_id": "c:02", "source_file": "c.pdf",
             "pages": [4, 5], "document_date": "undated", "text": "Second"}
    reply = result(answer="Cash is 2.", citations=[CITATION, other])
    with page(reply) as (at, _):
        ask(at, "Cash?")
        case.assertIn("Cash is 2.", values(at.markdown))
        case.assertEqual(values(at.subheader), ["Source passages"])
        case.assertEqual([item.label for item in at.expander],
                         ["a_b.pdf · page 1 · dated 2019-09-23",
                          "c.pdf · pages 4, 5 · undated"])
        # The passage is shown as it is, not escaped or read as Markdown.
        case.assertEqual(values(at.code), [CITATION["text"], "Second"])
        case.assertEqual(len(at.json), 0)


def check_insufficient_evidence():
    reply = result("insufficient_evidence", answer="The rate is missing.")
    with page(reply) as (at, _):
        ask(at, "Rate?")
        case.assertEqual(
            values(at.info),
            ["**Not enough evidence in the documents**\n\n"
             "The rate is missing."])
        case.assertIn('"Passages"', values(at.caption)[0])
        case.assertEqual(len(at.expander), 0)


def check_fixed_replies():
    for status in app.NOTICES:
        with page(result(status, answer=f"Reply for {status}.",
                         trip={"error": "x"})) as (at, _):
            ask(at, "Q?")
            case.assertEqual(values(at.info), [f"Reply for {status}."])
            case.assertEqual(len(at.expander), 0)
    with page(result("routing_failed", answer="Could not.")) as (at, _):
        ask(at, "Q?")
        case.assertEqual(values(at.warning), ["Could not."])


def check_failures_hide_their_reason():
    expected = {**app.FAILURES, "invalid_response": app.FAILED,
                "failed": app.FAILED, "invalid_query": app.FAILED,
                "a_status_of_the_future": app.FAILED}
    for status, text in expected.items():
        with page(result(status, message=f"reason {SECRET}")) as (at, _):
            ask(at, "Q?")
            case.assertEqual(values(at.error), [text], status)
            case.assertNotIn(SECRET, shown(at))
            case.assertIn("Request ID: abc123def456", values(at.caption))
    with page(result("query_too_long", message=SECRET)) as (at, _):
        ask(at, "Q?")
        case.assertEqual(values(at.warning),
                         ["Your question is too long. Please shorten it."])
        case.assertNotIn(SECRET, shown(at))


def check_unexpected_exception():
    records = Records()
    app.logger.addHandler(records)
    try:
        with page(RuntimeError(f"bad key {SECRET}"),
                  result("out_of_scope", answer="Next.")) as (at, _):
            ask(at, "Q?")
            case.assertEqual(values(at.error), [app.FAILED])
            case.assertNotIn(SECRET, shown(at))
            # The page still takes the next question.
            ask(at, "Again?")
            case.assertEqual(values(at.info), ["Next."])
    finally:
        app.logger.removeHandler(records)
    case.assertEqual(records.lines, ["step=page error=RuntimeError"])


def check_index_failure():
    def load_index():
        raise retrieve.RetrievalError("index_missing", f"no file at {SECRET}")

    records = Records()
    app.logger.addHandler(records)
    try:
        with page(result(answer="Trip.", trip=TRIP),
                  load_index=load_index) as (at, calls):
            ask(at, "Trip?")
            case.assertIn("Trip.", values(at.markdown))
            case.assertIsNone(calls[0][2])
    finally:
        app.logger.removeHandler(records)
    case.assertEqual(records.lines, ["step=load_index error=index_missing"])


def check_index_loaded_once():
    loads = []

    def load_index():
        loads.append(1)
        return INDEX

    reply = result("out_of_scope", answer="No.")
    with page(reply, reply, load_index=load_index) as (at, calls):
        ask(at, "One?")
        ask(at, "Two?")
        case.assertEqual((len(calls), len(loads)), (2, 1))


def check_second_press_is_ignored():
    """A press that arrives while a question is running sends nothing."""
    with page() as (at, calls):
        running = Future()
        at.session_state["session"] = SimpleNamespace(job=running, empty=False)
        finish = threading.Timer(
            1.0, running.set_result,
            [result("out_of_scope", answer="The first one.")])
        finish.start()
        ask(at, "Pressed again?")
        finish.join()
        case.assertEqual(calls, [])
        case.assertEqual(values(at.info), ["The first one."])
        case.assertFalse(at.button[0].disabled)
        case.assertFalse(at.text_input[0].disabled)


class Interrupted(BaseException):
    """What Streamlit raises to stop a run for the next press."""


class SessionState:
    """A session state that stops a run at every use once that run has queued a
    question, as Streamlit does when the next press is waiting.
    """

    def __init__(self, queued, **items):
        self.__dict__.update(queued=queued, before=0, items=items)

    def start_run(self):
        self.__dict__["before"] = len(self.queued)

    def interrupt(self):
        if len(self.queued) > self.before:
            raise Interrupted

    def __contains__(self, key):
        self.interrupt()
        return key in self.items

    def __getattr__(self, key):
        self.interrupt()
        return self.items[key]

    def __setattr__(self, key, value):
        self.interrupt()
        self.items[key] = value


def check_interrupted_press_queues_once():
    """Two presses, the first one stopped as soon as Streamlit can stop it."""
    queued = []

    def submit(question):
        queued.append(question)
        return Future()  # still running

    kept = SimpleNamespace(job=None, empty=False)
    state = SessionState(queued, question="Twice?", session=kept)
    with mock.patch.object(app.st, "session_state", state), \
            mock.patch.object(app, "get_backend",
                              lambda: SimpleNamespace(submit=submit)):
        for _ in range(2):
            state.start_run()
            with contextlib.suppress(Interrupted):
                app.submit()
    case.assertEqual(queued, ["Twice?"])
    case.assertIsNotNone(kept.job)


def check_one_question_at_a_time():
    """Questions of different browser tabs never run at the same time."""
    running, most = [], []

    def slow(question, client, index=None):
        running.append(question)
        most.append(len(running))
        time.sleep(0.05)
        running.remove(question)
        return question

    with mock.patch.object(agent, "ask", slow), \
            mock.patch.object(retrieve, "load_index", lambda: INDEX), \
            mock.patch.object(anthropic, "Anthropic", lambda: CLIENT):
        backend = app.Backend()
        jobs = [backend.submit(str(number)) for number in range(4)]
        case.assertEqual([job.result() for job in jobs], ["0", "1", "2", "3"])
        backend.worker.shutdown()
    case.assertEqual(max(most), 1)


@contextlib.contextmanager
def real_agent_page(*replies):
    """Yield a page on the real agent and index, with a fake model.

    Also yield the requests that would have been sent.
    """
    sent = []
    client = fake_client(replies, sent)
    st.cache_resource.clear()
    with mock.patch.object(anthropic, "Anthropic", lambda: client):
        at = AppTest.from_file(str(FOLDER / "app.py"), default_timeout=120)
        yield at.run(), sent


def check_real_document_flow():
    chunk_id = "data_dictionary:payment_type"
    reply = json.dumps({"status": "answered", "answer": "It means Dispute.",
                        "evidence_ids": [chunk_id]})
    question = "What does payment_type 4 mean?"
    with real_agent_page(called("search_documents"),
                         ("end_turn", [text_block(reply)])) as (at, sent):
        ask(at, question)
        case.assertEqual(sent[0]["messages"][0]["content"], question)
        case.assertIn("It means Dispute.", values(at.markdown))
        index = retrieve.load_index()
        [chunk] = [item for item in index.chunks
                   if item["chunk_id"] == chunk_id]
        case.assertEqual(values(at.code), [chunk["text"]])
        case.assertEqual(
            [item.label for item in at.expander],
            [f"{chunk['source_file']} · page 1 · dated "
             f"{chunk['document_date']}"])
        # The passage shown is the one the model was given.
        evidence = json.loads(sent[1]["messages"][0]["content"][0]["text"])
        case.assertIn(chunk["text"], [item["text"] for item in evidence])
        case.assertEqual(sent[1]["system"], answer.SYSTEM_PROMPT)


def check_real_trip_flow():
    replies = [called("get_trip_by_id", trip_id="2024-01:0"),
               ("end_turn", [text_block("It took 0h 19m 48s.")])]
    with real_agent_page(*replies) as (at, sent):
        ask(at, "How long was trip 2024-01:0?")
        case.assertEqual(len(sent), 2)
        case.assertIn("It took 0h 19m 48s.", values(at.markdown))
        case.assertEqual(json.loads(at.json[0].value), get_trip("2024-01:0"))


def check_sdk_logs_stay_off():
    for name in app.SDK_LOGGERS:
        logging.getLogger(name).setLevel(logging.DEBUG)  # as ANTHROPIC_LOG
    app.configure_logging()
    for name in app.SDK_LOGGERS:
        case.assertFalse(logging.getLogger(name).isEnabledFor(logging.INFO))
    for name in app.OWN_LOGGERS:
        case.assertTrue(logging.getLogger(name).isEnabledFor(logging.INFO))


def check_server_settings():
    with open(FOLDER / ".streamlit" / "config.toml", "rb") as file:
        config = tomllib.load(file)
    case.assertEqual(config["server"]["address"], "localhost")
    case.assertEqual(config["client"]["showErrorDetails"], "none")
    case.assertFalse(config["browser"]["gatherUsageStats"])


CHECKS = [
    check_empty_question, check_question_reaches_agent, check_trip_answer,
    check_document_answer, check_insufficient_evidence, check_fixed_replies,
    check_failures_hide_their_reason, check_unexpected_exception,
    check_index_failure, check_index_loaded_once,
    check_second_press_is_ignored, check_interrupted_press_queues_once,
    check_one_question_at_a_time,
    check_sdk_logs_stay_off, check_server_settings,
    check_real_document_flow, check_real_trip_flow,
]


def main():
    # Keep the expected warnings off the screen. Streamlit's are about running
    # without a server.
    for name in [app.__name__, agent.__name__, answer.__name__,
                 retrieve.__name__]:
        logging.getLogger(name).addHandler(logging.NullHandler())
        logging.getLogger(name).propagate = False
    logging.getLogger(
        "streamlit.runtime.scriptrunner_utils.script_run_context").disabled = True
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
