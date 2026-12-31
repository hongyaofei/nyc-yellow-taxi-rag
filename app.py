"""A local web page for asking the agent one question at a time.

Run it with "streamlit run app.py", with ANTHROPIC_API_KEY in the environment.
Each question costs money. The page shows the answer of agent.ask with the
passages it cites or the trip record behind it, and a fixed message for a
failure. The reason of a failure is only in the log of the terminal.

Questions run one at a time on a single thread that all browser tabs share:
embed.count_tokens changes the setting of the shared tokenizer while it runs,
so two questions must not be in the retrieval code at once.
"""

import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import anthropic
import streamlit as st

import agent
import retrieve

logger = logging.getLogger("app")

OWN_LOGGERS = ["agent", "answer", "retrieve", "app"]
# Their debug logs hold the question, and ANTHROPIC_LOG switches them on.
SDK_LOGGERS = ["anthropic", "httpx2", "httpcore2"]

NOT_READY = ("Document search is not ready. Rebuild the knowledge base as "
             "described in the README.")
# Failed statuses with a message of their own. Any other one gets FAILED.
FAILURES = {
    "model_unavailable": "The model service is not available. Check the API "
                         "key and the network, then try again.",
    "model_refused": "The model declined to answer this question.",
    "index_missing": NOT_READY,
    "index_mismatch": NOT_READY,
}
FAILED = "The request could not be completed."
# Statuses whose answer tells the user what to ask instead.
NOTICES = ["missing_trip_reference", "multiple_requests", "out_of_scope",
           "trip_error"]


def configure_logging():
    """Send the log of this project to the terminal, without the SDK's."""
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    for name in OWN_LOGGERS:
        logging.getLogger(name).setLevel(logging.INFO)
    for name in SDK_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


class Backend:
    """The agent with its index and client, used by one thread only."""

    def __init__(self):
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.index = None
        self.client = None

    def submit(self, question):
        """Queue a question and return the future of its result."""
        return self.worker.submit(self.answer, question)

    def answer(self, question):
        """Answer a question. Runs on the worker thread."""
        if self.index is None:
            try:
                self.index = retrieve.load_index()
            except Exception as error:  # the model, the files or the database
                # Trips still work, and ask reports this for a document
                # question. The message can hold a local path.
                logger.warning("step=load_index error=%s",
                               getattr(error, "status", type(error).__name__))
        if self.client is None:
            self.client = anthropic.Anthropic()
        return agent.ask(question, self.client, self.index)


@st.cache_resource(show_spinner=False)
def get_backend():
    """Return the one backend of the server."""
    return Backend()


def session():
    """Return what this browser tab keeps between runs of the script.

    job is the future of the last question, or None; empty says that Ask was
    pressed without a question.
    """
    if "session" not in st.session_state:
        st.session_state.session = SimpleNamespace(job=None, empty=False)
    return st.session_state.session


def submit():
    """Take the question in the box, unless one is still being answered.

    Runs when Ask is pressed. A second press can arrive before the page has
    disabled the button, and must not send the question again.
    """
    current = session()
    if current.job is not None and not current.job.done():
        return
    question = st.session_state.question
    current.empty = not question.strip()
    if current.empty:
        current.job = None
        return
    backend = get_backend()
    # Streamlit can stop this function at any use of st, to handle the next
    # press. None may come between queueing the question and keeping its job,
    # so the job is kept on a plain object and not in st.session_state.
    current.job = backend.submit(question)


def escape(text):
    """Keep a pair of dollar signs from being shown as a formula."""
    return re.sub(r"(?<!\\)\$", r"\\$", text)


def show_citations(citations):
    st.subheader("Source passages")
    for item in citations:
        pages = ", ".join(str(page) for page in item["pages"])
        word = "page" if len(item["pages"]) == 1 else "pages"
        date = item["document_date"]
        dated = date if date == "undated" else f"dated {date}"
        with st.expander(f"{item['source_file']} · {word} {pages} · {dated}"):
            # As it is in the knowledge base, not read as Markdown.
            st.code(item["text"], language=None, wrap_lines=True)


def show(result):
    """Show the result of agent.ask. Its message is never shown."""
    status, answer = result["status"], result["answer"]
    if status == "answered":
        st.markdown(escape(answer))
        if result["citations"]:
            show_citations(result["citations"])
        elif result["trip"] is not None:
            with st.expander("Trip record (raw data)"):
                st.json(result["trip"])
    elif status == "insufficient_evidence":
        st.info("**Not enough evidence in the documents**\n\n"
                + escape(answer))
        st.caption('"Passages" are the document excerpts retrieved for this '
                   "question.")
    elif status in NOTICES:
        st.info(escape(answer))
    elif status == "routing_failed":
        st.warning(escape(answer))
    elif status == "query_too_long":
        st.warning("Your question is too long. Please shorten it.")
    else:
        st.error(FAILURES.get(status, FAILED))
    st.caption(f"Request ID: {result['request_id']}")


def wait_for(job):
    """Show a spinner until the job is done, then draw the page again."""
    # Takes the place of the last result, so that it is not left on screen.
    tick = st.empty()
    with st.spinner("Working on it..."):
        while not job.done():
            time.sleep(0.2)
            tick.empty()  # lets Streamlit start a rerun that was asked for
    st.rerun()


def main():
    configure_logging()
    st.set_page_config(page_title="NYC Yellow Taxi Q&A")
    st.title("NYC Yellow Taxi Q&A")
    st.write("Look up one yellow taxi trip record from January 2024, or ask "
             "about the TLC documents. Each question stands on its own.")

    current = session()
    job = current.job
    busy = job is not None and not job.done()
    with st.form("ask"):
        st.text_input("Question", key="question", disabled=busy)
        st.form_submit_button("Ask", on_click=submit, disabled=busy)

    if current.empty:
        st.warning("Please type a question.")
    elif job is not None and busy:
        wait_for(job)
    elif job is not None:
        with st.container():
            try:
                result = job.result()
            except Exception as error:  # ask does not raise; setting up can
                logger.warning("step=page error=%s", type(error).__name__)
                st.error(FAILED)
            else:
                show(result)


if __name__ == "__main__":
    main()
