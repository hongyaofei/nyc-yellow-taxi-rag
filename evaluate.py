"""Run the ten evaluation questions and keep the raw results.

The questions and expected results are described in docs/evaluation.md. This
script fills in only what code can check: whether the needed passages are
retrieved, the status, and whether the needed passages are cited. Accuracy and
support are judged by hand against the PDFs.

Without --run nothing is sent: only retrieval is checked. With --run each
question costs one API call. Every run writes a new file.

Run with: python evaluate.py [--run] [--only 6 9]
"""

import argparse
import hashlib
import json
import subprocess
from datetime import datetime

import anthropic

import answer
import extract
import retrieve

OUTPUT_DIR = extract.ROOT / "data" / "processed" / "evaluation"
REFUSED = "insufficient_evidence"
# Statuses that say nothing about the pipeline's answer. The run stops on them.
NOT_SCORED = ("model_unavailable", "failed")


def question(number, text, status, need):
    """Return one question with what is expected of it.

    Each group in need is a list of chunk IDs of which at least one must be
    retrieved, and also cited when an answer is expected.
    """
    return {"number": number, "question": text, "status": status, "need": need}


QUESTIONS = [
    question(1, "What do VendorID codes 6 and 7 stand for?",
             "answered", [["data_dictionary:VendorID"]]),
    question(2, "At what point in a trip is the improvement_surcharge "
             "assessed, and in what year did it begin being levied?",
             "answered", [["data_dictionary:improvement_surcharge"]]),
    question(3, "What unit is the length of a ride recorded in, and which "
             "device supplies that figure?",
             "answered", [["data_dictionary:trip_distance"]]),
    question(4, "Can I fully trust that the records of New York's yellow cabs "
             "are accurate?",
             "answered", [["user_guide:06"]]),
    question(5, "To find out which base sent out a for-hire ride, what do I "
             "match the base number in the trip record against?",
             "answered", [["user_guide:08"]]),
    question(6, "In what file format does the TLC website provide trip "
             "records?",
             "answered",
             [["parquet:01"], ["user_guide:03", "user_guide:04"]]),
    question(7, "According to the TLC User Guide, about how many TLC datasets "
             "were available on the NYC Open Data portal?",
             "answered", [["user_guide:05"]]),
    question(8, "What is the current exchange rate between the US dollar and "
             "the euro?",
             REFUSED, []),
    question(9, "At what rate is the MTA tax charged on a yellow taxi trip?",
             REFUSED, [["data_dictionary:mta_tax"]]),
    question(10, "What does congestion_surcharge collect, and in what year did "
             "it start being charged?",
             REFUSED, [["data_dictionary:congestion_surcharge"]]),
]


def missing_groups(need, chunk_ids):
    """Return the groups of need that have no ID among chunk_ids."""
    return [group for group in need if not set(group) & set(chunk_ids)]


def retrieval_verdict(need, chunk_ids):
    """Return "Pass", "Fail" or "N/A" for the passages retrieved."""
    if not need:
        return "N/A"
    return "Fail" if missing_groups(need, chunk_ids) else "Pass"


def retrieve_for(item, index):
    """Retrieve for one question and return what was found.

    Retrieval of the same question on the same knowledge base gives the same
    passages, so these are the ones answer_question sends.
    """
    found = retrieve.get_passages(item["question"], index)
    ids = [result["chunk_id"] for result in found["results"]]
    return {"retrieval_status": found["status"], "retrieved": found["results"],
            "retrieval": retrieval_verdict(item["need"], ids)}


def run_one(item, index, client):
    """Ask one question and return the record of it."""
    found = retrieve_for(item, index)
    result = answer.answer_question(item["question"], index, client)
    cited = [citation["chunk_id"] for citation in result["citations"]]
    needed_cited = None
    if item["status"] == "answered" and result["status"] == "answered":
        needed_cited = not missing_groups(item["need"], cited)
    return {**item, **found, "request_id": result["request_id"],
            "status": result["status"], "message": result["message"],
            "answer": result["answer"], "citations": result["citations"],
            "usage": result["usage"],
            "status_as_expected": result["status"] == item["status"],
            "needed_cited": needed_cited}


def git(*arguments):
    """Return the output of a git command run on this project."""
    return subprocess.run(["git", *arguments], cwd=extract.ROOT, check=True,
                          capture_output=True, text=True).stdout.strip()


def run_settings():
    """Return what a run depends on, to be saved with its results."""
    return {"model": answer.MODEL, "effort": answer.EFFORT,
            "max_tokens": answer.MAX_TOKENS,
            "system_prompt": answer.SYSTEM_PROMPT,
            "commit": git("rev-parse", "HEAD"),
            # Tells apart runs of code that was not committed.
            "pipeline_sha256": {
                name: hashlib.sha256(
                    (extract.ROOT / name).read_bytes()).hexdigest()
                for name in ["retrieve.py", "answer.py"]},
            "uncommitted": git("status", "--porcelain").splitlines()}


def save(path, settings, records):
    """Write the records so far, so that a stopped run keeps its results."""
    path.parent.mkdir(parents=True, exist_ok=True)
    content = {"settings": settings, "records": records}
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")


def run(items, index, client, path):
    """Ask every question once. Stop if a call fails."""
    settings, records = run_settings(), []
    for item in items:
        record = run_one(item, index, client)
        records.append(record)
        save(path, settings, records)
        print(f"{item['number']:>2} {record['status']}, "
              f"retrieval {record['retrieval']}, "
              f"cited {[c['chunk_id'] for c in record['citations']]}")
        if record["status"] in NOT_SCORED:
            print(f"Stopped: {record['message']}")
            break
    return records


def check_retrieval(items, index):
    """Print the passages retrieved for each question."""
    for item in items:
        found = retrieve_for(item, index)
        print(f"{item['number']:>2} {found['retrieval_status']}, "
              f"retrieval {found['retrieval']}")
        for result in found["retrieved"]:
            score = result["similarity"]
            print(f"     {result['chunk_id']} {result['match_type']}"
                  f"{'' if score is None else f' {score:.3f}'}")


def main(arguments=None):
    """Check retrieval or, with --run, ask the questions."""
    parser = argparse.ArgumentParser(description="Evaluate the RAG pipeline.")
    parser.add_argument("--run", action="store_true",
                        help="make the API calls, which cost money")
    parser.add_argument("--only", type=int, nargs="+", metavar="NUMBER",
                        choices=[item["number"] for item in QUESTIONS],
                        help="ask only these questions")
    options = parser.parse_args(arguments)
    items = [item for item in QUESTIONS
             if not options.only or item["number"] in options.only]

    index = retrieve.load_index()
    if not options.run:
        check_retrieval(items, index)
        print(f"Nothing was sent. --run would make {len(items)} API calls.")
        return 0

    path = OUTPUT_DIR / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    records = run(items, index, anthropic.Anthropic(), path)
    print(f"Raw results: {path}")
    complete = (len(records) == len(items)
                and records[-1]["status"] not in NOT_SCORED)
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
