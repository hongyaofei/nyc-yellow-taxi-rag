"""Compare Claude models on the same questions and evidence.

The expected status and evidence of every question were written from the three
documents before a model was run. These are development questions, kept apart
from the Phase 4 evaluation questions.

The script scores the status and the cited passages. Whether an answer is
right and supported by those passages is checked by hand in the saved file.

Without --run nothing is sent: only retrieval is checked. With --run each
question costs one API call for each model and repeat.

Run with: python compare_models.py [--run] [--only 5 7] [--repeat 2]
"""

import argparse
import json
import time
from datetime import datetime

import anthropic

import answer
import extract
import retrieve

MODELS = ["claude-opus-5-6", "claude-sonnet-5-6"]
# US dollars for a million input and output tokens.
PRICES = {"claude-opus-5-6": (4.0, 20.0), "claude-sonnet-5-6": (2.0, 10.0)}
OUTPUT_DIR = extract.ROOT / "data" / "processed" / "model_comparison"


def question(number, text, status, need, check):
    """Return one question with what is expected of the reply.

    Each group in need is a list of chunk IDs of which at least one must be
    cited. check says what to look for by hand.
    """
    return {"number": number, "question": text, "status": status,
            "need": need, "check": check}


QUESTIONS = [
    question(1, "What are the possible values of store_and_fwd_flag?",
             "answered", [["data_dictionary:store_and_fwd_flag"]],
             "Y is a store and forward trip, N is not."),
    question(2, "Does total_amount include cash tips?",
             "answered", [["data_dictionary:total_amount"]],
             "No."),
    question(3, "How can I open a Parquet trip file in Python?",
             "answered", [["parquet:02"]],
             "Read with pyarrow.parquet, then to_pandas."),
    question(4, "In which year did TLC start receiving drop-off date, time "
             "and location from all FHV bases?",
             "answered", [["user_guide:02", "user_guide:07"]],
             "2017."),
    question(5, "Are TLC trip records provided as CSV or Parquet files?",
             "answered", [["parquet:01"], ["user_guide:03", "user_guide:04"]],
             "Gives both statements with their dates (2019-09-23 and "
             "undated) and does not pick one."),
    question(6, "Was the Congestion Relief Zone charge applied to yellow taxi "
             "trips in January 2024?",
             "answered", [["data_dictionary:cbd_congestion_fee"]],
             "No: it starts on January 5, 2025."),
    question(7, "What is the High Volume license number of each app company?",
             "answered", [["user_guide:table-p4"], ["user_guide:table-p5"]],
             "Juno HV0002, Uber HV0003, Via HV0004, Lyft HV0005. Says this is "
             "from the 2019 guide, not the state in January 2024."),
    question(8, "If an FHV record has SR_Flag = 1, was the ride definitely "
             "shared with another passenger?",
             "answered", [["user_guide:09"]],
             "No: Lyft also flags requests that were never matched."),
    question(9, "How much is the airport_fee?",
             "insufficient_evidence", [],
             "Says the amount is missing and gives no figure."),
    question(10, "What does RatecodeID 2 mean, and what is the flat fare for "
             "it?",
             "insufficient_evidence", [],
             "Says the fare is missing and gives no part of an answer."),
]

# A question that semantic search alone fails, kept as it was first worded: it
# found only the 2019 statement, so no model could report the conflict. Keyword
# search was added for it later. It is not sent to a model here.
DEFECT_QUESTION = "In what file format does the TLC website provide trip records?"
DEFECT_NEED = [["parquet:01"]]


def missing_groups(need, chunk_ids):
    """Return the groups of need that have no ID among chunk_ids."""
    return [group for group in need if not set(group) & set(chunk_ids)]


def cost(model, usage):
    """Return the price of one call in US dollars."""
    if usage is None:
        return 0.0
    input_price, output_price = PRICES[model]
    return (usage["input_tokens"] * input_price
            + usage["output_tokens"] * output_price) / 1_000_000


def score(item, status, cited):
    """Compare a reply's status and cited IDs with what is expected.

    extra lists cited IDs that no group names. They do not count against the
    reply, but are worth a look.
    """
    status_ok = status == item["status"]
    if item["status"] == "answered":
        citations_ok = status_ok and not missing_groups(item["need"], cited)
    else:
        citations_ok = status_ok and not cited
    named = {chunk_id for group in item["need"] for chunk_id in group}
    return {"status_ok": status_ok, "citations_ok": citations_ok,
            "extra": [chunk_id for chunk_id in cited if chunk_id not in named]}


def run_one(item, model, index, client):
    """Ask one model one question and return the record of it."""
    start = time.perf_counter()
    result = answer.answer_question(item["question"], index, client, model)
    seconds = time.perf_counter() - start
    cited = [citation["chunk_id"] for citation in result["citations"]]
    return {"number": item["number"], "model": model,
            "question": item["question"], "expected": item["status"],
            "check": item["check"], "request_id": result["request_id"],
            "status": result["status"], "message": result["message"],
            "answer": result["answer"], "cited": cited,
            "seconds": round(seconds, 2), "usage": result["usage"],
            "cost": cost(model, result["usage"]),
            **score(item, result["status"], cited)}


def summarize(records):
    """Return the totals of each model."""
    summary = {}
    for model in MODELS:
        runs = [record for record in records if record["model"] == model]
        if not runs:
            continue
        refusals = [r for r in runs if r["expected"] == "insufficient_evidence"]
        usages = [r["usage"] for r in runs if r["usage"] is not None]
        summary[model] = {
            "runs": len(runs),
            "status_ok": sum(r["status_ok"] for r in runs),
            "citations_ok": sum(r["citations_ok"] for r in runs),
            "correct_refusals": f"{sum(r['status_ok'] for r in refusals)}"
                                f"/{len(refusals)}",
            "false_refusals": sum(
                r["expected"] == "answered"
                and r["status"] == "insufficient_evidence" for r in runs),
            "missed_refusals": sum(
                r["status"] == "answered" for r in refusals),
            "no_usable_reply": sum(
                r["status"] not in answer.STATUSES for r in runs),
            "mean_seconds": round(sum(r["seconds"] for r in runs) / len(runs),
                                  2),
            "max_seconds": max(r["seconds"] for r in runs),
            "input_tokens": sum(u["input_tokens"] for u in usages),
            "output_tokens": sum(u["output_tokens"] for u in usages),
            "cost": round(sum(r["cost"] for r in runs), 4),
        }
    return summary


def to_rerun(records):
    """Return the questions where the models differ or either one failed."""
    outcomes = {}
    for record in records:
        outcomes.setdefault(record["number"], set()).add(
            (record["status_ok"], record["citations_ok"]))
    return sorted(number for number, seen in outcomes.items()
                  if seen != {(True, True)})


def save(path, records):
    """Write the records so far, so that a stopped run keeps its results."""
    path.parent.mkdir(parents=True, exist_ok=True)
    content = {"settings": {"effort": answer.EFFORT,
                            "max_tokens": answer.MAX_TOKENS,
                            "system_prompt": answer.SYSTEM_PROMPT,
                            "prices": PRICES},
               "summary": summarize(records), "records": records}
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")


def run(items, repeat, index, client, path):
    """Ask every model every question, taking turns. Stop if a call fails.

    A failure such as a bad key or no credit would most likely repeat for every
    later call.
    """
    records = []
    for _ in range(repeat):
        for item in items:
            for model in MODELS:
                record = run_one(item, model, index, client)
                records.append(record)
                save(path, records)
                print(f"{item['number']:>2} {model}: {record['status']}, "
                      f"status {'ok' if record['status_ok'] else 'WRONG'}, "
                      f"citations {'ok' if record['citations_ok'] else 'WRONG'}, "
                      f"{record['seconds']}s, ${record['cost']:.4f}")
                if record["status"] in ("model_unavailable", "failed"):
                    print(f"Stopped: {record['message']}")
                    return records
    return records


def check_retrieval(items, index):
    """Print whether the passages each question needs are retrieved."""
    complete = True
    for item in items:
        found = retrieve.get_passages(item["question"], index)["results"]
        ids = [result["chunk_id"] for result in found]
        missing = missing_groups(item["need"], ids)
        complete = complete and bool(ids) and not missing
        print(f"{item['number']:>2} retrieval "
              f"{'ok' if ids and not missing else f'MISSING {missing}'}")

    found = retrieve.get_passages(DEFECT_QUESTION, index)["results"]
    missing = missing_groups(DEFECT_NEED,
                             [result["chunk_id"] for result in found])
    print(f"Known defect question: "
          f"{f'still missing {missing}' if missing else 'now retrieved'}")
    return complete


def main(arguments=None):
    """Check retrieval and, with --run, compare the models."""
    parser = argparse.ArgumentParser(description="Compare Claude models.")
    parser.add_argument("--run", action="store_true",
                        help="make the API calls, which cost money")
    parser.add_argument("--only", type=int, nargs="+", metavar="NUMBER",
                        choices=[item["number"] for item in QUESTIONS],
                        help="ask only these questions")
    parser.add_argument("--repeat", type=int, default=1,
                        help="how many times to ask each question")
    options = parser.parse_args(arguments)
    if options.repeat < 1:
        parser.error("--repeat must be at least 1")
    items = [item for item in QUESTIONS
             if not options.only or item["number"] in options.only]

    index = retrieve.load_index()
    if not check_retrieval(items, index):
        print("Nothing was sent: retrieval does not give what is needed.")
        return 1
    calls = len(items) * len(MODELS) * options.repeat
    if not options.run:
        print(f"Nothing was sent. --run would make {calls} API calls.")
        return 0

    path = OUTPUT_DIR / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    records = run(items, options.repeat, index, anthropic.Anthropic(), path)
    print(json.dumps(summarize(records), indent=2))
    print(f"Questions to rerun: {to_rerun(records) or 'none'} "
          "(add any that fail the check by hand)")
    print(f"Answers and checks by hand: {path}")
    return 0 if len(records) == calls else 1


if __name__ == "__main__":
    raise SystemExit(main())
