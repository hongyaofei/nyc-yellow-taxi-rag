"""Tests for retrieve.py. Run with: python -m tests.test_retrieval

The expected chunk of each question was written before the search was run. The
model is downloaded into data/models/ if it is not there yet.
"""

import contextlib
import io
import logging
import shutil
import sqlite3
import tempfile
from pathlib import Path
from unittest import TestCase

import numpy as np

import chunk
import clean
import embed
import extract
import retrieve
from tests.test_embedding import edited_chunks, expect_error, replaced, run_main

QUESTIONS = {
    "How did the passenger pay for the trip?": "data_dictionary:payment_type",
    "How can I read a Parquet file in R?": "parquet:03",
}


def check_index_holds_every_chunk(index):
    chunks, _ = embed.load_chunks()
    assert index.chunks == chunks
    assert index.vectors.shape == (38, 384), index.vectors.shape


def check_results_are_the_closest_vectors(index):
    """Compare with a cosine similarity worked out one chunk at a time."""
    query = "What is charged for tolls?"
    [vector] = index.model.embed([query])
    scores = {}
    for item, stored in zip(index.chunks, index.vectors, strict=True):
        lengths = np.linalg.norm(vector) * np.linalg.norm(stored)
        scores[item["chunk_id"]] = float(np.dot(vector, stored) / lengths)
    expected = sorted(scores, key=lambda name: -scores[name])[:3]

    results = retrieve.semantic_search(index, query)
    assert [result["chunk_id"] for result in results] == expected, results
    for result in results:
        assert abs(result["similarity"] - scores[result["chunk_id"]]) < 1e-5
        assert result["match_type"] == "semantic"


def check_results_carry_their_source(index):
    by_id = {item["chunk_id"]: item for item in index.chunks}
    for result in retrieve.semantic_search(index, "Where can I get the data?"):
        kept = {key: result[key] for key in embed.CHUNK_KEYS}
        assert kept == by_id[result["chunk_id"]], result["chunk_id"]


def check_a_chunk_finds_itself(index):
    for item in index.chunks:
        [result] = retrieve.semantic_search(index, item["text"], top_k=1)
        assert result["chunk_id"] == item["chunk_id"], item["chunk_id"]
        assert result["similarity"] > 0.9999, result["similarity"]


def check_known_questions(index):
    for question, expected in QUESTIONS.items():
        found = [result["chunk_id"]
                 for result in retrieve.semantic_search(index, question)]
        assert expected in found, (question, found)


def named_fields(index, query):
    return [index.chunks[position]["field_name"]
            for position in retrieve.exact_matches(index, query)]


def check_every_field_name_is_matched(index):
    names = [item["field_name"] for item in index.chunks if item["field_name"]]
    assert len(names) == 21, len(names)
    for name in names:
        query = f"What does the {name} column mean?"
        assert named_fields(index, query) == [name], (name, query)


def check_field_name_matching_rules(index):
    cases = {
        "Is Airport_fee charged twice?": ["airport_fee"],
        "What is PULocationid?": ["PULocationID"],
        "(fare_amount)": ["fare_amount"],
        "Add tip_amount's value to total_amount.": ["tip_amount",
                                                    "total_amount"],
        "What are fare_amounts and base_fare_amount?": [],
        "What is the fare amount?": [],
        "Are there any extra charges?": [],
        "Are there extra columns in 2025?": [],
        "What is in the extra field?": ["extra"],
        "Describe the column EXTRA": ["extra"],
        "What does 'extra' hold?": ["extra"],
        'What does "extra" hold?': ["extra"],
        "What does `extra` hold?": ["extra"],
        "What does \u201cextra\u201d hold?": ["extra"],
    }
    for query, expected in cases.items():
        assert named_fields(index, query) == expected, query


def check_keyword_scores(index):
    texts = ["cash tip", "cash cash fare", "tolls", "cash"]
    scores = retrieve.keyword_scores(texts, "Tolls, cash?")
    # The rare word outweighs the common one, and a repeat adds to the score.
    assert scores[2] > scores[1] > 0 and scores[2] > scores[3] > 0, scores
    assert retrieve.keyword_scores(texts, "zebra") == [0.0] * 4
    assert retrieve.keyword_scores(texts, "TOLLS tolls") == (
        retrieve.keyword_scores(texts, "tolls"))
    assert retrieve.words_of("The mta_tax, in 2019!") == [
        "the", "mta_tax", "in", "2019"]


def check_keyword_matches_are_limited(index):
    assert retrieve.keyword_matches(index, "zebra ???") == []
    found = retrieve.keyword_matches(index, "What is charged for tolls?")
    assert len(found) == retrieve.KEYWORD_TOP_K == 2, found


def check_keyword_search_finds_the_missed_side(index):
    """Semantic search alone misses the Parquet note for this wording.

    The wording is the one that showed the defect, so this guards the fix and
    says nothing about other wordings.
    """
    query = "In what file format does the TLC website provide trip records?"
    semantic = [item["chunk_id"]
                for item in retrieve.semantic_search(index, query)]
    assert "parquet:01" not in semantic, semantic
    by_id = {item["chunk_id"]: item for item in retrieve.search(index, query)}
    assert by_id["parquet:01"]["match_type"] == "keyword", by_id
    assert isinstance(by_id["parquet:01"]["similarity"], float)
    assert set(semantic) <= set(by_id), by_id


def check_no_passage_is_returned_twice(index):
    for item in index.chunks:
        for query in [item["text"], f"{item['field_name']} cash trip"]:
            ids = [result["chunk_id"]
                   for result in retrieve.search(index, query)]
            assert len(ids) == len(set(ids)), (query, ids)


def check_exact_and_semantic_results_are_merged(index):
    query = "How do tip_amount and extra column relate to cash?"
    semantic = retrieve.semantic_search(index, query)
    results = retrieve.search(index, query)
    ids = [result["chunk_id"] for result in results]
    named = ["data_dictionary:extra", "data_dictionary:tip_amount"]
    added = [item["chunk_id"] for item in semantic
             if item["chunk_id"] not in named]
    worded = [index.chunks[position]["chunk_id"]
              for position in retrieve.keyword_matches(index, query)]
    worded = [name for name in worded if name not in named + added]
    assert ids == named + added + worded, ids
    assert [result["match_type"] for result in results] == (
        ["exact_field"] * 2 + ["semantic"] * len(added)
        + ["keyword"] * len(worded)), results
    assert all(isinstance(result["similarity"], float) for result in results)


def check_named_field_is_returned_beyond_the_top(index):
    """A field that semantic search ranks low is still returned."""
    query = ("How do I open a Parquet file with the arrow library in R or with "
             "pyarrow in Python? Also mta_tax.")
    semantic = [item["chunk_id"]
                for item in retrieve.semantic_search(index, query)]
    assert "data_dictionary:mta_tax" not in semantic, semantic
    first = retrieve.search(index, query)[0]
    assert first["chunk_id"] == "data_dictionary:mta_tax", first
    assert first["match_type"] == "exact_field", first


def check_table_is_returned_whole(index):
    """Without keyword results, so that only the group adds the other part."""
    by_id = {item["chunk_id"]: item for item in index.chunks}
    parts = ["user_guide:table-p4", "user_guide:table-p5"]
    with replaced(retrieve, "KEYWORD_TOP_K", 0):
        for hit in parts:
            results = retrieve.search(index, by_id[hit]["text"], top_k=1)
            assert [r["chunk_id"] for r in results] == parts, results
            for result in results:
                if result["chunk_id"] == hit:
                    assert result["match_type"] == "semantic", result
                    assert result["similarity"] > 0.9999, result
                else:
                    assert result["match_type"] == "group_expansion", result
                    assert result["similarity"] is None, result


def check_a_keyword_hit_brings_the_whole_table(index):
    with replaced(retrieve, "keyword_matches", lambda index, query: [
            position for position, item in enumerate(index.chunks)
            if item["chunk_id"] == "user_guide:table-p5"]):
        results = retrieve.search(index, "How do I open a Parquet file?",
                                  top_k=1)
    tables = {result["chunk_id"]: result["match_type"] for result in results
              if result["group_id"]}
    assert tables == {"user_guide:table-p4": "group_expansion",
                      "user_guide:table-p5": "keyword"}, results


def check_table_parts_both_found_are_not_repeated(index):
    results = retrieve.search(index, "Which base license numbers belong to "
                                     "each app company?", top_k=len(
                                         index.chunks))
    ids = [result["chunk_id"] for result in results]
    assert sorted(ids) == sorted(item["chunk_id"] for item in index.chunks)
    start = ids.index("user_guide:table-p4")
    assert ids[start + 1] == "user_guide:table-p5", ids
    assert all(result["match_type"] == "semantic" for result in results)


def check_missing_database_is_not_created(index):
    path = embed.DATABASE_PATH.with_name("missing.sqlite")
    with replaced(embed, "DATABASE_PATH", path):
        expect_error(retrieve.load_index, "no knowledge base")
    assert not path.exists()


def check_changed_chunks_are_rejected(index):
    def change_a_text(document):
        if document["source_file"] == clean.PARQUET:
            document["chunks"][0]["text"] += " changed"

    with edited_chunks(change_a_text):
        expect_error(retrieve.load_index, "model: corpus_sha256. Run")


def check_changed_database_is_rejected(index):
    cases = [
        ("UPDATE index_meta SET value = '0' WHERE key = 'fastembed_version'",
         "model: fastembed_version. Run"),
        ("DELETE FROM index_meta WHERE key = 'model_revision'",
         "model: model_revision. Run"),
        ("INSERT INTO index_meta VALUES ('unknown', '1')",
         "model: unknown. Run"),
        ("DELETE FROM chunks WHERE chunk_id = 'parquet:01'",
         "number of rows (37)"),
        ("DELETE FROM chunks", "number of rows (0)"),
    ]
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp, "knowledge_base.sqlite")
        for statement, message in cases:
            shutil.copyfile(embed.DATABASE_PATH, path)
            with contextlib.closing(sqlite3.connect(path)) as database:
                with database:
                    database.execute(statement)
            with replaced(embed, "DATABASE_PATH", path):
                expect_error(retrieve.load_index, message)


def check_search_leaves_database_unchanged(index):
    before = embed.DATABASE_PATH.read_bytes()
    retrieve.semantic_search(retrieve.load_index(), "airport fee")
    assert embed.DATABASE_PATH.read_bytes() == before


def check_ok_result(index):
    query = "What is charged for tolls?"
    first = retrieve.get_passages(query, index)
    second = retrieve.get_passages(query, index)
    assert list(first) == ["request_id", "status", "message", "results"]
    assert (first["status"], first["message"]) == ("ok", None), first
    assert first["results"] == retrieve.search(index, query)
    assert first["request_id"] != second["request_id"]


def expect_status(response, status, message):
    assert response["status"] == status, response
    assert message in response["message"], response
    assert response["results"] == [], response


def check_invalid_queries(index):
    for query in [None, 123, b"tip", "", " ", " \n\t "]:
        expect_status(retrieve.get_passages(query, index), "invalid_query",
                      "not empty")
        expect_error(lambda: retrieve.semantic_search(index, query),
                     "not empty")


def check_query_length_limit(index):
    """A word is one token here, so 510 words fill the 512 tokens."""
    tokenizer = embed.tokenizer_of(index.model)
    setting = tokenizer.truncation
    assert retrieve.get_passages("taxi " * 510, index)["status"] == "ok"
    for words, tokens in [(511, 513), (5000, 5002)]:
        query = "taxi " * words
        expect_status(retrieve.get_passages(query, index), "query_too_long",
                      f"has {tokens} tokens")
        expect_error(lambda: retrieve.search(index, query), "limit is 512")
    assert tokenizer.truncation == setting, "setting not restored"


def check_load_problems_have_a_status(index):
    """Without an index, get_passages loads it and reports what stops it."""
    query = "What is charged for tolls?"
    assert retrieve.get_passages(query)["status"] == "ok"
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp, "knowledge_base.sqlite")
        with replaced(embed, "DATABASE_PATH", path):
            expect_status(retrieve.get_passages(query), "index_missing",
                          "Run: python embed.py")

            path.write_bytes(b"not a database")
            expect_status(retrieve.get_passages(query), "failed",
                          "DatabaseError")

            path.write_bytes(b"")
            expect_status(retrieve.get_passages(query), "failed",
                          "no such table")
            assert path.read_bytes() == b""

    with edited_chunks(lambda document: document["chunks"][0].update(
            text="changed")):
        expect_status(retrieve.get_passages(query), "index_mismatch",
                      "corpus_sha256")
    with replaced(chunk, "OUTPUT_DIR", chunk.OUTPUT_DIR / "missing"):
        expect_status(retrieve.get_passages(query), "failed",
                      "FileNotFoundError")


def check_search_failure_has_a_status(index):
    """The log does not repeat an error text that quotes the query."""
    query = "zebra crossing fee"

    def failing(model, texts):
        raise RuntimeError(f"injected failure on {texts}")

    with (replaced(embed, "embed_texts", failing),
          TestCase().assertLogs(retrieve.logger, "INFO") as log):
        response = retrieve.get_passages(query, index)
    expect_status(response, "failed", "RuntimeError: injected failure")
    assert log.output == [
        f"WARNING:retrieve:request_id={response['request_id']} status=failed "
        "reason=RuntimeError"], log.output


def check_each_request_is_logged_without_the_query(index):
    query = "Which zebra bases are in the High Volume License table?"
    with TestCase().assertLogs(retrieve.logger, "INFO") as log:
        response = retrieve.get_passages(query, index)
        rejected = retrieve.get_passages("zebra " * 600, index)
    assert len(log.output) == 2, log.output
    assert not any("zebra" in line for line in log.output), log.output

    found, refused = log.output
    assert found.startswith(f"INFO:retrieve:request_id="
                            f"{response['request_id']} status=ok "), found
    for result in response["results"]:
        score = result["similarity"]
        entry = (result["chunk_id"], result["match_type"],
                 None if score is None else round(score, 3))
        assert repr(entry) in found, (entry, found)
    assert refused.startswith(f"WARNING:retrieve:request_id="
                              f"{rejected['request_id']} "
                              "status=query_too_long "), refused


CHECKS = [check_index_holds_every_chunk, check_results_are_the_closest_vectors,
          check_results_carry_their_source, check_a_chunk_finds_itself,
          check_known_questions, check_every_field_name_is_matched,
          check_field_name_matching_rules,
          check_keyword_scores,
          check_keyword_matches_are_limited,
          check_keyword_search_finds_the_missed_side,
          check_no_passage_is_returned_twice,
          check_exact_and_semantic_results_are_merged,
          check_named_field_is_returned_beyond_the_top,
          check_table_is_returned_whole,
          check_a_keyword_hit_brings_the_whole_table,
          check_table_parts_both_found_are_not_repeated,
          check_missing_database_is_not_created,
          check_changed_chunks_are_rejected,
          check_changed_database_is_rejected,
          check_search_leaves_database_unchanged, check_ok_result,
          check_invalid_queries, check_query_length_limit,
          check_load_problems_have_a_status, check_search_failure_has_a_status,
          check_each_request_is_logged_without_the_query]


def run_checks():
    """Build a fresh knowledge base, run every check, count the failures."""
    for step in [extract, clean, chunk]:
        with contextlib.redirect_stdout(io.StringIO()):
            assert step.main() == 0, f"{step.__name__} failed"
    status, errors = run_main()
    assert status == 0, errors
    index = retrieve.load_index()

    failures = 0
    for check in CHECKS:
        try:
            check(index)
        except Exception as error:
            failures += 1
            print(f"FAIL [{check.__name__}]\n  {error!r}")
    return failures


def main():
    # Keep the expected warnings off the screen.
    retrieve.logger.addHandler(logging.NullHandler())
    # Work in a temporary folder, so the tests neither read nor change the
    # output of earlier runs.
    modules = [extract, clean, chunk]
    originals = [module.OUTPUT_DIR for module in modules]
    database_path = embed.DATABASE_PATH
    with tempfile.TemporaryDirectory() as temp:
        for module in modules:
            setattr(module, "OUTPUT_DIR", Path(temp, module.__name__))
        embed.DATABASE_PATH = Path(temp, "knowledge_base.sqlite")
        try:
            failures = run_checks()
        finally:
            for module, original in zip(modules, originals):
                setattr(module, "OUTPUT_DIR", original)
            embed.DATABASE_PATH = database_path

    print(f"{len(CHECKS) - failures} of {len(CHECKS)} checks passed.")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
