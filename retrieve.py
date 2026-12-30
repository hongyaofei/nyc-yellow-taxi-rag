"""Find passages of the TLC documents that may answer a question.

The knowledge base is used only if it was built from the current chunk files
with the current model. A query that names a data dictionary field gets that
field, and every query is also compared with every stored vector and, by the
words it shares with them (BM25), with every chunk text. A table that is split
over chunks is returned whole. The passages returned are candidates: a high
rank does not show that a passage answers the question.

get_passages reports problems as a status instead of raising. Each request is
logged with its ID, status and hits, but without the query.

Run embed.py first.
"""

import json
import logging
import math
import re
import sqlite3
import uuid
from collections import Counter
from contextlib import closing
from typing import NamedTuple

import numpy as np
from fastembed import TextEmbedding

import embed

TOP_K = 3
KEYWORD_TOP_K = 2
# The usual BM25 settings: how fast repeats of a word stop counting, and how
# much a long chunk is marked down.
BM25_K1 = 1.5
BM25_B = 0.75

# Field names that are also everyday words. They count only when the query marks
# them as a field: in quotes, or next to "field" or "column".
EVERYDAY_WORDS = {"extra"}

logger = logging.getLogger(__name__)


class RetrievalError(Exception):
    """A failure that has a status of its own."""

    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class Index(NamedTuple):
    """A checked knowledge base, ready to search."""

    model: TextEmbedding
    chunks: list[dict]
    vectors: np.ndarray  # one row for each chunk, in the same order


def check_index(stored, expected, row_count):
    """Stop if the knowledge base does not match the chunks and the model."""
    differences = sorted(key for key in stored.keys() | expected.keys()
                         if stored.get(key) != expected.get(key))
    if str(row_count) != expected["chunk_count"]:
        differences.append(f"number of rows ({row_count})")
    if differences:
        raise RetrievalError(
            "index_mismatch", "the knowledge base does not match the current "
            f"chunks and model: {', '.join(differences)}. Run: python embed.py")


def load_index():
    """Load the model and the knowledge base, after checking that they match."""
    path = embed.DATABASE_PATH
    if not path.is_file():
        raise RetrievalError(
            "index_missing",
            f"no knowledge base at {path}. Run: python embed.py")
    chunks, corpus_sha256 = embed.load_chunks()
    model = embed.load_model()
    expected = embed.index_metadata(model, len(chunks), corpus_sha256)

    # Read-only, so that searching can never change the knowledge base.
    uri = f"{path.as_uri()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        stored = dict(connection.execute("SELECT key, value FROM index_meta"))
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            "SELECT * FROM chunks ORDER BY rowid").fetchall()
    check_index(stored, expected, len(rows))

    items = []
    for row in rows:
        item = {key: row[key] for key in embed.CHUNK_KEYS}
        item["pages"] = json.loads(item["pages"])
        items.append(item)
    vectors = np.stack([np.frombuffer(row["embedding"], embed.VECTOR_FORMAT)
                        for row in rows])
    return Index(model, items, vectors)


def check_query(model, query):
    """Stop if the query is empty or longer than the model reads."""
    if not isinstance(query, str) or not query.strip():
        raise RetrievalError("invalid_query",
                             "the query must be a text that is not empty")
    [count] = embed.count_tokens(model, [query])
    if count > embed.MAX_TOKENS:
        raise RetrievalError(
            "query_too_long",
            f"the query has {count} tokens; the limit is {embed.MAX_TOKENS}")


def similarities(index, query):
    """Return the cosine similarity of the query to every chunk.

    No query prefix is added: compare_prefix.py showed no gain from it.
    """
    check_query(index.model, query)
    [vector] = embed.embed_texts(index.model, [query])
    # All vectors have length 1, so the dot product is the cosine similarity.
    return index.vectors @ vector


def closest(scores, top_k):
    """Return the positions of the top_k highest scores, best first."""
    return [int(position)
            for position in np.argsort(-scores, kind="stable")[:top_k]]


def result_of(index, position, match_type, similarity):
    """Return one result: the chunk and how it was found."""
    return {**index.chunks[position], "match_type": match_type,
            "similarity": None if similarity is None else float(similarity)}


def semantic_search(index, query, top_k=TOP_K):
    """Return the top_k chunks closest in meaning to the query, best first."""
    scores = similarities(index, query)
    return [result_of(index, position, "semantic", scores[position])
            for position in closest(scores, top_k)]


def words_of(text):
    """Return the words of a text in lower case. A field name is one word."""
    return re.findall(r"[a-z0-9_]+", text.lower())


def keyword_scores(texts, query):
    """Return the BM25 score of the query against every text.

    A word counts for more the fewer texts hold it. A text that shares no word
    with the query scores 0.
    """
    counts = [Counter(words_of(text)) for text in texts]
    mean_length = sum(sum(count.values()) for count in counts) / len(counts)
    scores = [0.0] * len(counts)
    for word in set(words_of(query)):
        holders = sum(word in count for count in counts)
        rarity = math.log(1 + (len(counts) - holders + 0.5) / (holders + 0.5))
        for position, count in enumerate(counts):
            length = sum(count.values())
            damping = BM25_K1 * (1 - BM25_B + BM25_B * length / mean_length)
            scores[position] += (rarity * count[word] * (BM25_K1 + 1)
                                 / (count[word] + damping))
    return scores


def keyword_matches(index, query):
    """Return the positions of the best KEYWORD_TOP_K chunks by words."""
    scores = keyword_scores([item["text"] for item in index.chunks], query)
    best = sorted(range(len(scores)), key=lambda position: -scores[position])
    return [position for position in best[:KEYWORD_TOP_K] if scores[position]]


def names_field(query, field_name):
    """Say whether the query names a field as a whole word, ignoring case."""
    name = re.escape(field_name)
    if field_name.lower() in EVERYDAY_WORDS:
        patterns = [rf"""(?<=["'`‘“]){name}(?=["'`’”])""",
                    rf"\b(?:field|column)\s+{name}(?!\w)",
                    rf"(?<!\w){name}\s+(?:field|column)\b"]
    else:
        patterns = [rf"(?<!\w){name}(?!\w)"]
    return any(re.search(pattern, query, re.IGNORECASE)
               for pattern in patterns)


def exact_matches(index, query):
    """Return the positions of the fields that the query names."""
    return [position for position, item in enumerate(index.chunks)
            if item["field_name"] and names_field(query, item["field_name"])]


def group_of(index, position):
    """Return the positions of a chunk's whole table, in page order."""
    group_id = index.chunks[position]["group_id"]
    if group_id is None:
        return [position]
    return sorted((other for other, item in enumerate(index.chunks)
                   if item["group_id"] == group_id),
                  key=lambda other: index.chunks[other]["pages"])


def search(index, query, top_k=TOP_K):
    """Return the candidate passages for a query.

    Named fields come first, then the top_k semantic results that are not among
    them, then the best keyword results that are in neither. The other parts of
    a table are added beside the part that was found, without taking a place.
    similarity is the cosine similarity, also for a keyword result.
    """
    scores = similarities(index, query)
    found = {position: "exact_field"
             for position in exact_matches(index, query)}
    for position in closest(scores, top_k):
        found.setdefault(position, "semantic")
    for position in keyword_matches(index, query):
        found.setdefault(position, "keyword")

    results = {}  # by position, in the order they are returned
    for position in found:
        for member in group_of(index, position):
            if member in found:
                results[member] = result_of(index, member, found[member],
                                            scores[member])
            else:
                results[member] = result_of(index, member, "group_expansion",
                                            None)
    return list(results.values())


def log_request(request_id, status, results, reason):
    """Write one line about a request. The query is left out."""
    if status != "ok":
        logger.warning("request_id=%s status=%s reason=%s", request_id, status,
                       reason)
        return
    hits = [(item["chunk_id"], item["match_type"],
             None if item["similarity"] is None
             else round(item["similarity"], 3)) for item in results]
    logger.info("request_id=%s status=%s hits=%s", request_id, status, hits)


def get_passages(query, index=None, request_id=None):
    """Return the candidate passages for a query, or why there are none.

    The result has request_id, status, message and results. status is "ok",
    "invalid_query", "query_too_long", "index_missing", "index_mismatch" or
    "failed". Pass a loaded index to avoid loading the model for every query,
    and a request_id to log under an ID that the caller already has.
    """
    request_id = request_id or uuid.uuid4().hex[:12]
    status, message, reason, results = "ok", None, None, []
    try:
        if index is None:
            index = load_index()
        results = search(index, query)
    except RetrievalError as error:
        status, message, reason = error.status, str(error), str(error)
    except Exception as error:  # model, database and search errors vary
        status, message = "failed", f"{type(error).__name__}: {error}"
        # The text of an unforeseen error could quote the query, so only its
        # type is logged unless debug logging is on.
        reason = type(error).__name__
        logger.debug("request_id=%s", request_id, exc_info=True)
    log_request(request_id, status, results, reason)
    return {"request_id": request_id, "status": status, "message": message,
            "results": results}
