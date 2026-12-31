"""Tests for embed.py. Run with: python -m tests.test_embedding

Expected page numbers and dates were written by hand from viewing the PDF
pages. The model is downloaded into data/models/ if it is not there yet.
"""

import contextlib
import hashlib
import io
import json
import sqlite3
import tempfile
from pathlib import Path

import numpy as np

import chunk
import clean
import embed
import extract

# Source file, pages, document date and group of a few chunks.
SOURCES = {
    "data_dictionary:fare_amount": (clean.DICTIONARY, [1], "2026-11-05", None),
    "user_guide:05": (clean.USER_GUIDE, [2], "2019-09-23", None),
    "user_guide:table-p4": (clean.USER_GUIDE, [4], "2019-09-23",
                            "user_guide:table-1"),
    "user_guide:table-p5": (clean.USER_GUIDE, [5], "2019-09-23",
                            "user_guide:table-1"),
    "parquet:01": (clean.PARQUET, [1], None, None),
}

CHUNK_COUNT = 38


@contextlib.contextmanager
def replaced(target, name, value):
    """Set an attribute for the length of a block."""
    original = getattr(target, name)
    setattr(target, name, value)
    try:
        yield
    finally:
        setattr(target, name, original)


def run_main():
    """Run embed.main quietly. Return its exit code and error messages."""
    errors = io.StringIO()
    with (contextlib.redirect_stdout(io.StringIO()),
          contextlib.redirect_stderr(errors)):
        status = embed.main()
    return status, errors.getvalue()


def read_database():
    """Return the chunk rows by ID and the index metadata."""
    with contextlib.closing(sqlite3.connect(embed.DATABASE_PATH)) as database:
        database.row_factory = sqlite3.Row
        rows = {row["chunk_id"]: dict(row) for row in database.execute(
            "SELECT * FROM chunks ORDER BY rowid")}
        meta = dict(database.execute("SELECT key, value FROM index_meta"))
    return rows, meta


def vector_of(row):
    return np.frombuffer(row["embedding"], "<f4")


@contextlib.contextmanager
def edited_chunks(edit):
    """Point embed.py at a copy of the chunk files, changed by edit."""
    with tempfile.TemporaryDirectory() as temp:
        for path in chunk.OUTPUT_DIR.iterdir():
            document = json.loads(path.read_text(encoding="utf-8"))
            edit(document)
            Path(temp, path.name).write_text(json.dumps(document),
                                             encoding="utf-8")
        with replaced(chunk, "OUTPUT_DIR", Path(temp)):
            yield


def expect_error(action, message):
    try:
        action()
    except Exception as error:
        assert message in repr(error), repr(error)
        return
    raise AssertionError(f"no error: {message}")


def check_records_match_chunks(model, chunks):
    rows, _ = read_database()
    assert len(chunks) == CHUNK_COUNT, len(chunks)
    names = [row["source_file"] for row in rows.values()]
    assert [names.count(name) for name in extract.SOURCE_FILES] == [22, 13, 3]
    assert list(rows) == [item["chunk_id"] for item in chunks]
    for item in chunks:
        row = rows[item["chunk_id"]]
        stored = {key: row[key] for key in embed.CHUNK_KEYS}
        stored["pages"] = json.loads(stored["pages"])
        assert stored == item, item["chunk_id"]


def check_known_sources(model, chunks):
    rows, _ = read_database()
    for chunk_id, expected in SOURCES.items():
        row = rows[chunk_id]
        found = (row["source_file"], json.loads(row["pages"]),
                 row["document_date"], row["group_id"])
        assert found == expected, (chunk_id, found)
    assert rows["data_dictionary:fare_amount"]["field_name"] == "fare_amount"


def check_token_counts(model, chunks):
    """The model receives every token of every chunk, special ones included.

    The token IDs are taken from the input of the ONNX session while the
    chunks are embedded.
    """
    rows, _ = read_database()
    tokenizer = embed.tokenizer_of(model)
    inner = embed.onnx_model(model)
    session = inner.model
    assert session is not None
    received = []

    class RecordingSession:
        def run(self, output_names, inputs, *args):
            received.extend(inputs["input_ids"].tolist())
            return session.run(output_names, inputs, *args)

        def __getattr__(self, name):
            return getattr(session, name)

    with replaced(inner, "model", RecordingSession()):
        embed.embed_texts(model, [item["text"] for item in chunks])
    assert len(received) == CHUNK_COUNT, len(received)

    ends = [tokenizer.token_to_id("[CLS]"), tokenizer.token_to_id("[SEP]")]
    for item, ids in zip(chunks, received, strict=True):
        count = rows[item["chunk_id"]]["token_count"]
        assert len(ids) == count, item["chunk_id"]
        assert [ids[0], ids[-1]] == ends, item["chunk_id"]
        plain = tokenizer.encode(item["text"], add_special_tokens=False)
        assert ids[1:-1] == plain.ids, item["chunk_id"]


def check_token_limit(model, chunks):
    """A word is one token here, so 510 words fill the 512 tokens."""
    setting = embed.tokenizer_of(model).truncation
    texts = [" ".join(["taxi"] * words) for words in (510, 511, 700)]
    counts = embed.count_tokens(model, texts)
    assert counts == [512, 513, 702], counts
    tokenizer = embed.tokenizer_of(model)
    assert tokenizer.truncation == setting, "setting not restored"
    # Without the check, the model would cut these off without a warning.
    assert len(tokenizer.encode(texts[2]).ids) == 512

    embed.check_lengths([{"chunk_id": "fits"}], counts[:1])
    expect_error(lambda: embed.check_lengths([{"chunk_id": "long"}],
                                             counts[1:2]), "long (513)")


def check_vectors(model, chunks):
    rows, _ = read_database()
    assert all(len(row["embedding"]) == 1536 for row in rows.values())
    vectors = np.stack([vector_of(row) for row in rows.values()])
    assert vectors.shape == (CHUNK_COUNT, 384), vectors.shape
    assert np.isfinite(vectors).all()
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    assert len(np.unique(vectors, axis=0)) == CHUNK_COUNT


def check_vectors_belong_to_their_text(model, chunks):
    rows, _ = read_database()
    for item in chunks:
        [vector] = model.embed([item["text"]])
        difference = np.abs(vector - vector_of(rows[item["chunk_id"]])).max()
        assert difference < 1e-5, (item["chunk_id"], difference)


def check_index_metadata(model, chunks):
    _, meta = read_database()
    digest = hashlib.sha256()
    for name in extract.SOURCE_FILES:
        path = chunk.OUTPUT_DIR / f"{Path(name).stem}.json"
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    assert meta == {
        "model_name": "BAAI/bge-small-en-v1.5",
        "model_revision": "aa8f8b060edb00e03bfdd08813a2949946c8ba55",
        "sha256:model_optimized.onnx":
            embed.MODEL_SHA256["model_optimized.onnx"],
        "sha256:tokenizer.json": embed.MODEL_SHA256["tokenizer.json"],
        "fastembed_version": "0.10.0",
        "dimensions": "384",
        "vector_format": "<f4",
        "normalized": "true",
        "max_tokens": "512",
        "chunk_count": str(CHUNK_COUNT),
        "corpus_sha256": digest.hexdigest(),
    }, meta


def check_rebuild_is_identical(model, chunks):
    before = read_database()
    assert run_main()[0] == 0
    assert read_database() == before, "the two builds differ"


def check_failures_keep_old_database(model, chunks):
    """Fail at each stage of a build over an existing knowledge base."""
    real_rows = embed.chunk_rows
    real_meta = embed.index_metadata
    real_load = embed.load_chunks

    def broken_model():
        """A model that fails after 20 texts."""
        broken = embed.TextEmbedding(embed.MODEL_NAME,
                                     cache_dir=str(embed.MODEL_DIR))
        real_embed = broken.embed
        calls = []

        def fail_later(texts):
            calls.append(texts)
            if len(calls) > 20:
                raise RuntimeError("injected embedding failure")
            return real_embed(texts)

        setattr(broken, "embed", fail_later)
        return broken

    def missing_text(*args):
        """Row 21 has no text, so the insert fails half way."""
        rows = real_rows(*args)
        rows[20] = rows[20][:2] + (None,) + rows[20][3:]
        return rows

    def number_in_meta(*args):
        """A number is read back from a TEXT column as a string."""
        return {**real_meta(*args), "chunk_count": CHUNK_COUNT}

    def over_long_chunk():
        items, digest = real_load()
        items[-1] = {**items[-1], "text": "taxi " * 600}
        return items, digest

    def empty_one(document):
        if document["source_file"] == clean.PARQUET:
            document["chunks"].clear()

    def empty_all(document):
        document["chunks"].clear()

    def wrong_source(document):
        """No chunk names this source file, so the summary cannot be made."""
        if document["source_file"] == clean.PARQUET:
            for item in document["chunks"]:
                item["source_file"] = "other.pdf"

    def failing_replace(source, target):
        raise OSError("injected replace failure")

    cases = [
        (embed, "load_model", broken_model, "injected embedding failure"),
        (embed, "chunk_rows", missing_text, "NOT NULL"),
        (embed, "index_metadata", number_in_meta, "does not read back"),
        (embed, "load_chunks", over_long_chunk, "over 512 tokens"),
        (embed.os, "replace", failing_replace, "injected replace failure"),
    ]
    folder = embed.DATABASE_PATH.parent
    before = embed.DATABASE_PATH.read_bytes()
    files = sorted(folder.iterdir())
    attempts = [(replaced(target, name, value), message)
                for target, name, value, message in cases]
    attempts += [(edited_chunks(empty_one), "no chunks in"),
                 (edited_chunks(empty_all), "no chunks in"),
                 (edited_chunks(wrong_source), "empty")]
    for change, message in attempts:
        with change:
            status, errors = run_main()
        assert status == 1, (message, status)
        assert message in errors and "not updated" in errors, errors
        assert embed.DATABASE_PATH.read_bytes() == before, message
        assert sorted(folder.iterdir()) == files, f"files left: {message}"


def check_hash_is_of_the_content_read(model, chunks):
    """A chunk file rewritten during a build does not change the hash."""
    real_embed = embed.embed_texts
    with edited_chunks(lambda document: None):
        _, expected = embed.load_chunks()
        path = next(chunk.OUTPUT_DIR.iterdir())

        def rewrite_then_embed(model, texts):
            path.write_bytes(path.read_bytes() + b"\n")
            return real_embed(model, texts)

        with replaced(embed, "embed_texts", rewrite_then_embed):
            assert run_main()[0] == 0
        assert embed.load_chunks()[1] != expected, "the file did not change"
    assert read_database()[1]["corpus_sha256"] == expected
    assert run_main()[0] == 0  # back to the database of the real chunks


def check_first_failed_build_leaves_nothing(model, chunks):
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp, "knowledge_base.sqlite")

        def failing_texts(model, texts):
            raise RuntimeError("injected embedding failure")

        with (replaced(embed, "DATABASE_PATH", path),
              replaced(embed, "embed_texts", failing_texts)):
            assert run_main()[0] == 1
        assert list(Path(temp).iterdir()) == []


def check_bad_input_is_rejected(model, chunks):
    wrong = {**embed.MODEL_SHA256, "tokenizer.json": "0" * 64}
    with replaced(embed, "MODEL_SHA256", wrong):
        expect_error(embed.load_model, "tokenizer.json has SHA-256")

    with replaced(chunk, "OUTPUT_DIR", chunk.OUTPUT_DIR / "missing"):
        expect_error(embed.load_chunks, "FileNotFoundError")

    with edited_chunks(lambda document: document["chunks"].append(
            document["chunks"][0])):
        expect_error(embed.load_chunks, "duplicate chunk ID")

    for vector, message in [
            (np.ones(3, np.float32), "unexpected vector"),
            (np.full(384, np.nan, np.float32), "not finite"),
            (np.ones(384, np.float32), "length 1")]:
        fake = type("FakeModel", (), {"embed": lambda self, texts, v=vector:
                                      iter([v])})()
        expect_error(lambda: embed.embed_texts(fake, ["text"]), message)


CHECKS = [check_records_match_chunks, check_known_sources,
          check_token_counts, check_token_limit, check_vectors,
          check_vectors_belong_to_their_text, check_index_metadata,
          check_rebuild_is_identical, check_failures_keep_old_database,
          check_hash_is_of_the_content_read,
          check_first_failed_build_leaves_nothing,
          check_bad_input_is_rejected]


def run_checks():
    """Build a fresh knowledge base, run every check, count the failures."""
    for step in [extract, clean, chunk]:
        with contextlib.redirect_stdout(io.StringIO()):
            assert step.main() == 0, f"{step.__name__} failed"
    status, errors = run_main()
    assert status == 0, errors
    model = embed.load_model()
    chunks, _ = embed.load_chunks()

    failures = 0
    for check in CHECKS:
        try:
            check(model, chunks)
        except Exception as error:
            failures += 1
            print(f"FAIL [{check.__name__}]\n  {error!r}")
    return failures


def main():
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
