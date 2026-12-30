"""Embed the chunks and store them in a SQLite knowledge base.

FastEmbed cuts off input beyond the model's limit without any warning, so the
token count of every chunk is checked first. Every build starts from nothing in
a temporary file, which replaces the knowledge base only after it has been read
back and checked. A failed build leaves the earlier one as it was.

The model is downloaded into data/models/ on the first run.

Run with: python embed.py (after python chunk.py)
"""

import hashlib
import json
import os
import sqlite3
import sys
import tempfile
from contextlib import closing
from importlib import metadata
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding
from fastembed.text.onnx_embedding import OnnxTextEmbedding

import chunk
import extract

MODEL_NAME = "BAAI/bge-small-en-v1.5"
MODEL_DIR = extract.ROOT / "data" / "models"
DATABASE_PATH = extract.ROOT / "data" / "processed" / "knowledge_base.sqlite"

# The files that decide the vectors and the token counts. A download that
# differs from these is not used.
MODEL_SHA256 = {
    "model_optimized.onnx":
        "51f1bd0addd6e859e42c2c8021a5e5461385bb676a649f4b269aa445449f2431",
    "tokenizer.json":
        "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
}

# The most tokens the model reads, special tokens included.
MAX_TOKENS = 512

DIMENSIONS = 384
# Vectors are stored as the raw bytes of little-endian 32-bit floats.
VECTOR_FORMAT = "<f4"

# The keys of a chunk, in the order of their columns.
CHUNK_KEYS = ["chunk_id", "chunk_type", "text", "pages", "section",
              "field_name", "group_id", "source_file", "document_date"]

SCHEMA = f"""
CREATE TABLE chunks (
    chunk_id TEXT NOT NULL PRIMARY KEY,
    chunk_type TEXT NOT NULL,
    text TEXT NOT NULL,
    pages TEXT NOT NULL,
    section TEXT NOT NULL,
    field_name TEXT,
    group_id TEXT,
    source_file TEXT NOT NULL,
    document_date TEXT,
    token_count INTEGER NOT NULL,
    embedding BLOB NOT NULL
        CHECK (length(embedding) = {DIMENSIONS * 4})
);
CREATE TABLE index_meta (
    key TEXT NOT NULL PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def file_sha256(path):
    """Return the SHA-256 of a file as hex."""
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def onnx_model(model):
    """Return the FastEmbed object that holds the model files and tokenizer.

    FastEmbed has no public way to reach them. The version is pinned in
    requirements.txt.
    """
    inner = model.model
    if not isinstance(inner, OnnxTextEmbedding):
        raise TypeError(f"unexpected model class: {type(inner).__name__}")
    return inner


def tokenizer_of(model):
    """Return the tokenizer that the model embeds with."""
    tokenizer = onnx_model(model).tokenizer
    if tokenizer is None:
        raise ValueError("the model has no tokenizer")
    return tokenizer


def load_model():
    """Load the model and stop if its files are not the expected ones."""
    model = TextEmbedding(MODEL_NAME, cache_dir=str(MODEL_DIR))
    model_dir = Path(onnx_model(model)._model_dir)
    for name, expected in MODEL_SHA256.items():
        actual = file_sha256(model_dir / name)
        if actual != expected:
            raise ValueError(f"{name} has SHA-256 {actual}, not {expected}")

    truncation = tokenizer_of(model).truncation
    if truncation is None or truncation["max_length"] != MAX_TOKENS:
        raise ValueError(f"the model does not cut off at {MAX_TOKENS} tokens: "
                         f"{truncation}")
    return model


def load_chunks():
    """Read the chunks of every source file, in order.

    Also return one SHA-256 for the content of all chunk files. Each file is
    read once, so the hash is of exactly the content that was parsed.
    """
    chunks = []
    digest = hashlib.sha256()
    for name in extract.SOURCE_FILES:
        path = chunk.OUTPUT_DIR / f"{Path(name).stem}.json"
        content = path.read_bytes()
        digest.update(hashlib.sha256(content).digest())
        document = json.loads(content.decode("utf-8"))
        if not document["chunks"]:
            raise ValueError(f"no chunks in {path.name}")
        chunks.extend(document["chunks"])
    chunk.check_chunks(chunks)
    return chunks, digest.hexdigest()


def count_tokens(model, texts):
    """Return the full token count of each text, special tokens included.

    This uses the model's own tokenizer with truncation switched off, and
    restores the setting afterwards.
    """
    tokenizer = tokenizer_of(model)
    truncation = tokenizer.truncation
    tokenizer.no_truncation()
    try:
        # One text at a time, so that no padding is added.
        return [len(tokenizer.encode(text).ids) for text in texts]
    finally:
        if truncation is not None:
            tokenizer.enable_truncation(**truncation)


def check_lengths(chunks, counts):
    """Stop if any chunk is longer than the model reads."""
    too_long = [f"{item['chunk_id']} ({count})"
                for item, count in zip(chunks, counts, strict=True)
                if count > MAX_TOKENS]
    if too_long:
        raise ValueError(f"over {MAX_TOKENS} tokens: {', '.join(too_long)}")


def embed_texts(model, texts):
    """Return one checked vector for each text.

    Texts are embedded one at a time: in a batch, the vector of a text depends
    slightly on the texts beside it.
    """
    vectors = []
    for text in texts:
        [vector] = model.embed([text])
        if vector.shape != (DIMENSIONS,) or vector.dtype != np.float32:
            raise ValueError(f"unexpected vector: {vector.shape} "
                             f"{vector.dtype}")
        if not np.isfinite(vector).all():
            raise ValueError("a vector has a value that is not finite")
        if abs(np.linalg.norm(vector) - 1) > 1e-5:
            raise ValueError("a vector does not have length 1")
        vectors.append(vector)
    return vectors


def index_metadata(model, chunk_count, corpus_sha256):
    """Return what identifies the model, the settings and the chunks."""
    return {
        "model_name": MODEL_NAME,
        # The download directory is named after the repository revision.
        "model_revision": Path(onnx_model(model)._model_dir).name,
        **{f"sha256:{name}": value for name, value in MODEL_SHA256.items()},
        "fastembed_version": metadata.version("fastembed"),
        "dimensions": str(DIMENSIONS),
        "vector_format": VECTOR_FORMAT,
        "normalized": "true",
        "max_tokens": str(MAX_TOKENS),
        "chunk_count": str(chunk_count),
        "corpus_sha256": corpus_sha256,
    }


def chunk_rows(chunks, counts, vectors):
    """Return the database row of each chunk."""
    rows = []
    for item, count, vector in zip(chunks, counts, vectors, strict=True):
        values = {**item, "pages": json.dumps(item["pages"])}
        rows.append((*(values[key] for key in CHUNK_KEYS), count,
                     vector.astype(VECTOR_FORMAT).tobytes()))
    return rows


def build_database(path, rows, meta):
    """Write a new knowledge base and put it at path once it checks out."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # The directory is removed with whatever is left in it, also on failure.
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory, path.name)
        with closing(sqlite3.connect(temporary)) as connection:
            connection.executescript(SCHEMA)
            marks = ", ".join("?" * (len(CHUNK_KEYS) + 2))
            with connection:  # commits, or rolls back on an error
                connection.executemany(
                    f"INSERT INTO chunks VALUES ({marks})", rows)
                connection.executemany(
                    "INSERT INTO index_meta VALUES (?, ?)", meta.items())

        with closing(sqlite3.connect(temporary)) as connection:
            stored = connection.execute(
                "SELECT * FROM chunks ORDER BY rowid").fetchall()
            stored_meta = dict(
                connection.execute("SELECT * FROM index_meta"))
        if stored != rows or stored_meta != meta:
            raise ValueError("the database does not read back as written")

        os.replace(temporary, path)  # one atomic step


def main():
    """Build the knowledge base and report what went into it."""
    try:
        chunks, corpus_sha256 = load_chunks()
        model = load_model()
        counts = count_tokens(model, [item["text"] for item in chunks])
        check_lengths(chunks, counts)
        vectors = embed_texts(model, [item["text"] for item in chunks])
        meta = index_metadata(model, len(chunks), corpus_sha256)
        # Made before the database is replaced, so that nothing that can fail
        # comes after it.
        summary = []
        for name in extract.SOURCE_FILES:
            own = [count for item, count in zip(chunks, counts, strict=True)
                   if item["source_file"] == name]
            summary.append(f"{name}: {len(own)} chunks, "
                           f"longest {max(own)} tokens")
        build_database(DATABASE_PATH, chunk_rows(chunks, counts, vectors),
                       meta)
    except Exception as error:  # download and input errors are of many types
        print(f"ERROR: {error!r}\nThe knowledge base was not updated. Any "
              f"file at {DATABASE_PATH} is from an earlier run.",
              file=sys.stderr)
        return 1

    print("\n".join(summary))
    print(f"Embedded {len(vectors)} of {len(chunks)} chunks "
          f"({DIMENSIONS} dimensions) with {MODEL_NAME}.")
    print(f"Knowledge base written to {DATABASE_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
