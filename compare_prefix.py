"""Compare semantic search with and without the BGE query prefix.

The expected chunks were chosen from the chunk texts before the first run. The
rank is that of the best placed expected chunk among all chunks. The prefix is
to be adopted only if some ranks improve and none get worse.

Run with: python compare_prefix.py (after python embed.py)
"""

import retrieve

# The instruction on the model card, for queries only.
PREFIX = "Represent this sentence for searching relevant passages: "

QUESTIONS = [
    ("Which code means the passenger disputed the charge?",
     {"data_dictionary:payment_type"}),
    ("How can I tell whether a record was saved in the vehicle before it was "
     "sent?", {"data_dictionary:store_and_fwd_flag"}),
    ("Are gratuities handed to the driver in cash recorded?",
     {"data_dictionary:tip_amount", "data_dictionary:total_amount"}),
    ("What additional fee applies to rides starting at the airports?",
     {"data_dictionary:airport_fee"}),
    ("Which number stands for a trip to Newark?",
     {"data_dictionary:RatecodeID"}),
    ("When did app companies get their own license category?",
     {"user_guide:02"}),
    ("How often is new trip data published?", {"user_guide:04"}),
    ("Can I filter the records before I download them?",
     {"user_guide:04", "user_guide:05"}),
    ("Are shared rides flagged accurately for Lyft?", {"user_guide:09"}),
    ("Which base license numbers belong to Via?", {"user_guide:table-p5"}),
    ("How do I turn zone numbers into neighborhood names?",
     {"user_guide:10"}),
    ("Why is TLC moving away from CSV files?", {"parquet:01"}),
    ("Juno base names", {"user_guide:table-p4"}),
    ("contact email", {"user_guide:11"}),
]

# Nothing in the documents answers these. Only their best score is shown.
UNRELATED = ["What is the weather forecast for tomorrow?",
             "How do I renew a passport?"]


def search_all(index, query):
    """Return every chunk, best first."""
    return retrieve.semantic_search(index, query, top_k=len(index.chunks))


def best_rank(results, expected):
    """Return the 1-based rank of the best placed expected chunk."""
    return next(rank for rank, result in enumerate(results, 1)
                if result["chunk_id"] in expected)


def main():
    index = retrieve.load_index()
    ranks = []
    print("rank without -> with prefix")
    for question, expected in QUESTIONS:
        plain = best_rank(search_all(index, question), expected)
        prefixed = best_rank(search_all(index, PREFIX + question), expected)
        ranks.append((plain, prefixed))
        print(f"{plain:>3} -> {prefixed:<3} {question}")

    for name, column in [("without", 0), ("with", 1)]:
        hits = sum(pair[column] <= retrieve.TOP_K for pair in ranks)
        first = sum(pair[column] == 1 for pair in ranks)
        print(f"{name} prefix: {hits} of {len(ranks)} in the top "
              f"{retrieve.TOP_K}, {first} ranked first")
    print(f"better: {sum(after < before for before, after in ranks)}, "
          f"worse: {sum(after > before for before, after in ranks)}")

    print("best score of unrelated questions, without -> with prefix")
    for question in UNRELATED:
        plain = search_all(index, question)[0]["similarity"]
        prefixed = search_all(index, PREFIX + question)[0]["similarity"]
        print(f"{plain:.3f} -> {prefixed:.3f} {question}")


if __name__ == "__main__":
    main()
