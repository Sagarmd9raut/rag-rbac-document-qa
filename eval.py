"""Retrieval evaluation: Hit@K and latency against eval_set.json.

Usage:
    python eval.py                          # workspace demo-corp, K from TOP_K
    python eval.py --workspace demo-corp --k 4 --file eval_set.json

A question is a HIT at rank r if one of the top-r retrieved chunks contains any expected substring
(case-insensitive) and, when given, comes from the expected filename.
"""
import argparse
import json
import statistics
import sys
import time

import numpy as np

import config
import db
import rag


def first_hit_rank(hits, item):
    wanted = [s.lower() for s in item["expected_substrings"]]
    filename = item.get("expected_filename")
    for rank, hit in enumerate(hits, start=1):
        if filename and hit["filename"] != filename:
            continue
        text = hit["content"].lower()
        if any(s in text for s in wanted):
            return rank
    return None


def main():
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality and latency.")
    parser.add_argument("--workspace", default="demo-corp")
    parser.add_argument("--k", type=int, default=config.TOP_K)
    parser.add_argument("--file", default="eval_set.json")
    args = parser.parse_args()

    with open(args.file, encoding="utf-8") as handle:
        items = json.load(handle)

    conn = db.connect()
    ws = db.query_one(conn, "SELECT id FROM workspaces WHERE name = ?", (args.workspace,))
    if ws is None:
        sys.exit(f"Workspace '{args.workspace}' not found. Run `python seed.py` first.")

    rag.embed_texts(["warm up"])  # load the model before timing so load time is not counted

    ranks, latencies = [], []
    print(f"{'#':<3} {'rank':<5} {'ms':>8}  question")
    for i, item in enumerate(items, start=1):
        started = time.perf_counter()
        hits = rag.retrieve(conn, ws["id"], item["question"], top_k=args.k)
        elapsed_ms = (time.perf_counter() - started) * 1000
        rank = first_hit_rank(hits, item)
        ranks.append(rank)
        latencies.append(elapsed_ms)
        print(f"{i:<3} {str(rank or 'miss'):<5} {elapsed_ms:>8.1f}  {item['question']}")

    n = len(items)

    def hit_at(k):
        return sum(1 for r in ranks if r is not None and r <= k) / n

    mrr = sum(1 / r for r in ranks if r) / n
    summary = {
        "questions": n,
        "k": args.k,
        "hit_at_1": round(hit_at(1), 3),
        "hit_at_3": round(hit_at(min(3, args.k)), 3),
        f"hit_at_{args.k}": round(hit_at(args.k), 3),
        "mrr": round(mrr, 3),
        "avg_retrieval_latency_ms": round(statistics.mean(latencies), 1),
        "p95_retrieval_latency_ms": round(float(np.percentile(latencies, 95)), 1),
        "embedding_backend": config.EMBEDDING_BACKEND,
        "chunk_size": config.CHUNK_SIZE,
        "chunk_overlap": config.CHUNK_OVERLAP,
    }
    print("\n=== Summary ===")
    for key, value in summary.items():
        print(f"{key:<26} {value}")
    with open("eval_results.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print("\nSaved to eval_results.json - copy these numbers into your resume bullets.")


if __name__ == "__main__":
    main()
