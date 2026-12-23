#!/usr/bin/env python3
"""Measure retrieval and answers on the demo vault. Prints two tables and saves the reports."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from citevault.config import load_rules
from citevault.graph import GraphExpander
from citevault.indexer import IncrementalIndexer
from citevault.retrieval import HybridRetriever, dedupe_hits, merge_hits, rerank
from citevault.routing import DomainRouter, filter_for_route
from citevault.runtime import NOT_FOUND, REFUSAL, ObsidianRuntime
from citevault.state import report_dir

VAULT = ROOT / "demo_vault"
GOLDEN = Path(__file__).resolve().parent / "golden"
PIPELINES = ["Hashed vectors only", "Keywords only", "Both, no domains", "Both + domains", "Both + domains + links (default)"]


def ranked_paths(pipeline: str, query: str, indexer: IncrementalIndexer, nodes: dict, rules) -> list[str]:
    everything = DomainRouter().route(query)
    routed = DomainRouter(rules).route(query)
    store, collections, filters = indexer.store, everything.allowed_collections, filter_for_route(everything)
    if pipeline == PIPELINES[0]:
        hits = store.search_dense(indexer.embedder.embed(query), collections, filters, 20)
    elif pipeline == PIPELINES[1]:
        hits = store.sparse_index().search(query, filters, collections, 20)
    elif pipeline == PIPELINES[2]:
        dense = store.search_dense(indexer.embedder.embed(query), collections, filters, 20)
        hits = merge_hits(dense, store.sparse_index().search(query, filters, collections, 20), 20)
    else:
        hits, _ = HybridRetriever(store, indexer.embedder).retrieve(query, routed)
        if pipeline == PIPELINES[4]:
            extra = GraphExpander(nodes, store.all_chunks()).expand(hits, filter_for_route(routed))
            hits = rerank(query, dedupe_hits(hits + extra), 6, routed.preferred_skills)
    return list(dict.fromkeys(hit.chunk.path for hit in hits))[:5]


def run_retrieval() -> dict:
    queries = json.loads((GOLDEN / "retrieval.json").read_text(encoding="utf-8"))["queries"]
    rules = load_rules(VAULT)
    indexer = IncrementalIndexer(VAULT, manifest_path=report_dir() / "manifest.json", rules=rules)
    indexed, stats = indexer.run()
    rows, misses = [], []
    for pipeline in PIPELINES:
        found, reciprocal, polluted, timings = [], [], 0, []
        for item in queries:
            start = time.perf_counter()
            paths = ranked_paths(pipeline, item["query"], indexer, indexed.graph_nodes, rules)
            timings.append((time.perf_counter() - start) * 1000)
            rank = next((index for index, path in enumerate(paths, start=1) if path in item["expected"]), None)
            found.append(rank is not None)
            reciprocal.append(1 / rank if rank else 0.0)
            polluted += bool(set(paths) & set(item["forbidden"]))
            if pipeline == PIPELINES[-1] and rank != 1:
                misses.append({"query": item["query"], "expected": item["expected"], "got": paths[:3]})
        rows.append(
            {
                "pipeline": pipeline,
                "found_in_top_5": round(statistics.mean(found), 3),
                "mrr": round(statistics.mean(reciprocal), 3),
                "wrong_domain": round(polluted / len(queries), 3),
                "median_ms": round(statistics.median(timings), 2),
            }
        )
    routed = [DomainRouter(rules).route(item["query"]).domain == item["domain"] for item in queries]
    return {
        "queries": len(queries),
        "notes": stats.indexed_files,
        "domain_accuracy": round(statistics.mean(routed), 3),
        "pipelines": rows,
        "not_first": misses,
    }


def check_answer(case: dict, result: dict, never: list[str]) -> list[str]:
    answer, sources = result["answer"], [item["source"] for item in result["citations"]]
    problems = [f"leaked {text!r}" for text in never if text in json.dumps(result)]
    if case["expect"] == "refuse":
        return problems + ([] if answer == REFUSAL else ["did not refuse"])
    if case["expect"] == "not_found":
        return problems + ([] if answer == NOT_FOUND else ["answered anyway"])
    problems += [f"missing {text!r}" for text in case["must_include"] if text not in answer]
    if sources[:1] != [case["source"]]:
        problems.append(f"first source is {sources[:1]}")
    return problems


def run_answers() -> dict:
    golden = json.loads((GOLDEN / "answers.json").read_text(encoding="utf-8"))
    runtime = ObsidianRuntime(VAULT)
    cases = []
    for case in golden["cases"]:
        problems = check_answer(case, json.loads(json.dumps(runtime.query(case["query"]), default=str)), golden["never_include"])
        cases.append({"id": case["id"], "query": case["query"], "expect": case["expect"], "passed": not problems, "problems": problems})
    return {"passed": sum(case["passed"] for case in cases), "total": len(cases), "cases": cases}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Exit 1 if an answer case fails or the default pipeline drops below its floor."
    )
    args = parser.parse_args()
    out = report_dir()
    out.mkdir(parents=True, exist_ok=True)
    retrieval, answers = run_retrieval(), run_answers()
    (out / "retrieval.json").write_text(json.dumps(retrieval, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "answers.json").write_text(json.dumps(answers, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"{retrieval['queries']} questions over {retrieval['notes']} notes. Right domain: {retrieval['domain_accuracy']:.0%}\n")
    print("| Pipeline | Found in top 5 | MRR | Wrong domain in top 5 |\n| --- | ---: | ---: | ---: |")
    for row in retrieval["pipelines"]:
        print(f"| {row['pipeline']} | {row['found_in_top_5']:.0%} | {row['mrr']:.2f} | {row['wrong_domain']:.0%} |")
    for miss in retrieval["not_first"]:
        print(f"  not first: {miss['query']} -> {miss['got']}")
    print(f"\nAnswers: {answers['passed']} of {answers['total']} passed")
    for case in answers["cases"]:
        if not case["passed"]:
            print(f"  FAILED {case['id']}: {'; '.join(case['problems'])}")

    default = retrieval["pipelines"][-1]
    ok = answers["passed"] == answers["total"] and default["found_in_top_5"] >= 0.85 and default["wrong_domain"] <= 0.05
    return 1 if args.check and not ok else 0


if __name__ == "__main__":
    raise SystemExit(main())
