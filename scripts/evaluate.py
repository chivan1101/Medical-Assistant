#!/usr/bin/env python
"""Evaluation for the Medical Assistant.

Two parts:

1. Retrieval + guards benchmark (fast, no 7B model): compares the full pipeline
   against a simple baseline — plain top-3 embedding similarity (no anchors, no
   product filter, no deterministic catalogue/availability handling).
2. Optional generation comparison (--generation): "Model only" (weights) vs
   "Product docs" (RAG) on the same questions, using the real 7B. Slow on CPU.

Run:
    python scripts/evaluate.py                 # retrieval + guards, seconds
    python scripts/evaluate.py --generation    # adds model-only vs RAG answers
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import pipeline
from rag import LlamaCppEmbedding, load_index
from rag.index import ask as rag_ask, product_key

# -- held-out evaluation questions ------------------------------------------
# Each question names the product(s) a correct retrieval must surface. Written
# against the corpus before running; ingredient/availability questions are the
# ones plain similarity is expected to struggle with.
RETRIEVAL_SET: list[tuple[str, list[str]]] = [
    ("what is boska used for?", ["Boska"]),
    ("what is the composition of boska?", ["Boska"]),
    ("what is the dose of boska?", ["Boska"]),
    ("what is glumin xr 1000 used for?", ["Glumin XR 1000"]),
    ("what is the dose of tensivask?", ["Tensivask 5 mg"]),
    ("what is azitros used for?", ["Azitros"]),
    ("what is fepiram 800 used for?", ["Fepiram 800"]),
    ("what is the composition of orixa 120?", ["Orixa 120"]),
    ("what is eyboost plus?", ["Eyboost Plus"]),
    ("what is starcef 200 mg used for?", ["Starcef 200 mg"]),
    ("what is the composition of disolf?", ["Disolf"]),
    ("what is the dose of triacef?", ["Triacef"]),
    ("what is the composition of brainolin?", ["Brainolin 12.5", "Brainolin PS"]),
    ("what is stimuno forte?", ["Stimuno Forte (1x10 Capsules)"]),
    ("what is the dose of medixon 16 mg?", ["Medixon 16 mg"]),
    ("what is telgio 40 mg used for?", ["Telgio 40 mg"]),
    # ingredient / availability questions: the baseline has no anchor to focus on
    ("which product contains caffeine?", ["Boska"]),
    ("which product has amlodipine?", ["Tensivask 5 mg"]),
    ("which product contains gliclazide?", ["Fonylin MR 60 mg"]),
    ("do we have metformin?", ["Glumin 500", "Glumin XR 1000", "Glumin XR 500"]),
    ("do we have paracetamol?", ["Boska"]),
    ("do we have piracetam?", ["Fepiram 800"]),
    ("what are the side effects of ceftriaxone?", ["Triacef"]),
    ("what is the composition of herbakof?", ["HerbaKOF 100 ml", "HerbaKOF Stick Pack (12x15 ml)"]),
]

# Guard / accuracy questions checked on the pipeline result itself.
GUARD_SET: list[tuple[str, str, object]] = [
    ("how many sku we have", "answer contains 68 product leaflets", lambda r: "68 product leaflets" in r["answer"]),
    ("how many brands do we have", "answer contains 51 brands", lambda r: "51 brands" in r["answer"]),
    ("how many products mention diabetes", "6 product leaflets", lambda r: "6 product leaflets" in r["answer"]),
    ("do we have metformin", "lists all 3 Glumin products", lambda r: all(n in r["answer"] for n in ("Glumin 500", "Glumin XR 1000", "Glumin XR 500"))),
    ("do we have meformin", "typo corrected to metformin", lambda r: "metformin" in r["answer"] and any("meformin" in n for n in r.get("notes", []))),
    ("which product contains caffeine", "Boska", lambda r: "Boska" in r["answer"]),
    ("does boska contain caffeine", "yes", lambda r: r["answer"].startswith("Yes") and "Boska" in r["answer"]),
    ("does boska contain metformin", "no", lambda r: r["answer"].startswith("No")),
    ("do we have botox", "not found / abstained", lambda r: r["abstained"] and "couldn't find" in r["answer"]),
    ("what products do you have", "lists the catalogue", lambda r: "68 product leaflets" in r["answer"] and "Boska" in r["answer"]),
    ("hi", "greeting guidance", lambda r: r["abstained"] and r.get("reason") == "greeting"),
    ("what are the side effects of ceftriaxone?", "grounded in Triacef", lambda r: [s["title"] for s in r["sources"]] == ["Triacef • Dexa Group"]),
]

# Model-only vs RAG comparison (--generation).
GENERATION_SET: list[tuple[str, list[str], list[str]]] = [
    # question, expected product names in the answer, expected factual keywords
    ("how many sku we have", ["68"], ["68"]),
    ("do we have metformin", ["Glumin"], ["metformin"]),
    ("which product contains caffeine", ["Boska"], ["Boska"]),
    ("what is boska used for", ["Boska"], ["headache", "pain"]),
    ("what is the composition of boska", ["Boska"], ["paracetamol", "caffeine"]),
    ("what are the side effects of ceftriaxone", ["Triacef"], ["ceftriaxone"]),
]


def product_keys(titles: list[str]) -> list[str]:
    return [product_key(t) for t in titles]


def retrieval_metrics(expected: list[str], retrieved: list[str]) -> dict:
    exp = set(expected)
    got = set(retrieved)
    return {
        "hit@1": bool(retrieved) and retrieved[0] in exp,
        "hit@3": bool(got & exp),
        "clean": bool(retrieved) and all(r in exp for r in retrieved),
        "coverage": exp <= got,
        "purity": (sum(1 for r in retrieved if r in exp) / len(retrieved)) if retrieved else 0.0,
    }


def run_retrieval(index, embedder) -> dict:
    # Baseline: plain top-3 embedding similarity, no anchors/filters/guards.
    baseline = index.as_retriever(similarity_top_k=3)
    rows = []
    for question, expected in RETRIEVAL_SET:
        nodes = baseline.retrieve(question)
        naive = product_keys([n.node.metadata.get("title", "") for n in nodes])
        result = rag_ask(index, question, None, top_k=3, extractive=True)
        guarded = product_keys([s["title"] for s in result["sources"]])
        rows.append(
            {
                "question": question,
                "expected": expected,
                "baseline": naive,
                "ours": guarded,
                "baseline_metrics": retrieval_metrics(expected, naive),
                "ours_metrics": retrieval_metrics(expected, guarded),
            }
        )
    n = len(rows)
    summary = {
        "questions": n,
        "baseline": {
            "hit@1": sum(r["baseline_metrics"]["hit@1"] for r in rows) / n,
            "hit@3": sum(r["baseline_metrics"]["hit@3"] for r in rows) / n,
            "clean": sum(r["baseline_metrics"]["clean"] for r in rows) / n,
            "coverage": sum(r["baseline_metrics"]["coverage"] for r in rows) / n,
            "purity": sum(r["baseline_metrics"]["purity"] for r in rows) / n,
        },
        "ours": {
            "hit@1": sum(r["ours_metrics"]["hit@1"] for r in rows) / n,
            "hit@1_any": 0.0,
            "hit@3": sum(r["ours_metrics"]["hit@3"] for r in rows) / n,
            "clean": sum(r["ours_metrics"]["clean"] for r in rows) / n,
            "coverage": sum(r["ours_metrics"]["coverage"] for r in rows) / n,
            "purity": sum(r["ours_metrics"]["purity"] for r in rows) / n,
        },
    }
    return {"rows": rows, "summary": summary}


def run_guards(index) -> dict:
    rows = []
    for question, expectation, check in GUARD_SET:
        result = rag_ask(index, question, None, top_k=3, extractive=True)
        rows.append(
            {
                "question": question,
                "expected": expectation,
                "passed": bool(check(result)),
                "answer": result["answer"][:160],
                "sources": product_keys([s["title"] for s in result["sources"]]),
            }
        )
    passed = sum(r["passed"] for r in rows)
    return {"rows": rows, "summary": {"questions": len(rows), "passed": passed, "accuracy": passed / len(rows)}}


def run_generation(index) -> dict:
    """Model-only vs RAG on the same questions (needs the 7B)."""
    generator = pipeline.generator
    rows = []
    for question, brands, keywords in GENERATION_SET:
        # Baseline: weights only, no retrieval.
        t0 = time.time()
        model_only = pipeline.chat_reply(question, [])
        model_time = time.time() - t0
        # Ours: grounded RAG (full mode, real generation).
        t0 = time.time()
        result = rag_ask(
            index, question, generator, top_k=3, extractive=False, min_score=pipeline.RAG_MIN_SCORE
        )
        rag_time = time.time() - t0
        for label, answer, sources in (
            ("model_only", model_only, []),
            ("rag", result["answer"], result["sources"]),
        ):
            text = answer.lower()
            rows.append(
                {
                    "question": question,
                    "mode": label,
                    "brand_hit": any(b.lower() in text for b in brands),
                    "fact_hit": any(k.lower() in text for k in keywords),
                    "citations": len(sources),
                    "unsupported": len(result.get("unsupported", [])) if label == "rag" else None,
                    "seconds": round(model_time if label == "model_only" else rag_time, 1),
                    "answer": answer[:220],
                }
            )
    modes = {}
    for mode in ("model_only", "rag"):
        subset = [r for r in rows if r["mode"] == mode]
        modes[mode] = {
            "brand_hit": sum(r["brand_hit"] for r in subset) / len(subset),
            "fact_hit": sum(r["fact_hit"] for r in subset) / len(subset),
            "cited": sum(r["citations"] > 0 for r in subset) / len(subset),
            "avg_seconds": round(sum(r["seconds"] for r in subset) / len(subset), 1),
        }
    return {"rows": rows, "summary": modes}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generation", action="store_true", help="also run 7B model-only vs RAG")
    parser.add_argument("--out", default="data/eval_results.json")
    args = parser.parse_args()

    embedder = LlamaCppEmbedding(
        repo_id=pipeline.EMBED_REPO,
        filename=pipeline.EMBED_FILE,
        n_gpu_layers=pipeline.EMBED_GPU_LAYERS,
    )
    index = load_index(pipeline.INDEX_DIR, embedder)

    report = {
        "retrieval": run_retrieval(index, embedder),
        "guards": run_guards(index),
    }
    if args.generation:
        report["generation"] = run_generation(index)

    out = Path(args.out)
    out.write_text(json.dumps(report, indent=2))

    print("=== Retrieval benchmark (naive top-3 vs guarded RAG) ===")
    print(f"questions: {report['retrieval']['summary']['questions']}")
    for metric in ("hit@1", "hit@3", "clean", "coverage", "purity"):
        b = report["retrieval"]["summary"]["baseline"][metric]
        o = report["retrieval"]["summary"]["ours"][metric]
        print(f"  {metric:9} baseline {b:6.1%}   ours {o:6.1%}")
    print("\n=== Guard / accuracy benchmark ===")
    g = report["guards"]["summary"]
    print(f"  passed {g['passed']}/{g['questions']} ({g['accuracy']:.1%})")
    for row in report["guards"]["rows"]:
        if not row["passed"]:
            print("  FAIL:", row["question"], "->", row["answer"])
    if args.generation:
        print("\n=== Model only vs RAG (7B) ===")
        for mode, stats in report["generation"]["summary"].items():
            print(f"  {mode:12} brand {stats['brand_hit']:.1%}  fact {stats['fact_hit']:.1%}  cited {stats['cited']:.1%}  avg {stats['avg_seconds']}s")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
