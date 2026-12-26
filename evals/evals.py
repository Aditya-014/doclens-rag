"""Standalone retrieval evaluation script for DocLens RAG.

Measures Hit Rate@4 against a JSON file of test questions with expected page
numbers and/or keywords, and prints a clear pass/fail summary.

Usage:
    python evals/evals.py evals/sample_eval.json
    python evals/evals.py evals/sample_eval.json --top-k 4 --check-answers
"""

import argparse
import json
from pathlib import Path
import sys

# Ensure the project root is importable when executed as `python evals/evals.py`.
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.rag import FALLBACK_ANSWER, GeminiNotConfiguredError, generate_answer, retrieve_chunks


def evaluate_case(case: dict, top_k: int, check_answers: bool) -> dict:
    """Evaluate a single QA case against top-k retrieval (and optionally generation)."""
    question = case["question"]
    expected_pages = set(case.get("expected_pages", []))
    expected_keywords = [kw.lower() for kw in case.get("expected_keywords", [])]
    expect_fallback = bool(case.get("expect_fallback", False))

    chunks = retrieve_chunks(question=question, top_k=top_k)
    retrieved_pages = [c["page_number"] for c in chunks]
    combined_text = " ".join(c["content"].lower() for c in chunks)

    page_hit = bool(expected_pages.intersection(retrieved_pages)) if expected_pages else True
    keyword_hit = (
        any(kw in combined_text for kw in expected_keywords)
        if expected_keywords
        else True
    )

    if expect_fallback:
        # For unanswerable questions, retrieval itself isn't penalized; answer must fall back.
        retrieval_hit = True
        passed = True
    else:
        retrieval_hit = page_hit and keyword_hit
        passed = retrieval_hit

    answer_ok = None
    answer_preview = ""
    if check_answers or expect_fallback:
        answer = generate_answer(question=question, chunks=chunks)
        answer_preview = answer.replace("\n", " ")[:120]
        if expect_fallback:
            answer_ok = answer.strip() == FALLBACK_ANSWER
            passed = answer_ok
        else:
            answer_ok = (answer.strip() != FALLBACK_ANSWER) and (
                any(kw in answer.lower() for kw in expected_keywords)
                if expected_keywords
                else True
            )
            passed = passed and answer_ok

    return {
        "id": case.get("id", "?"),
        "question": question,
        "retrieved_pages": retrieved_pages,
        "expected_pages": sorted(expected_pages),
        "retrieval_hit": retrieval_hit,
        "answer_ok": answer_ok,
        "expect_fallback": expect_fallback,
        "passed": passed,
        "answer_preview": answer_preview,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate DocLens RAG retrieval Hit Rate@k.")
    parser.add_argument(
        "dataset",
        nargs="?",
        default=str(Path(__file__).resolve().parent / "sample_eval.json"),
        help="Path to evaluation JSON file (default: evals/sample_eval.json).",
    )
    parser.add_argument("--top-k", type=int, default=4, help="Number of chunks to retrieve (default: 4).")
    parser.add_argument(
        "--check-answers",
        action="store_true",
        help="Also call Gemini to verify grounded answer generation / fallback.",
    )
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        print(f"ERROR: Evaluation file not found: {dataset_path}", file=sys.stderr)
        return 1

    cases = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not cases:
        print("ERROR: Evaluation JSON must be a non-empty list of test cases.", file=sys.stderr)
        return 1

    print(f"Running {len(cases)} eval cases from {dataset_path} (top_k={args.top_k})...\n")

    results = []
    try:
        for case in cases:
            res = evaluate_case(case, top_k=args.top_k, check_answers=args.check_answers)
            results.append(res)
            status = "PASS" if res["passed"] else "FAIL"
            kind = "fallback" if res["expect_fallback"] else f"exp p.{res['expected_pages']}"
            print(
                f"[{status}] {res['id']} | got p.{res['retrieved_pages']} ({kind}) | {res['question']}"
            )
            if res["answer_preview"]:
                print(f"       answer: {res['answer_preview']}")
    except GeminiNotConfiguredError as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"\nERROR: Evaluation failed: {exc}", file=sys.stderr)
        return 1

    retrieval_cases = [r for r in results if not r["expect_fallback"]]
    hits = sum(1 for r in retrieval_cases if r["retrieval_hit"])
    total_retrieval = len(retrieval_cases)
    hit_rate = (hits / total_retrieval * 100.0) if total_retrieval else 0.0
    passed_count = sum(1 for r in results if r["passed"])

    print("\n--- Summary ---")
    print(f"Retrieval Hit Rate@{args.top_k}: {hits}/{total_retrieval} ({hit_rate:.1f}%)")
    print(f"Overall Passed:         {passed_count}/{len(results)}")

    return 0 if passed_count == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
