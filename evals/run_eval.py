import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from retriever import HybridRetriever

DATASET_PATH = Path("evals/golden_dataset.jsonl")
MIN_HIT_RATE_AT_3 = 0.75
MIN_REFUSAL_ACC = 1.0

def load_dataset (path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return[json.loads(line) for line in f if line.strip()]

def main():
    cases = load_dataset(DATASET_PATH)
    retriever = HybridRetriever(path="data/qdrant_local")

    positive_cases = 0
    hits_at_3 = 0
    rr_sum = 0.0

    negative_cases = 0
    refusals_correct = 0

    try:
        for case in cases:
            results = retriever.search(case["query"], top_k=3)
            returned_ids = [r["issue_number"] for r in results]

            if case["should_refuse"]:
                negative_cases += 1
                passed = len(returned_ids) == 0
                if passed:
                    refusals_correct += 1
                status = "PASS" if passed else "FAIL"
                print(f"[{status}] {case['id']} (refusal): returned={returned_ids}")
            else:
                positive_cases += 1
                expected = set(case["expected_issue_numbers"])
                rank = next((i+1 for i, num in enumerate(returned_ids) if num in expected), None)
                if rank is not None:
                    hits_at_3 += 1 
                    rr_sum += 1.0/rank
                    status = f"PASS (rank={rank})"
                else:
                    status="FAIL"
                print(f"[{status}] {case['id']}: expected={list(expected)}, returned={returned_ids}")

    finally:
        retriever.client.close()

    hit_rate = hits_at_3 / positive_cases if positive_cases else 0.0
    mrr = rr_sum / positive_cases if positive_cases else 0.0
    refusal_acc = refusals_correct / negative_cases if negative_cases else 1.0

    print("\n--- Eval Summary ---")
    print(f"Hit Rate@3:       {hit_rate:.2f} (threshold >= {MIN_HIT_RATE_AT_3:.2f})")
    print(f"MRR:              {mrr:.2f}")
    print(f"Refusal Accuracy: {refusal_acc:.2f} (threshold >= {MIN_REFUSAL_ACC:.2f})")

    if hit_rate < MIN_HIT_RATE_AT_3 or refusal_acc < MIN_REFUSAL_ACC:
        print("\nEVAL GATE FAILED.")
        sys.exit(1)

    print("\nEVAL GATE PASSED.")


if __name__ == "__main__":
    main()



