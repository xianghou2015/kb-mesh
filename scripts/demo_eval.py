"""Credential-free evaluation demo; all model/retrieval outputs are synthetic fixtures."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Run directly from a checkout, without installing the service or its dependencies.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kbmesh.agents.guards import check_citations  # noqa: E402
from kbmesh.eval.metrics import AgentCase, agent_metrics, citation_validity, retrieval_metrics  # noqa: E402


def evaluate(*, regress: bool) -> dict:
    # Fictional help-centre document. No LLM, search, external database or credentials.
    doc = {"returns": "Unused items can be returned within 30 days."}
    expected = doc["returns"]
    retrieved = ["returns"] if not regress else ["unrelated"]
    answer = expected + (" [1]" if not regress else " [9]")
    mapping = {"1": "returns"}
    retrieval = retrieval_metrics(["returns"], retrieved, k=1)
    assert retrieval is not None
    citation = check_citations(answer, mapping, evidence_ids=retrieved)
    # Missing evidence with a stale citation map must never become a valid answer.
    unsupported = check_citations(
        "The warranty lasts 10 years. [1]", mapping, evidence_ids=[]
    )
    refusal = agent_metrics([
        AgentCase(
            expected_refusal=True,
            final_status="refused" if unsupported.verdict == "refuse" else "answered",
        )
    ])
    return {
        "supported": {
            "question": "What is the return window?",
            "source_fixture": expected,
            "candidate_answer": answer,
            "recall_at_1": retrieval.recall_at_k,
            "citation_validity": citation_validity(answer, mapping, evidence_ids=retrieved),
            "citation_verdict": citation.verdict,
            "valid_evidence_ids": citation.cited_ids,
        },
        "unsupported": {
            "question": "How long is the warranty?",
            "candidate_answer": "The warranty lasts 10 years. [1]",
            "citation_verdict": unsupported.verdict,
            "refuse_correctness": refusal["refuse_correctness"],
        },
    }


def report(*, regress: bool) -> dict:
    baseline = evaluate(regress=False)
    candidate = evaluate(regress=regress)
    regressions = []
    for group, metrics in (
        ("supported", ("recall_at_1", "citation_validity")),
        ("unsupported", ("refuse_correctness",)),
    ):
        for metric in metrics:
            before = baseline[group][metric]
            after = candidate[group][metric]
            # Illustrative absolute release threshold: every deterministic fixture must pass.
            if after < 1.0:
                regressions.append(
                    {"group": group, "metric": metric, "baseline": before, "candidate": after}
                )
    return {
        "mode": "synthetic_fixture_only",
        "baseline": baseline,
        "candidate": candidate,
        "regressions": regressions,
        "gate": "fail" if regressions else "pass",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regression", action="store_true", help="inject retrieval/citation failures")
    args = parser.parse_args()
    result = report(regress=args.regression)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return int(result["gate"] != "pass")


if __name__ == "__main__":
    raise SystemExit(main())
