import json
import os
from datetime import datetime

QLORA_DATASET_PATH = "training/msme_audit_feedback.jsonl"


def compute_ensemble_benchmark(
    gemini_report: dict | None,
    openrouter_report: dict | None,
    ml_scores: list[dict],
    sandbox_math: dict,
) -> dict:
    """
    Ed Donner Week 6-8 Ensemble Evaluator:
    Compares 4 independent signals:
    1. Frontier LLM (Gemini 3.1 Flash-Lite)
    2. Open-Source / Routed LLM (OpenRouter)
    3. Classical ML Specialist (RandomForest + IsolationForest)
    4. Weighted Multi-Signal Ensemble + Zero-Math Sandbox Ground Truth
    """
    g_risk = int(gemini_report["risk_score"]) if gemini_report else 50
    o_risk = int(openrouter_report["risk_score"]) if openrouter_report else 50

    outliers = sum(1 for m in ml_scores if m.get("is_statistical_outlier"))
    ml_risk = min(100, int((outliers / max(1, len(ml_scores))) * 100))

    savings = float(sandbox_math.get("net_recoverable_savings_inr", 0.0))
    billed = max(1.0, float(sandbox_math.get("total_billed_payable", 1.0)))
    sandbox_variance_pct = round((savings / billed) * 100.0, 2)
    sandbox_risk = min(100, int(sandbox_variance_pct * 4.5)) if savings > 0 else 5

    # Weighted Ensemble (Frontier 0.35 + OpenRouter 0.25 + ML Specialist 0.15 + Deterministic Sandbox 0.25)
    ensemble_risk = round(
        (0.35 * g_risk) + (0.25 * o_risk) + (0.15 * ml_risk) + (0.25 * sandbox_risk), 1
    )

    model_agreement_gap = abs(g_risk - o_risk)
    confidence_label = (
        "HIGH CONSENSUS"
        if model_agreement_gap <= 15
        else ("MODERATE DIVERGENCE" if model_agreement_gap <= 30 else "HIGH CONFLICT — ESCALATE")
    )

    rows = [
        ["Gemini 3.1 Flash-Lite (Frontier)", f"{g_risk}/100", len((gemini_report or {}).get("findings", [])), "0.35"],
        ["OpenRouter Free (Independent Peer)", f"{o_risk}/100", len((openrouter_report or {}).get("findings", [])), "0.25"],
        ["Scikit-Learn ML Price Specialist", f"{ml_risk}/100", outliers, "0.15"],
        ["Cloud Sandbox Deterministic Ground Truth", f"{sandbox_risk}/100", f"₹{savings:,.2f} ({sandbox_variance_pct}%)", "0.25"],
        ["WEIGHTED SUPPLYGUARD ENSEMBLE", f"{ensemble_risk}/100", confidence_label, "1.00"],
    ]

    return {
        "ensemble_risk_score": ensemble_risk,
        "agreement_gap": model_agreement_gap,
        "confidence_label": confidence_label,
        "benchmark_rows": rows,
    }


def append_qlora_training_example(
    audit_state: dict, human_decision: str, reviewer_note: str
) -> dict:
    """
    Continuous Learning Loop (Week 7 Fine-Tuning Data Curation):
    Exports every human-verified audit decision into an instruction-tuning JSONL record
    formatted for 4-bit NF4 QLoRA fine-tuning (training/qlora_pipeline.py).
    """
    os.makedirs(os.path.dirname(QLORA_DATASET_PATH), exist_ok=True)
    scanned = audit_state.get("scanned", {})
    math_box = {
        k: v for k, v in audit_state.get("sandbox_math", {}).items() if k != "sandbox_telemetry"
    }

    record = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "messages": [
            {
                "role": "system",
                "content": "You are a QLoRA-specialized MSME procurement auditor. Output exact ₹ overcharges, clause citations, and human-aligned risk decisions.",
            },
            {
                "role": "user",
                "content": f"Audit Document ({scanned.get('reference_id')} | {scanned.get('vendor')}):\n{audit_state.get('raw_document', '')}",
            },
            {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "verified_savings_inr": math_box.get("net_recoverable_savings_inr", 0.0),
                        "human_verified_decision": human_decision,
                        "reviewer_note": reviewer_note,
                        "confirmed_flags": [
                            {"title": f["title"], "clause": f["clause_ref"], "consensus": f["consensus"]}
                            for f in audit_state.get("consensus_flags", [])
                        ],
                    },
                    ensure_ascii=False,
                ),
            },
        ],
    }

    with open(QLORA_DATASET_PATH, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    with open(QLORA_DATASET_PATH, "r", encoding="utf-8") as fh:
        total_samples = sum(1 for _ in fh)

    return {"dataset_path": QLORA_DATASET_PATH, "total_samples": total_samples}