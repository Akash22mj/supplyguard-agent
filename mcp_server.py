import json
from mcp.server.fastmcp import FastMCP
from core.rag_evaluator import EvaluatedContractRAG
from sandbox.cloud_executor import DualSandboxExecutor
from agents.supplyguard_agents import SupplyGuardOrchestrator

mcp = FastMCP(
    name="SupplyGuard Procurement Watchdog MCP",
    instructions=(
        "Autonomous MSME procurement and contract audit server. "
        "Provides Hybrid Dense+Sparse RAG contract lookup (with MRR/nDCG metrics), "
        "deterministic sandbox financial/GST reconciliation, and dual-model invoice auditing."
    ),
)

_rag = EvaluatedContractRAG()
_sandbox = DualSandboxExecutor()
_orchestrator = SupplyGuardOrchestrator()


@mcp.tool()
def search_master_supply_agreements(query: str, top_k: int = 3) -> str:
    """
    Search indexed MSME Master Supply Agreements and GST policies using
    Hybrid Dense (gemini-embedding-001) + Sparse TF-IDF RRF retrieval.
    Returns matching clauses along with quantitative MRR and nDCG metrics.
    """
    res = _rag.retrieve_and_evaluate(query=query, top_k=top_k)
    return json.dumps(
        {
            "retrieval_mode": res["retrieval_mode"],
            "mrr": res["mrr"],
            "ndcg": res["ndcg"],
            "clauses": [
                {
                    "doc_id": d["doc_id"],
                    "vendor": d["vendor"],
                    "title": d["title"],
                    "similarity": d["similarity"],
                    "content": d["content"],
                }
                for d in res["retrieved_docs"]
            ],
        },
        indent=2,
    )


@mcp.tool()
def verify_invoice_math_in_sandbox(line_items_json: str) -> str:
    """
    Execute deterministic Python financial and GST slab reconciliation inside an
    isolated sandbox. Input must be a JSON list of line items with keys:
    name, qty, billed_unit, contract_unit, billed_gst_pct, contract_gst_pct.
    """
    items = json.loads(line_items_json)
    result = _sandbox.execute_reconciliation(items, prefer_cloud=True)
    return json.dumps(result, indent=2)


@mcp.tool()
def audit_supplier_document(document_text: str) -> str:
    """
    Run the full 7-stage SupplyGuard autonomous audit pipeline (Hybrid RAG, Scanner,
    ML Anomaly Detector, Cloud Sandbox Math, Gemini + OpenRouter Consensus, and Judge).
    """
    audit = _orchestrator.run_full_audit(
        document_text=document_text,
        auto_notify_pushover=False,
    )
    return json.dumps(
        {
            "scanned": audit["scanned"],
            "rag_metrics": {
                "mrr": audit["rag"]["mrr"],
                "ndcg": audit["rag"]["ndcg"],
                "judge_faithfulness": audit["judge_eval"],
            },
            "sandbox_math": {
                k: v for k, v in audit["sandbox_math"].items() if k != "sandbox_telemetry"
            },
            "ensemble_risk_score": audit["benchmark"]["ensemble_risk_score"],
            "consensus_flags": audit["consensus_flags"],
        },
        indent=2,
    )


if __name__ == "__main__":
    mcp.run()