import os
import json
import html
import gradio as gr
from data.sample_vault import SAMPLE_AUDIT_CASES, CONTRACT_KNOWLEDGE_BASE
from core.multimodal_parser import MultimodalDocumentParser
from core.benchmark_eval import append_qlora_training_example, QLORA_DATASET_PATH
from training.qlora_pipeline import get_qlora_config_summary
from agents.supplyguard_agents import (
    SupplyGuardOrchestrator,
    log_human_decision,
    fetch_recent_decisions,
    send_pushover_alert,
)
from agents.chatbot_agent import SupplyGuardAdvisorChatbot

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Rajdhani:wght@600;700&family=JetBrains+Mono:wght@400;600&display=swap');

:root, .dark {
    --body-background-fill: #090A0D !important;
    --background-fill-primary: #111318 !important;
    --background-fill-secondary: #161920 !important;
    --block-background-fill: #12141A !important;
    --block-border-color: #27272F !important;
    --block-label-background-fill: #181A22 !important;
    --block-label-text-color: #D4AF37 !important;
    --block-title-text-color: #F4F4F5 !important;
    --body-text-color: #E4E4E7 !important;
    --body-text-color-subdued: #A1A1AA !important;
    --border-color-primary: #2A2D36 !important;
    --border-color-accent: #C5A059 !important;
    --input-background-fill: #0D0F14 !important;
    --input-border-color: #2D303A !important;
    --input-border-color-focus: #D4AF37 !important;
    --button-secondary-background-fill: #1C1F27 !important;
    --button-secondary-text-color: #E4E4E7 !important;
    --button-secondary-border-color: #343844 !important;
    --table-even-background-fill: #111318 !important;
    --table-odd-background-fill: #151820 !important;
    --table-border-color: #262933 !important;
    --color-accent: #D4AF37 !important;
    --color-accent-soft: rgba(212, 175, 55, 0.14) !important;
}

html, body {
    background: #090A0D !important;
    color: #E4E4E7 !important;
    font-family: 'Inter', Arial, sans-serif !important;
}

.gradio-container {
    max-width: 100% !important;
    width: 100% !important;
    padding: 16px 26px 28px 26px !important;
    background: radial-gradient(circle at top right, rgba(212, 175, 55, 0.08), transparent 42%), #090A0D !important;
}

/* Header Command Bar */
.sg-header {
    background: linear-gradient(135deg, #13151B 0%, #0D0F14 100%);
    border: 1px solid rgba(212, 175, 55, 0.35);
    border-left: 4px solid #D4AF37;
    border-radius: 12px;
    padding: 18px 24px;
    margin-bottom: 16px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 14px;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.45);
}
.sg-title {
    font-family: 'Rajdhani', 'Inter', sans-serif !important;
    font-size: 28px;
    font-weight: 700;
    letter-spacing: 1px;
    color: #FAF8F2;
    margin: 0;
    line-height: 1.1;
}
.sg-title span {
    color: #D4AF37;
}
.sg-subtitle {
    color: #A1A1AA;
    font-size: 13px;
    margin: 5px 0 0 0;
}
.sg-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}
.sg-badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.5px;
    padding: 5px 10px;
    border-radius: 6px;
    background: rgba(212, 175, 55, 0.12);
    border: 1px solid rgba(212, 175, 55, 0.4);
    color: #E7C96F;
}

/* 4-Card Executive KPI Strip */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 14px;
    margin-bottom: 16px;
}
@media (max-width: 1100px) {
    .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
.kpi-card {
    background: linear-gradient(180deg, #151820 0%, #101218 100%);
    border: 1px solid #262933;
    border-top: 2px solid #C5A059;
    border-radius: 10px;
    padding: 14px 16px;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.35);
}
.kpi-card.highlight {
    border-color: rgba(212, 175, 55, 0.55);
    background: linear-gradient(180deg, rgba(212, 175, 55, 0.12) 0%, #111318 100%);
}
.kpi-label {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.9px;
    color: #A1A1AA;
    margin-bottom: 6px;
    font-weight: 600;
}
.kpi-value {
    font-family: 'Rajdhani', 'Inter', sans-serif;
    font-size: 28px;
    font-weight: 700;
    color: #FAF8F2;
    line-height: 1.1;
}
.kpi-card.highlight .kpi-value {
    color: #E7C96F;
}
.kpi-meta {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11.5px;
    color: #9CA3AF;
    margin-top: 6px;
    line-height: 1.35;
}

/* Section Headers & Panels */
.sg-section-label {
    font-family: 'Rajdhani', 'Inter', sans-serif;
    font-size: 17px;
    font-weight: 700;
    letter-spacing: 0.7px;
    text-transform: uppercase;
    color: #E7C96F;
    border-bottom: 1px solid #262933;
    padding-bottom: 6px;
    margin: 4px 0 10px 0;
}
.panel-box {
    background: #111318 !important;
    border: 1px solid #262933 !important;
    border-radius: 12px !important;
    padding: 16px !important;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
}

/* Buttons */
button.primary {
    background: linear-gradient(135deg, #D4AF37 0%, #B38A28 100%) !important;
    color: #090A0D !important;
    font-weight: 700 !important;
    border: none !important;
    letter-spacing: 0.4px;
    transition: all 0.2s ease !important;
}
button.primary:hover {
    filter: brightness(1.1) !important;
    transform: translateY(-1px);
}
button.secondary {
    background: #1B1E26 !important;
    color: #F4F4F5 !important;
    border: 1px solid #353947 !important;
    font-weight: 600 !important;
}
button.secondary:hover {
    border-color: #C5A059 !important;
    color: #E7C96F !important;
}
.chip-btn {
    font-size: 12px !important;
    padding: 6px 10px !important;
    border-radius: 20px !important;
}

/* Tabs & Markdown Visibility */
.tab-nav button {
    color: #A1A1AA !important;
    font-weight: 600 !important;
    border-bottom: 2px solid transparent !important;
}
.tab-nav button.selected {
    color: #E7C96F !important;
    border-bottom: 2px solid #D4AF37 !important;
    background: rgba(212, 175, 55, 0.08) !important;
}
.prose, .prose *, .markdown-text, .markdown-text * {
    color: #E4E4E7 !important;
}
.prose strong, .prose h3, .prose h4 {
    color: #F5E6B8 !important;
}
.prose code {
    background: #1C1F28 !important;
    color: #E7C96F !important;
    border: 1px solid #2E3240;
    padding: 2px 5px;
    border-radius: 4px;
}
table {
    color: #E4E4E7 !important;
}
"""


def _count_qlora_samples() -> int:
    if not os.path.exists(QLORA_DATASET_PATH):
        return 0
    with open(QLORA_DATASET_PATH, "r", encoding="utf-8") as fh:
        return sum(1 for _ in fh)


def _render_kpi_cards(result: dict | None = None) -> str:
    if not result:
        return """
        <div class="kpi-grid">
            <div class="kpi-card highlight">
                <div class="kpi-label">Verified Recoverable Savings</div>
                <div class="kpi-value">₹0.00</div>
                <div class="kpi-meta">Zero-Math Sandbox ready &bull; Run audit to calculate</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Weighted Ensemble Risk</div>
                <div class="kpi-value">STANDBY</div>
                <div class="kpi-meta">Gemini 3.1 Flash-Lite + OpenRouter + ML Specialist</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Hybrid RAG + Judge Eval</div>
                <div class="kpi-value">MRR / nDCG</div>
                <div class="kpi-meta">gemini-embedding-001 + TF-IDF RRF + Faithfulness</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Cloud Sandbox &amp; MCP Status</div>
                <div class="kpi-value">ONLINE</div>
                <div class="kpi-meta">Sandcovery &bull; BoxLite Cloud &bull; Wellknown &bull; Pushover</div>
            </div>
        </div>
        """

    scanned = result["scanned"]
    rag = result["rag"]
    judge = result["judge_eval"]
    bench = result["benchmark"]
    smath = result["sandbox_math"]
    tele = smath["sandbox_telemetry"]
    wk = result["wellknown"]

    savings = smath["net_recoverable_savings_inr"]
    billed = smath["total_billed_payable"]
    verified = smath["verified_contract_payable"]
    base_ov = smath["base_overcharge_inr"]
    gst_ov = smath["gst_variance_inr"]

    ref_id = html.escape(str(scanned.get("reference_id", "DOC")))
    vendor = html.escape(str(scanned.get("vendor", "Vendor")))
    conf_label = html.escape(str(bench.get("confidence_label", "VERIFIED")))
    sb_id = html.escape(str(tele.get("sandbox_id", "isolated")))
    sb_ms = tele.get("sandbox_latency_ms", 0)
    push_st = html.escape(str(result.get("pushover_status", "")))
    wk_st = html.escape(str(wk.get("status", "Wellknown Ready")))

    return f"""
    <div class="kpi-grid">
        <div class="kpi-card highlight">
            <div class="kpi-label">Recoverable Savings &bull; {ref_id}</div>
            <div class="kpi-value">₹{savings:,.2f}</div>
            <div class="kpi-meta">Billed ₹{billed:,.0f} vs Contract ₹{verified:,.0f}<br/>Base ₹{base_ov:,.2f} + GST ₹{gst_ov:,.2f}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Weighted Ensemble Risk</div>
            <div class="kpi-value">{bench['ensemble_risk_score']} / 100</div>
            <div class="kpi-meta">{conf_label}<br/>{vendor}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Hybrid RAG + Judge Score</div>
            <div class="kpi-value">MRR {rag['mrr']:.2f} &bull; {judge['faithfulness']:.2f}</div>
            <div class="kpi-meta">nDCG@3: {rag['ndcg']:.2f} &bull; Top Sim: {rag['top_similarity']:.2f}<br/>Completeness: {judge['completeness']:.2f}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Cloud Execution &amp; Alerts</div>
            <div class="kpi-value" style="font-size:18px; padding-top:4px;">{sb_id[:18]}...</div>
            <div class="kpi-meta">Sandbox {sb_ms}ms &bull; {wk_st[:28]}<br/>{push_st[:48]}</div>
        </div>
    </div>
    """


def build_supplyguard_app() -> tuple[gr.Blocks, gr.themes.Base, str]:
    orchestrator = SupplyGuardOrchestrator()
    advisor = SupplyGuardAdvisorChatbot()
    parser = MultimodalDocumentParser()

    theme = gr.themes.Base(
        primary_hue="amber",
        neutral_hue="zinc",
        font=[gr.themes.GoogleFont("Inter"), "Arial", "sans-serif"],
    ).set(
        body_background_fill="#090A0D",
        body_text_color="#E4E4E7",
        block_background_fill="#12141A",
        block_border_color="#262933",
        input_background_fill="#0D0F14",
        button_primary_background_fill="#D4AF37",
        button_primary_text_color="#090A0D",
    )

    with gr.Blocks(
        title="SupplyGuard — Autonomous MSME Procurement Watchdog",
        fill_width=True,
    ) as demo:
        audit_state = gr.State(value=None)

        # TOP EXECUTIVE COMMAND BAR
        gr.HTML(
            """
            <div class="sg-header">
                <div>
                    <h1 class="sg-title">SUPPLY<span>GUARD</span> // PROCUREMENT COMMAND CENTER</h1>
                    <p class="sg-subtitle">Autonomous MSME Invoice, GST &amp; Contract Watchdog &bull; Multimodal Vision OCR &bull; Hybrid Evaluated RAG &bull; Multi-Model Consensus &bull; Cloud Zero-Math Sandboxes</p>
                </div>
                <div class="sg-badges">
                    <span class="sg-badge">AGENT STACK 48</span>
                    <span class="sg-badge">SANDCOVERY + BOXLITE</span>
                    <span class="sg-badge">WELLKNOWN MCP + A2A</span>
                    <span class="sg-badge">HUMAN+AI TRUST GATE</span>
                </div>
            </div>
            """
        )

        # LIVE 4-CARD EXECUTIVE KPI STRIP
        kpi_cards_html = gr.HTML(value=_render_kpi_cards(None))

        # MAIN 2-COLUMN WORKSPACE
        with gr.Row(equal_height=False):
            # LEFT WORKSPACE (60%): Document Intake + Consensus Findings + Human Trust Gate
            with gr.Column(scale=7, elem_classes=["panel-box"]):
                gr.HTML('<div class="sg-section-label">01 // Multimodal Document Ingestion &amp; Audit Control</div>')

                with gr.Row():
                    case_selector = gr.Dropdown(
                        choices=list(SAMPLE_AUDIT_CASES.keys()),
                        value=list(SAMPLE_AUDIT_CASES.keys())[0],
                        label="Sample MSME Audit Scenarios",
                        scale=3,
                    )
                    upload_file = gr.File(
                        label="Upload Invoice PDF / Photo / TXT (Gemini Vision OCR)",
                        file_types=[".pdf", ".png", ".jpg", ".jpeg", ".webp", ".txt"],
                        type="filepath",
                        scale=2,
                        height=95,
                    )

                ocr_status_md = gr.Markdown("")
                doc_input = gr.Textbox(
                    value=SAMPLE_AUDIT_CASES[list(SAMPLE_AUDIT_CASES.keys())[0]]["document_text"],
                    lines=9,
                    label="Active Supplier Document (Editable for Live Stress-Testing)",
                )

                with gr.Row():
                    notify_chk = gr.Checkbox(
                        value=True,
                        label="Pushover Mobile Alert on Anomaly",
                        scale=2,
                    )
                    run_audit_btn = gr.Button(
                        "RUN 7-STAGE AUTONOMOUS AUDIT",
                        variant="primary",
                        scale=3,
                    )

                gr.HTML('<div class="sg-section-label" style="margin-top:16px;">02 // Dual-Model Consensus &amp; Conflict Escalation Matrix</div>')
                flags_table = gr.Dataframe(
                    headers=[
                        "Consensus Status",
                        "Category",
                        "Issue",
                        "Severity",
                        "Clause Ref",
                        "Gemini Evidence",
                        "OpenRouter Evidence",
                    ],
                    datatype=["str", "str", "str", "str", "str", "str", "str"],
                    interactive=False,
                    wrap=True,
                )

                gr.HTML('<div class="sg-section-label" style="margin-top:16px;">03 // Human+AI Sign-Off &amp; QLoRA Feedback Gate</div>')
                reviewer_note_input = gr.Textbox(
                    placeholder="Enter sign-off note (persisted to SQLite Ledger & exported to QLoRA training JSONL)...",
                    label="Human Decision Note",
                )
                with gr.Row():
                    approve_btn = gr.Button("APPROVE FLAGS & HOLD INVOICE", variant="primary")
                    reject_btn = gr.Button("REJECT FLAGS & CLEAR PAYMENT", variant="secondary")
                    escalate_btn = gr.Button("ESCALATE TO LEGAL DISPUTE", variant="secondary")
                decision_status_md = gr.Markdown("")

            # RIGHT WORKSPACE (40%): Tool-Calling Chatbot + Technical Proof Tabs
            with gr.Column(scale=5, elem_classes=["panel-box"]):
                with gr.Tabs():
                    with gr.TabItem("Advisor Chatbot (Tools)"):
                        gr.Markdown(
                            "**Gemini Function Calling Active:** `lookup_contract_clause` &bull; `run_sandbox_what_if_math` &bull; `draft_vendor_dispute_notice` &bull; `send_urgent_pushover_alert`"
                        )
                        chatbot = gr.Chatbot(
                            value=[
                                {
                                    "role": "assistant",
                                    "content": (
                                        "**SupplyGuard Advisor online.** Run an audit on the left, then click a quick action below or ask any question—"
                                        "I invoke live Python sandbox tools, check Master Supply Agreements, and draft formal dispute notices."
                                    ),
                                }
                            ],
                            height=440,
                        )
                        with gr.Row():
                            q_dispute_btn = gr.Button("Draft Dispute Notice", size="sm", elem_classes=["chip-btn"])
                            q_math_btn = gr.Button("Verify Box Overcharge", size="sm", elem_classes=["chip-btn"])
                            q_conflict_btn = gr.Button("Explain GST & Clauses", size="sm", elem_classes=["chip-btn"])

                        chat_input = gr.Textbox(
                            placeholder="Ask: 'What if qty was 2,000 boxes at ₹49.50?' or 'Send an urgent Pushover alert'...",
                            label="Message SupplyGuard Advisor",
                        )
                        with gr.Row():
                            send_chat_btn = gr.Button("SEND MESSAGE", variant="primary", scale=3)
                            clear_chat_btn = gr.Button("CLEAR", variant="secondary", scale=1)

                    with gr.TabItem("Sandbox Math & RAG Eval"):
                        rag_eval_md = gr.Markdown(
                            "*Run an audit to inspect Hybrid Dense+Sparse RAG scores (MRR, nDCG), LLM-as-a-Judge faithfulness, and Cloud Sandbox telemetry.*"
                        )
                        math_breakdown_table = gr.Dataframe(
                            headers=[
                                "Line Item",
                                "Qty",
                                "Billed (₹)",
                                "Contract (₹)",
                                "Base Var (₹)",
                                "GST Var (₹)",
                                "Savings (₹)",
                            ],
                            interactive=False,
                        )
                        sandbox_code_box = gr.Code(
                            label="Executed Cloud Sandbox Reconciliation Script (Zero LLM Math)",
                            language="python",
                            lines=13,
                        )

                    with gr.TabItem("Ensemble & QLoRA Loop"):
                        gr.Markdown("#### Multi-Signal Model Comparison")
                        benchmark_table = gr.Dataframe(
                            headers=["Model / Signal", "Risk Score", "Findings / Variance", "Weight"],
                            interactive=False,
                        )
                        qlora_status_md = gr.Markdown(
                            f"#### Continuous Learning: 4-Bit NF4 QLoRA Pipeline\n"
                            f"- **Curated Human-Verified Dataset:** `{QLORA_DATASET_PATH}` (**{_count_qlora_samples()}** verified sample(s))\n"
                            f"- Every **Approve / Reject / Escalate** click exports a structured instruction-tuning record for `training/qlora_pipeline.py`."
                        )
                        gr.Code(
                            value=json.dumps(get_qlora_config_summary(), indent=2),
                            label="QLoRA 4-Bit NF4 Adapter Config",
                            language="json",
                            lines=11,
                        )

                    with gr.TabItem("7-Stage Trace & Ledger"):
                        gr.Markdown("#### Live Pipeline Telemetry")
                        trace_table = gr.Dataframe(
                            headers=["Stage", "Output / Telemetry", "Latency"],
                            interactive=False,
                        )
                        gr.Markdown("#### Persistent Human Sign-Off Ledger (SQLite)")
                        ledger_table = gr.Dataframe(
                            value=fetch_recent_decisions(),
                            headers=["Timestamp", "Ref ID", "Vendor", "Savings (₹)", "Decision", "Note"],
                            interactive=False,
                        )
                        gr.Markdown("#### Indexed Master Supply Agreements")
                        kb_rows = [
                            [d["doc_id"], d["vendor"], d["category"], d["title"]]
                            for d in CONTRACT_KNOWLEDGE_BASE
                        ]
                        gr.Dataframe(
                            value=kb_rows,
                            headers=["Doc ID", "Vendor", "Category", "Agreement Title"],
                            interactive=False,
                        )

        # EVENT HANDLERS
        def on_case_change(case_name: str):
            return SAMPLE_AUDIT_CASES[case_name]["document_text"], ""

        case_selector.change(
            fn=on_case_change,
            inputs=[case_selector],
            outputs=[doc_input, ocr_status_md],
        )

        def on_file_upload(file_path: str | None):
            if not file_path:
                return gr.update(), ""
            try:
                extracted, mode = parser.extract_text_from_file(file_path)
                return extracted, f"**Multimodal Extraction Active:** `{mode}`"
            except Exception as exc:
                return gr.update(), f"**Extraction Error:** {exc}"

        upload_file.change(
            fn=on_file_upload,
            inputs=[upload_file],
            outputs=[doc_input, ocr_status_md],
        )

        def on_run_audit(case_name: str, doc_text: str, notify: bool):
            preset = SAMPLE_AUDIT_CASES.get(case_name)
            use_preset = preset and doc_text.strip() == preset["document_text"].strip()

            result = orchestrator.run_full_audit(
                document_text=doc_text,
                expected_doc_ids=preset["expected_doc_ids"] if use_preset else None,
                preset_items=preset["ground_truth_items"] if use_preset else None,
                preset_meta=preset if use_preset else None,
                auto_notify_pushover=notify,
            )

            scanned = result["scanned"]
            rag = result["rag"]
            judge = result["judge_eval"]
            bench = result["benchmark"]
            smath = result["sandbox_math"]
            tele = smath["sandbox_telemetry"]
            wk = result["wellknown"]

            kpi_html = _render_kpi_cards(result)

            flag_rows = [
                [
                    f["consensus"],
                    f["category"],
                    f["title"],
                    f["severity"],
                    f["clause_ref"],
                    f["gemini_note"],
                    f["openrouter_note"],
                ]
                for f in result["consensus_flags"]
            ]

            retrieved_lines = "\n".join(
                f"- **Rank #{d['rank']} `{d['doc_id']}`** (dense={d['dense_sim']}, sparse={d['sparse_sim']}): {d['title']}"
                for d in rag["retrieved_docs"]
            )
            rag_md = (
                f"#### Quantitative RAG &amp; LLM-as-a-Judge Evaluation\n"
                f"- **Retrieval Engine:** `{rag['retrieval_mode']}`\n"
                f"- **MRR:** `{rag['mrr']}` | **nDCG@3:** `{rag['ndcg']}` | **Faithfulness:** `{judge['faithfulness']}` | **Completeness:** `{judge['completeness']}`\n"
                f"- **Judge Verdict:** *{judge['verdict']}*\n"
                f"- **Primary Sandbox:** `{tele['primary_sandbox']}`\n"
                f"- **BoxLite Cloud:** `{tele['workspace_cloud']}`\n"
                f"- **Wellknown Discovery:** `{wk['status']}` (`{', '.join(wk['discovered_tools'])}`)\n\n"
                f"#### Top Retrieved Clauses\n{retrieved_lines}"
            )

            math_rows = [
                [
                    b["item"],
                    b["qty"],
                    b["billed_unit"],
                    b["contract_unit"],
                    b["base_overcharge"],
                    b["gst_overcharge"],
                    b["total_line_variance"],
                ]
                for b in smath["line_breakdown"]
            ]

            savings = smath["net_recoverable_savings_inr"]
            auto_chat = [
                {
                    "role": "assistant",
                    "content": (
                        f"Audit complete for **{scanned['reference_id']}** ({scanned['vendor']}). "
                        f"Weighted Ensemble Risk: **{bench['ensemble_risk_score']}/100** &bull; "
                        f"Verified Recoverable Savings: **₹{savings:,.2f}** across **{len(flag_rows)}** flagged item(s). "
                        f"Click a quick action below or ask me to verify any clause or math scenario."
                    ),
                }
            ]

            return (
                result,
                kpi_html,
                flag_rows,
                rag_md,
                math_rows,
                tele["generated_script"],
                bench["benchmark_rows"],
                result["trace_log"],
                auto_chat,
                "",
            )

        run_audit_btn.click(
            fn=on_run_audit,
            inputs=[case_selector, doc_input, notify_chk],
            outputs=[
                audit_state,
                kpi_cards_html,
                flags_table,
                rag_eval_md,
                math_breakdown_table,
                sandbox_code_box,
                benchmark_table,
                trace_table,
                chatbot,
                decision_status_md,
            ],
        )

        def on_human_decision(decision_label: str, state: dict | None, note: str):
            if not state:
                return (
                    "Run an audit first before recording a human decision.",
                    fetch_recent_decisions(),
                    gr.update(),
                )
            scanned = state["scanned"]
            savings = state["sandbox_math"]["net_recoverable_savings_inr"]
            log_human_decision(
                reference_id=scanned["reference_id"],
                vendor=scanned["vendor"],
                savings_inr=savings,
                decision=decision_label,
                reviewer_note=note.strip(),
            )
            qlora_info = append_qlora_training_example(state, decision_label, note.strip())
            push_note = send_pushover_alert(
                title=f"SupplyGuard Sign-Off: {scanned['reference_id']}",
                message=f"Human Decision: {decision_label} | Verified Variance: ₹{savings:,.2f}",
            )
            msg = (
                f"**Recorded Decision:** `{decision_label}` for **{scanned['reference_id']}** "
                f"(₹{savings:,.2f}) &bull; Exported to QLoRA Dataset (`{qlora_info['total_samples']}` total examples) "
                f"&bull; *{push_note}*"
            )
            qlora_md = (
                f"#### Continuous Learning: 4-Bit NF4 QLoRA Pipeline\n"
                f"- **Curated Human-Verified Dataset:** `{QLORA_DATASET_PATH}` (**{qlora_info['total_samples']}** verified sample(s))\n"
                f"- Every **Approve / Reject / Escalate** click exports a structured instruction-tuning record for `training/qlora_pipeline.py`."
            )
            return msg, fetch_recent_decisions(), qlora_md

        approve_btn.click(
            fn=lambda st, nt: on_human_decision("APPROVED — Hold & Issue Debit Note", st, nt),
            inputs=[audit_state, reviewer_note_input],
            outputs=[decision_status_md, ledger_table, qlora_status_md],
        )
        reject_btn.click(
            fn=lambda st, nt: on_human_decision("REJECTED FLAGS — Cleared for Payment", st, nt),
            inputs=[audit_state, reviewer_note_input],
            outputs=[decision_status_md, ledger_table, qlora_status_md],
        )
        escalate_btn.click(
            fn=lambda st, nt: on_human_decision("ESCALATED — Legal & Vendor Dispute", st, nt),
            inputs=[audit_state, reviewer_note_input],
            outputs=[decision_status_md, ledger_table, qlora_status_md],
        )

        def on_chat_submit(user_msg: str, history: list[dict], state: dict | None):
            if not user_msg or not user_msg.strip():
                return "", history
            history = list(history or [])
            history.append({"role": "user", "content": user_msg})
            answer = advisor.reply(user_msg, history, state)
            history.append({"role": "assistant", "content": answer})
            return "", history

        send_chat_btn.click(
            fn=on_chat_submit,
            inputs=[chat_input, chatbot, audit_state],
            outputs=[chat_input, chatbot],
        )
        chat_input.submit(
            fn=on_chat_submit,
            inputs=[chat_input, chatbot, audit_state],
            outputs=[chat_input, chatbot],
        )
        q_dispute_btn.click(
            fn=lambda h, st: on_chat_submit(
                "Draft a formal vendor dispute notice and debit note citing the exact ₹ overcharge and MSA clauses for this document.",
                h,
                st,
            ),
            inputs=[chatbot, audit_state],
            outputs=[chat_input, chatbot],
        )
        q_math_btn.click(
            fn=lambda h, st: on_chat_submit(
                "Use your sandbox math tool to verify the exact overcharge if Apex bills 1,200 boxes at ₹49.50 instead of the contracted ₹42.00 at 18% GST.",
                h,
                st,
            ),
            inputs=[chatbot, audit_state],
            outputs=[chat_input, chatbot],
        )
        q_conflict_btn.click(
            fn=lambda h, st: on_chat_submit(
                "Explain every GST slab error, prohibited surcharge, and hidden contract clause found in this audit, including where Gemini and OpenRouter agreed or disagreed.",
                h,
                st,
            ),
            inputs=[chatbot, audit_state],
            outputs=[chat_input, chatbot],
        )
        clear_chat_btn.click(
            fn=lambda: [],
            outputs=[chatbot],
        )

    return demo, theme, CUSTOM_CSS