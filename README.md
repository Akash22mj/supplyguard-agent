> **Live Application:** [SupplyGuard Live on Hugging Face Spaces](https://huggingface.co/spaces/Akashmj22122002/supplyguard-agent)  
> **Watch the 3-Minute End-to-End Demo Video:** [SupplyGuard — Autonomous MSME Procurement Watchdog (Google Drive)](https://drive.google.com/file/d/1GDd1ASobtSRWAEEGKrfCcEN4uaxWWcIl/view?usp=sharing)  
> **Source Repository:** [github.com/Akash22mj/supplyguard-agent](https://github.com/Akash22mj/supplyguard-agent)

# SupplyGuard — Autonomous Audit, Human Decision: MSME Procurement & GST Watchdog

**SupplyGuard** is a hardened multi-agent procurement and contract compliance system built for **Agent Stack 48**. Following the principle of **autonomous audit, human decision**, it inspects supplier invoices, freight bills, and SaaS renewal addendums against Master Supply Agreements (MSAs) and Indian GST HSN/SAC rules—combining **Multimodal Vision OCR**, **Hybrid Dense+Sparse RAG**, **Fixed `Decimal` Cloud Sandbox Reconciliation**, **Dual-Model Consensus with Code-Enforced Risk Floors**, and a **Tamper-Evident SHA-256 Hash-Chained Human+AI Trust Gate**.

---

## System Architecture

```mermaid
flowchart TD
    A[Supplier PDF / Image / Text Invoice] --> B[Stage 1: Multimodal Vision OCR & Magic-Byte Guard]
    B --> C[Stage 2: Hybrid RAG<br/>gemini-embedding-001 + TF-IDF RRF]
    C --> D[Stage 3: Tag-Escaped Pydantic Scanner]
    D --> E[Stage 4: Secondary ML Signal<br/>Synthetic Historical PO Baseline]
    D --> F[Stage 5: Fixed Decimal Sandbox<br/>Sandcovery Execution + BoxLite Telemetry]
    F --> G[GSTIN State Derivation & Total Cross-Check]
    C & E & G --> H[Stage 6: Dual-Model Independent Audit<br/>Gemini 3.1 Flash-Lite + OpenRouter]
    H --> I[Code-Enforced Risk Floor & LLM-Estimated Faithfulness]
    I --> J[Stage 7: Wellknown MCP Discovery & Trust Gate Prep]
    J --> K{Backend-Enforced Human Trust Gate}
    K -->|Approve / Reject / Escalate| L[(Canonical SHA-256 Hash-Chained SQLite Ledger)]
    K -->|Approved Hold| M[Pushover Mobile Alert]
    K -->|Verified Export| N[msme_audit_feedback.jsonl]
