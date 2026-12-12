import os
import re
import json
import time
import hashlib
import subprocess
import sys
import tempfile
import httpx
from dotenv import load_dotenv

load_dotenv()

FIXED_DECIMAL_RECONCILIATION_SCRIPT = '''import json
import re
import sys
from decimal import Decimal, ROUND_HALF_UP

TWO_PLACES = Decimal("0.01")


def d(val) -> Decimal:
    if val is None:
        return Decimal("0")
    if isinstance(val, Decimal):
        return val
    cleaned = re.sub(r"[₹,\\s]", "", str(val).strip())
    if not cleaned:
        return Decimal("0")
    return Decimal(cleaned)


def money(val: Decimal) -> Decimal:
    return val.quantize(TWO_PLACES, rounding=ROUND_HALF_UP)


def derive_supply_type(supplier_gstin: str, buyer_gstin: str, fallback: str) -> tuple[str, str]:
    s_clean = re.sub(r"[^A-Z0-9]", "", (supplier_gstin or "").upper())
    b_clean = re.sub(r"[^A-Z0-9]", "", (buyer_gstin or "").upper())
    s_state = s_clean[:2] if len(s_clean) >= 2 and s_clean[:2].isdigit() else ""
    b_state = b_clean[:2] if len(b_clean) >= 2 and b_clean[:2].isdigit() else ""
    if s_state and b_state:
        if s_state == b_state:
            return "INTRA_STATE", f"GSTIN state {s_state} == {b_state} (CGST+SGST)"
        return "INTER_STATE", f"GSTIN state {s_state} != {b_state} (IGST)"
    fb = str(fallback or "INTRA_STATE").upper()
    return fb, f"Defaulted to {fb} (GSTIN state prefix unavailable)"


def reconcile(payload: dict) -> dict:
    items = payload.get("line_items", [])
    stated_total_raw = payload.get("stated_grand_total")
    supply_type, supply_reason = derive_supply_type(
        payload.get("supplier_gstin", ""),
        payload.get("buyer_gstin", ""),
        payload.get("supply_type", "INTRA_STATE"),
    )

    total_billed_base = Decimal("0.00")
    total_contract_base = Decimal("0.00")
    total_billed_gst = Decimal("0.00")
    total_contract_gst = Decimal("0.00")
    breakdown = []

    for it in items:
        qty = d(it.get("qty", 0))
        billed_u = d(it.get("billed_unit", 0))
        contract_u = d(it.get("contract_unit", billed_u))
        billed_gst_pct = d(it.get("billed_gst_pct", 18))
        contract_gst_pct = d(it.get("contract_gst_pct", billed_gst_pct))

        billed_base = money(qty * billed_u)
        contract_base = money(qty * contract_u)
        base_overcharge = money(billed_base - contract_base)

        billed_gst = money(billed_base * billed_gst_pct / Decimal("100"))
        contract_gst = money(contract_base * contract_gst_pct / Decimal("100"))
        gst_overcharge = money(billed_gst - contract_gst)

        if supply_type == "INTER_STATE":
            tax_split = f"IGST {billed_gst_pct}% (₹{billed_gst})"
        else:
            half_pct = billed_gst_pct / Decimal("2")
            half_amt = money(billed_gst / Decimal("2"))
            tax_split = f"CGST {half_pct}% (₹{half_amt}) + SGST {half_pct}% (₹{billed_gst - half_amt})"

        line_variance = money(base_overcharge + gst_overcharge)

        total_billed_base += billed_base
        total_contract_base += contract_base
        total_billed_gst += billed_gst
        total_contract_gst += contract_gst

        breakdown.append({
            "item": str(it.get("name", "Item")),
            "qty": float(qty),
            "billed_unit": float(money(billed_u)),
            "contract_unit": float(money(contract_u)),
            "base_overcharge": float(base_overcharge),
            "gst_overcharge": float(gst_overcharge),
            "tax_split": tax_split,
            "total_line_variance": float(line_variance),
        })

    recomputed_billed_payable = money(total_billed_base + total_billed_gst)
    verified_contract_payable = money(total_contract_base + total_contract_gst)
    base_overcharge_total = money(total_billed_base - total_contract_base)
    gst_variance_total = money(total_billed_gst - total_contract_gst)
    net_savings = money(recomputed_billed_payable - verified_contract_payable)

    extraction_mismatch = False
    extraction_delta = Decimal("0.00")
    stated_total_float = None
    if stated_total_raw is not None and str(stated_total_raw).strip() != "":
        stated_total = money(d(stated_total_raw))
        stated_total_float = float(stated_total)
        extraction_delta = money(stated_total - recomputed_billed_payable)
        if abs(extraction_delta) > Decimal("1.00"):
            extraction_mismatch = True

    return {
        "total_billed_payable": float(recomputed_billed_payable),
        "stated_grand_total": stated_total_float,
        "extraction_mismatch": extraction_mismatch,
        "extraction_delta_inr": float(extraction_delta),
        "verified_contract_payable": float(verified_contract_payable),
        "base_overcharge_inr": float(base_overcharge_total),
        "gst_variance_inr": float(gst_variance_total),
        "net_recoverable_savings_inr": float(net_savings),
        "supply_type": supply_type,
        "supply_type_reason": supply_reason,
        "line_breakdown": breakdown,
    }


if __name__ == "__main__":
    raw_in = sys.stdin.read()
    data = json.loads(raw_in)
    print(json.dumps(reconcile(data)))
'''

SCRIPT_SHA256 = hashlib.sha256(FIXED_DECIMAL_RECONCILIATION_SCRIPT.encode("utf-8")).hexdigest()


class DualSandboxExecutor:
    """
    Executes one fixed, unit-tested Python `Decimal` reconciliation script
    inside isolated sandboxes (Sandcovery Cloud + BoxLite Cloud workspace check).
    """

    def __init__(self) -> None:
        self.sandcovery_key = os.getenv("SANDCOVERY_API_KEY", "").strip()
        self.boxlite_url = os.getenv("BOXLITE_REST_URL", "https://api.boxlite.ai").rstrip("/")
        self.boxlite_key = os.getenv("BOXLITE_API_KEY", "").strip()

    def _run_in_sandcovery(self, payload_json: str) -> tuple[dict | None, dict]:
        t0 = time.perf_counter()
        if not self.sandcovery_key:
            return None, {"engine": "Local Fallback (No Sandcovery Key)", "sandbox_id": None, "latency_ms": 0}
        try:
            from sandcovery import Sandcovery

            client = Sandcovery(api_key=self.sandcovery_key)
            sb = client.sandboxes.create(slug="sandcovery/2x4:cheapest", ttl_seconds=300)
            sb_id = getattr(sb, "id", "unknown")
            try:
                cmd = (
                    "python3 - <<'EOF'\n"
                    "import json, subprocess\n"
                    f"script = {json.dumps(FIXED_DECIMAL_RECONCILIATION_SCRIPT)}\n"
                    f"payload = {json.dumps(payload_json)}\n"
                    "p = subprocess.run(['python3', '-c', script], input=payload, text=True, capture_output=True, timeout=10, check=True)\n"
                    "print(p.stdout.strip()[:32768])\n"
                    "EOF"
                )
                exec_res = client.sandboxes.exec(sb_id, cmd)
                stdout = getattr(exec_res, "stdout", "") or str(exec_res)
                elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

                for line in reversed(stdout.strip().splitlines()):
                    if line.strip().startswith("{"):
                        return json.loads(line.strip()), {
                            "engine": "Sandcovery Cloud Sandbox (Fixed Decimal)",
                            "sandbox_id": sb_id,
                            "latency_ms": elapsed_ms,
                            "is_cloud": True,
                        }
                return None, {"engine": "Local Fallback (Output Parse)", "sandbox_id": sb_id, "latency_ms": elapsed_ms}
            finally:
                try:
                    client.sandboxes.destroy(sb_id)
                except Exception:
                    pass
        except Exception as exc:
            return None, {
                "engine": f"Local Fallback ({type(exc).__name__})",
                "sandbox_id": None,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

    def _check_boxlite_cloud(self) -> dict:
        t0 = time.perf_counter()
        if not self.boxlite_key:
            return {"status": "BoxLite Key Missing", "latency_ms": 0}
        try:
            headers = {"Authorization": f"Bearer {self.boxlite_key}", "Content-Type": "application/json"}
            with httpx.Client(timeout=8.0) as client:
                resp = client.get(f"{self.boxlite_url}/v1/boxes", headers=headers)
                elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
                return {
                    "status": f"BoxLite Cloud LIVE ({self.boxlite_url} | HTTP {resp.status_code})",
                    "latency_ms": elapsed_ms,
                }
        except Exception as exc:
            return {
                "status": f"BoxLite Cloud Standby ({type(exc).__name__})",
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

    def _run_fixed_local_runner(self, payload_json: str) -> tuple[dict, float]:
        t0 = time.perf_counter()
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
            tmp.write(FIXED_DECIMAL_RECONCILIATION_SCRIPT)
            tmp_path = tmp.name
        try:
            proc = subprocess.run(
                [sys.executable, tmp_path],
                input=payload_json,
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
            out_lines = proc.stdout.strip()[:32768].splitlines()
            return json.loads(out_lines[-1]), elapsed_ms
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def execute_reconciliation(
        self,
        line_items: list[dict],
        stated_grand_total: float | str | None = None,
        supply_type: str = "INTRA_STATE",
        supplier_gstin: str = "",
        buyer_gstin: str = "33AABCS1429B1Z1",
        prefer_cloud: bool = True,
    ) -> dict:
        payload_json = json.dumps(
            {
                "line_items": line_items,
                "stated_grand_total": stated_grand_total,
                "supply_type": supply_type,
                "supplier_gstin": supplier_gstin,
                "buyer_gstin": buyer_gstin,
            }
        )
        boxlite_meta = self._check_boxlite_cloud()

        parsed, sc_meta = (
            self._run_in_sandcovery(payload_json)
            if prefer_cloud
            else (None, {"engine": "Local Fallback (Direct Mode)", "sandbox_id": None, "latency_ms": 0})
        )

        if parsed is None:
            parsed, local_ms = self._run_fixed_local_runner(payload_json)
            primary_label = f"LOCAL FALLBACK ({local_ms}ms) · {sc_meta['engine']}"
            sb_id = "local-fallback-decimal"
            latency_ms = local_ms
            execution_mode = "LOCAL_FALLBACK"
        else:
            primary_label = f"{sc_meta['engine']} [id={sc_meta['sandbox_id']} | {sc_meta['latency_ms']}ms]"
            sb_id = sc_meta["sandbox_id"]
            latency_ms = sc_meta["latency_ms"]
            execution_mode = "CLOUD_SANDBOX"

        parsed["sandbox_telemetry"] = {
            "execution_mode": execution_mode,
            "primary_sandbox": primary_label,
            "sandbox_id": sb_id,
            "script_sha256": SCRIPT_SHA256[:16],
            "script_sha256_full": SCRIPT_SHA256,
            "sandbox_latency_ms": latency_ms,
            "workspace_cloud": f"{boxlite_meta['status']} ({boxlite_meta['latency_ms']}ms)",
            "generated_script": FIXED_DECIMAL_RECONCILIATION_SCRIPT,
        }
        return parsed