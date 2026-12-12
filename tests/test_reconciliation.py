import json
import subprocess
import sys
import unittest
from sandbox.cloud_executor import FIXED_DECIMAL_RECONCILIATION_SCRIPT


def run_reconcile(payload: dict) -> dict:
    proc = subprocess.run(
        [sys.executable, "-c", FIXED_DECIMAL_RECONCILIATION_SCRIPT],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(proc.stdout.strip())


class TestDecimalReconciliation(unittest.TestCase):
    def test_apex_overcharge_and_gst_slab_error(self):
        res = run_reconcile(
            {
                "supply_type": "INTRA_STATE",
                "stated_grand_total": 111704.00,
                "line_items": [
                    {"name": "5-Ply Box", "qty": 1200, "billed_unit": 49.50, "contract_unit": 42.00, "billed_gst_pct": 18, "contract_gst_pct": 18},
                    {"name": "BOPP Tape", "qty": 300, "billed_unit": 34.00, "contract_unit": 34.00, "billed_gst_pct": 28, "contract_gst_pct": 18},
                    {"name": "Stretch Film", "qty": 60, "billed_unit": 345.00, "contract_unit": 310.00, "billed_gst_pct": 18, "contract_gst_pct": 18},
                    {"name": "Fuel Surcharge", "qty": 1, "billed_unit": 3500.00, "contract_unit": 0.00, "billed_gst_pct": 18, "contract_gst_pct": 18},
                ],
            }
        )
        self.assertFalse(res["extraction_mismatch"])
        self.assertEqual(res["total_billed_payable"], 111704.00)
        self.assertEqual(res["verified_contract_payable"], 93456.00)
        self.assertEqual(res["base_overcharge_inr"], 14600.00)
        self.assertEqual(res["gst_variance_inr"], 3648.00)
        self.assertEqual(res["net_recoverable_savings_inr"], 18248.00)

    def test_extraction_mismatch_detection(self):
        # Invoice claims ₹99,000.00 printed total, but extracted lines sum to ₹1,11,704.00
        res = run_reconcile(
            {
                "supply_type": "INTER_STATE",
                "stated_grand_total": 99000.00,
                "line_items": [
                    {"name": "5-Ply Box", "qty": 1200, "billed_unit": 49.50, "contract_unit": 42.00, "billed_gst_pct": 18, "contract_gst_pct": 18},
                ],
            }
        )
        self.assertTrue(res["extraction_mismatch"])
        self.assertEqual(res["extraction_delta_inr"], 28908.00)
        self.assertIn("IGST", res["line_breakdown"][0]["tax_split"])

    def test_clean_invoice_zero_variance(self):
        res = run_reconcile(
            {
                "supply_type": "INTRA_STATE",
                "stated_grand_total": 81420.00,
                "line_items": [
                    {"name": "SS304 Bolt", "qty": 2000, "billed_unit": 18.50, "contract_unit": 18.50, "billed_gst_pct": 18, "contract_gst_pct": 18},
                    {"name": "CNC Bush", "qty": 500, "billed_unit": 64.00, "contract_unit": 64.00, "billed_gst_pct": 18, "contract_gst_pct": 18},
                ],
            }
        )
        self.assertFalse(res["extraction_mismatch"])
        self.assertEqual(res["net_recoverable_savings_inr"], 0.00)


if __name__ == "__main__":
    unittest.main()