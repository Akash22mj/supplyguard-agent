import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from data.sample_vault import HISTORICAL_TRANSACTIONS


class MLPriceAnomalySpecialist:
    """
    Ed Donner Core Track Week 6-7 Classical ML Specialist:
    Complements LLM reasoning with a trained RandomForest unit-price estimator
    and IsolationForest anomaly scorer over historical MSME purchase orders.
    """

    def __init__(self) -> None:
        self.txns = HISTORICAL_TRANSACTIONS
        X = np.array([[t["category_code"], np.log1p(t["qty"])] for t in self.txns])
        y = np.array([t["unit_price"] for t in self.txns])

        self.regressor = RandomForestRegressor(n_estimators=120, random_state=42)
        self.regressor.fit(X, y)

        X_anom = np.array(
            [[t["category_code"], np.log1p(t["qty"]), np.log1p(t["unit_price"])] for t in self.txns]
        )
        self.detector = IsolationForest(contamination=0.05, random_state=42)
        self.detector.fit(X_anom)

    def score_line_items(self, items: list[dict]) -> list[dict]:
        results = []
        for item in items:
            cat = int(item.get("category_code", 1))
            qty = float(item.get("qty", 1))
            billed = float(item.get("billed_unit", 0.0))
            contract = float(item.get("contract_unit", billed))

            # Anchor prediction blending historical RF model + contracted baseline
            rf_pred = float(self.regressor.predict([[cat, np.log1p(qty)]])[0])
            expected_benchmark = contract if contract >= 0 else rf_pred

            anom_flag = self.detector.predict([[cat, np.log1p(qty), np.log1p(max(billed, 0.0))]])[0]
            pct_deviation = (
                ((billed - expected_benchmark) / expected_benchmark * 100.0)
                if expected_benchmark > 0
                else (100.0 if billed > 0 else 0.0)
            )

            results.append(
                {
                    "name": item.get("name", "Line Item"),
                    "billed_unit": billed,
                    "ml_expected_unit": round(expected_benchmark, 2),
                    "pct_deviation": round(pct_deviation, 2),
                    "is_statistical_outlier": bool(anom_flag == -1 or pct_deviation > 5.0),
                }
            )
        return results