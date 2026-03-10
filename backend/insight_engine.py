"""
Insight Engine Module
Generates natural-language AI insights from statistical analysis results.
Rule-based intelligence that simulates AI analyst commentary.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List


class InsightEngine:
    """
    Converts raw analysis results into actionable natural language insights.
    Applies domain-aware heuristics to generate business-relevant observations.
    """

    def generate(self, df: pd.DataFrame, analysis: Dict[str, Any], filename: str) -> Dict[str, Any]:
        """
        Main entry point. Returns structured insights and recommendations.

        Args:
            df: The (cleaned) DataFrame
            analysis: Output from AnalysisEngine.full_eda()
            filename: Original filename for context

        Returns:
            Dict with insights, recommendations, kpis, and data_health
        """
        insights = []
        recommendations = []
        kpis = {}

        summary = analysis.get("summary", {})
        statistics = analysis.get("statistics", {})
        correlations = analysis.get("correlations", {})
        outliers = analysis.get("outliers", {})
        anomalies = analysis.get("anomalies", {})
        col_types = analysis.get("column_types", {})

        numeric_cols = col_types.get("numeric", [])
        categorical_cols = col_types.get("categorical", [])

        # ── Dataset Overview ────────────────────────────────────────────────
        insights.append(
            f"📊 Dataset contains {summary.get('total_rows', 0):,} records across "
            f"{summary.get('total_columns', 0)} features "
            f"({len(numeric_cols)} numeric, {len(categorical_cols)} categorical)."
        )

        # ── Missing Data ────────────────────────────────────────────────────
        total_missing = summary.get("total_missing", 0)
        total_cells = max(1, summary.get("total_rows", 1) * summary.get("total_columns", 1))
        missing_pct = total_missing / total_cells * 100

        if total_missing == 0:
            insights.append("✅ No missing values detected — dataset is complete.")
        elif missing_pct < 5:
            insights.append(f"⚠️ Minor missing data: {total_missing:,} cells ({missing_pct:.1f}%) — imputation applied.")
        else:
            insights.append(
                f"🚨 Significant missing data: {total_missing:,} cells ({missing_pct:.1f}%) missing. "
                f"Review data collection processes."
            )
            recommendations.append("Consider improving data collection pipelines to reduce missing values below 5%.")

        # ── Duplicates ──────────────────────────────────────────────────────
        dupes = summary.get("duplicate_rows", 0)
        if dupes > 0:
            dupe_pct = dupes / max(1, summary.get("total_rows", 1)) * 100
            insights.append(f"♻️ {dupes:,} duplicate rows found ({dupe_pct:.1f}%) — removed during cleaning.")
            recommendations.append("Investigate data pipeline for sources of record duplication.")

        # ── Statistical highlights ──────────────────────────────────────────
        high_variance_cols = []
        skewed_cols = []

        for col, stat in statistics.items():
            mean = stat.get("mean", 0) or 0
            std = stat.get("std", 0) or 0
            skew = stat.get("skewness", 0) or 0
            cv = (std / abs(mean) * 100) if mean != 0 else 0

            if cv > 100:
                high_variance_cols.append((col, round(cv, 1)))
            if abs(skew) > 1:
                skewed_cols.append((col, round(skew, 2)))

            # KPIs for high-value columns
            kpis[col] = {
                "mean": stat.get("mean"),
                "max": stat.get("max"),
                "min": stat.get("min"),
                "range": stat.get("range"),
            }

        if high_variance_cols:
            cols_str = ", ".join(f"{c} (CV={v}%)" for c, v in high_variance_cols[:3])
            insights.append(f"📈 High variability detected in: {cols_str}. These features show significant spread.")
            recommendations.append(f"Consider feature scaling or log-transforming highly variable columns.")

        if skewed_cols:
            cols_str = ", ".join(f"{c} (skew={s})" for c, s in skewed_cols[:3])
            insights.append(f"↗️ Skewed distributions found in: {cols_str}. May benefit from transformation.")

        # ── Correlations ────────────────────────────────────────────────────
        strong_pairs = correlations.get("strong_pairs", [])
        if strong_pairs:
            top = strong_pairs[0]
            insights.append(
                f"🔗 Strongest correlation: {top['col1']} ↔ {top['col2']} "
                f"(r={top['correlation']}, {top['strength']} {top['direction']})."
            )
            if len(strong_pairs) > 1:
                insights.append(
                    f"💡 {len(strong_pairs)} significant correlations detected — "
                    f"potential for feature reduction or multicollinearity in models."
                )
            if any(abs(p["correlation"]) > 0.9 for p in strong_pairs):
                recommendations.append(
                    "Highly correlated features detected (r > 0.9). "
                    "Consider removing redundant features before training ML models."
                )
        elif len(numeric_cols) >= 2:
            insights.append("📊 No strong correlations found between numeric features — variables appear independent.")

        # ── Outliers ────────────────────────────────────────────────────────
        outlier_by_col = outliers.get("by_column", {})
        severe_outlier_cols = [
            col for col, info in outlier_by_col.items()
            if info.get("severity") == "high"
        ]
        if severe_outlier_cols:
            insights.append(
                f"🚨 High outlier density in: {', '.join(severe_outlier_cols[:3])}. "
                f"These may represent data errors or genuinely extreme events."
            )
            recommendations.append(
                "Investigate high-outlier columns. Decide whether to cap, remove, or preserve them based on domain context."
            )

        # ── Anomaly Detection ───────────────────────────────────────────────
        anomaly_count = anomalies.get("anomaly_count", 0)
        anomaly_pct = anomalies.get("anomaly_pct", 0)
        if anomaly_count > 0:
            insights.append(
                f"🤖 Isolation Forest detected {anomaly_count:,} multivariate anomalies "
                f"({anomaly_pct:.1f}% of records) — potential fraudulent, erroneous, or unusual events."
            )
            recommendations.append(
                "Review anomalous records manually. They may represent fraud, sensor errors, or rare but valid edge cases."
            )
        else:
            insights.append("✅ No significant multivariate anomalies detected by Isolation Forest.")

        # ── Categorical Insights ─────────────────────────────────────────────
        distributions = analysis.get("distributions", {})
        cat_dist = distributions.get("categorical", {})
        for col, info in cat_dist.items():
            unique = info.get("unique_values", 0)
            top = info.get("top_value")
            top_pct = info.get("top_count", 0) / max(1, summary.get("total_rows", 1)) * 100
            if top_pct > 50:
                insights.append(
                    f"📌 '{col}' is dominated by '{top}' ({top_pct:.1f}% of records). "
                    f"Consider whether this imbalance affects analysis."
                )
            if unique > 100:
                insights.append(
                    f"🔢 '{col}' has {unique:,} unique values — may need encoding or grouping for ML use."
                )

        # ── Time Series ──────────────────────────────────────────────────────
        datetime_cols = col_types.get("datetime", [])
        if datetime_cols:
            insights.append(
                f"📅 Temporal data detected in '{datetime_cols[0]}' — "
                f"time-series trend analysis and seasonality detection available."
            )
            recommendations.append(
                "Run time-series decomposition to detect trends, seasonality, and cyclical patterns."
            )

        # ── Final Recommendations ────────────────────────────────────────────
        if not recommendations:
            recommendations.append("Dataset appears high-quality. Proceed with modeling or deeper feature engineering.")
        recommendations.append(
            "Consider using this dataset as a benchmark for training predictive ML models."
        )

        return {
            "insights": insights,
            "recommendations": recommendations,
            "kpis": kpis,
            "total_insights": len(insights),
            "data_health": _compute_health(missing_pct, dupes, severe_outlier_cols, anomaly_pct),
        }


def _compute_health(missing_pct, dupes, severe_outlier_cols, anomaly_pct) -> Dict:
    """Compute an overall data health score."""
    score = 100
    score -= min(30, missing_pct * 2)
    score -= min(15, min(dupes, 100))
    score -= len(severe_outlier_cols) * 5
    score -= min(15, anomaly_pct * 1.5)
    score = max(0, int(score))

    label = "Excellent" if score >= 85 else "Good" if score >= 70 else "Fair" if score >= 50 else "Poor"
    color = "#00ff88" if score >= 85 else "#ffd700" if score >= 70 else "#ff9900" if score >= 50 else "#ff4444"

    return {"score": score, "label": label, "color": color}
