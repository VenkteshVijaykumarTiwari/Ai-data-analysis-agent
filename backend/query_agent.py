"""
Query Agent Module
Natural language question interpreter and data query executor.
Parses user intent and runs appropriate analysis on the DataFrame.
"""

import re
import json
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple


class QueryAgent:
    """
    Rule-based NL query engine that maps natural language patterns
    to pandas operations and returns structured results + chart suggestions.
    """

    # Intent patterns → handler method
    INTENTS = [
        # Aggregations
        (r"\b(highest|maximum|max|most|top|largest|biggest|greatest)\b", "find_max"),
        (r"\b(lowest|minimum|min|least|smallest|bottom)\b", "find_min"),
        (r"\b(average|mean|avg)\b", "find_mean"),
        (r"\b(total|sum|summ?ation)\b", "find_sum"),
        (r"\b(count|how many|number of)\b", "find_count"),
        (r"\b(median|middle)\b", "find_median"),
        # Distribution / shape
        (r"\b(distribution|histogram|spread|range)\b", "show_distribution"),
        (r"\b(outlier|anomal|extreme|unusual)\b", "show_outliers"),
        (r"\b(skew|skewness|normal|normality)\b", "show_skewness"),
        # Relationships
        (r"\b(correlat|relationship|related|association)\b", "show_correlation"),
        (r"\b(scatter|plot|visuali[sz]e)\b", "suggest_chart"),
        # Trends
        (r"\b(trend|over time|time series|growth|change)\b", "show_trend"),
        # Grouping
        (r"\b(group|by|categor|segment|breakdown|split)\b", "group_by"),
        # Comparison
        (r"\b(compare|vs|versus|differ|between)\b", "compare_columns"),
        # Summary
        (r"\b(summary|describe|overview|profile|stat)\b", "summarize"),
        # Unique values
        (r"\b(unique|distinct|different values)\b", "show_unique"),
        # Missing
        (r"\b(missing|null|empty|na\b|nan)\b", "show_missing"),
    ]

    def answer(self, df: pd.DataFrame, question: str, filename: str) -> Dict[str, Any]:
        """
        Main entry point. Parses and answers a natural language question.

        Returns:
            Dict with answer text, data, chart_suggestion, and sql_equivalent
        """
        q_lower = question.lower().strip()

        # Detect intent
        matched_intents = []
        for pattern, handler in self.INTENTS:
            if re.search(pattern, q_lower):
                matched_intents.append(handler)

        # Extract column references
        mentioned_cols = self._extract_columns(q_lower, df.columns.tolist())

        # Route to handler(s) — use first strong match
        if matched_intents:
            handler_name = matched_intents[0]
            handler = getattr(self, f"_handle_{handler_name}", self._handle_summarize)
        else:
            handler = self._handle_summarize

        try:
            result = handler(df, q_lower, mentioned_cols)
        except Exception as e:
            result = self._fallback(df, question, str(e))

        result["question"] = question
        result["intent"] = matched_intents[:3] if matched_intents else ["summarize"]
        result["columns_referenced"] = mentioned_cols
        return result

    # ─── Column Extractor ──────────────────────────────────────────────────────

    def _extract_columns(self, text: str, columns: List[str]) -> List[str]:
        """Find column names mentioned in the query (case-insensitive)."""
        found = []
        for col in columns:
            # Match col name (with underscore variants)
            pattern = col.lower().replace("_", r"[\s_]")
            if re.search(pattern, text):
                found.append(col)
        return found

    # ─── Intent Handlers ──────────────────────────────────────────────────────

    def _handle_find_max(self, df, q, cols):
        numeric = df.select_dtypes(include=[np.number])
        target_cols = [c for c in cols if c in numeric.columns] or numeric.columns.tolist()
        results = {}
        for col in target_cols[:5]:
            idx = df[col].idxmax()
            results[col] = {
                "max_value": _safe_val(df[col].max()),
                "row_index": int(idx),
                "row_data": _row_to_dict(df.loc[idx]),
            }
        answer = f"Maximum values: " + "; ".join(f"{c}: {v['max_value']}" for c, v in results.items())
        return {"answer": answer, "data": results, "chart_suggestion": "bar", "sql_equivalent": _sql_max(target_cols)}

    def _handle_find_min(self, df, q, cols):
        numeric = df.select_dtypes(include=[np.number])
        target_cols = [c for c in cols if c in numeric.columns] or numeric.columns.tolist()
        results = {}
        for col in target_cols[:5]:
            idx = df[col].idxmin()
            results[col] = {
                "min_value": _safe_val(df[col].min()),
                "row_index": int(idx),
                "row_data": _row_to_dict(df.loc[idx]),
            }
        answer = "Minimum values: " + "; ".join(f"{c}: {v['min_value']}" for c, v in results.items())
        return {"answer": answer, "data": results, "chart_suggestion": "bar", "sql_equivalent": _sql_min(target_cols)}

    def _handle_find_mean(self, df, q, cols):
        numeric = df.select_dtypes(include=[np.number])
        target_cols = [c for c in cols if c in numeric.columns] or numeric.columns.tolist()
        results = {col: round(float(df[col].mean()), 4) for col in target_cols[:8]}
        answer = "Mean values: " + "; ".join(f"{c}: {v}" for c, v in results.items())
        return {"answer": answer, "data": results, "chart_suggestion": "bar"}

    def _handle_find_sum(self, df, q, cols):
        numeric = df.select_dtypes(include=[np.number])
        target_cols = [c for c in cols if c in numeric.columns] or numeric.columns.tolist()
        results = {col: round(float(df[col].sum()), 4) for col in target_cols[:8]}
        answer = "Sum totals: " + "; ".join(f"{c}: {v:,}" for c, v in results.items())
        return {"answer": answer, "data": results, "chart_suggestion": "bar"}

    def _handle_find_count(self, df, q, cols):
        if cols:
            results = {col: int(df[col].count()) for col in cols[:5]}
            answer = "Non-null counts: " + "; ".join(f"{c}: {v:,}" for c, v in results.items())
        else:
            results = {"total_rows": int(len(df)), "total_cols": int(len(df.columns))}
            answer = f"Dataset has {len(df):,} rows and {len(df.columns)} columns."
        return {"answer": answer, "data": results, "chart_suggestion": "bar"}

    def _handle_find_median(self, df, q, cols):
        numeric = df.select_dtypes(include=[np.number])
        target_cols = [c for c in cols if c in numeric.columns] or numeric.columns.tolist()
        results = {col: round(float(df[col].median()), 4) for col in target_cols[:8]}
        answer = "Median values: " + "; ".join(f"{c}: {v}" for c, v in results.items())
        return {"answer": answer, "data": results, "chart_suggestion": "box"}

    def _handle_show_distribution(self, df, q, cols):
        numeric = df.select_dtypes(include=[np.number])
        target_cols = [c for c in cols if c in numeric.columns] or numeric.columns[:3].tolist()
        stats = {}
        for col in target_cols:
            s = df[col].dropna()
            stats[col] = {
                "mean": round(float(s.mean()), 4),
                "std": round(float(s.std()), 4),
                "min": round(float(s.min()), 4),
                "max": round(float(s.max()), 4),
                "skewness": round(float(s.skew()), 4),
            }
        cols_str = ", ".join(target_cols)
        answer = f"Distribution stats for {cols_str}: mean, std, min, max computed. See histogram charts."
        return {"answer": answer, "data": stats, "chart_suggestion": "histogram"}

    def _handle_show_outliers(self, df, q, cols):
        numeric = df.select_dtypes(include=[np.number])
        target_cols = [c for c in cols if c in numeric.columns] or numeric.columns[:4].tolist()
        results = {}
        for col in target_cols:
            s = df[col].dropna()
            q1 = s.quantile(0.25)
            q3 = s.quantile(0.75)
            iqr = q3 - q1
            outliers = s[(s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)]
            results[col] = {
                "outlier_count": int(len(outliers)),
                "outlier_pct": round(len(outliers) / len(s) * 100, 2),
                "iqr": round(float(iqr), 4),
            }
        total = sum(v["outlier_count"] for v in results.values())
        answer = f"Found {total:,} total outliers across {len(target_cols)} column(s). See box plots for details."
        return {"answer": answer, "data": results, "chart_suggestion": "box"}

    def _handle_show_correlation(self, df, q, cols):
        numeric = df.select_dtypes(include=[np.number])
        if len(numeric.columns) < 2:
            return {"answer": "Need at least 2 numeric columns for correlation.", "data": {}, "chart_suggestion": None}
        if len(cols) == 2 and all(c in numeric.columns for c in cols):
            r = float(df[cols[0]].corr(df[cols[1]]))
            strength = "strong" if abs(r) >= 0.7 else "moderate" if abs(r) >= 0.4 else "weak"
            direction = "positive" if r > 0 else "negative"
            answer = f"Correlation between {cols[0]} and {cols[1]}: r = {r:.4f} ({strength} {direction})."
            return {"answer": answer, "data": {"r": round(r, 4), "strength": strength, "direction": direction}, "chart_suggestion": "scatter"}
        corr = numeric.corr().to_dict()
        answer = "Full correlation matrix computed. See heatmap visualization."
        return {"answer": answer, "data": corr, "chart_suggestion": "heatmap"}

    def _handle_show_trend(self, df, q, cols):
        datetime_cols = df.select_dtypes(include=["datetime64"]).columns.tolist()
        numeric = df.select_dtypes(include=[np.number])
        if not datetime_cols:
            return {"answer": "No datetime columns found for trend analysis.", "data": {}, "chart_suggestion": None}
        date_col = datetime_cols[0]
        target_cols = [c for c in cols if c in numeric.columns] or numeric.columns[:2].tolist()
        ts = df[[date_col] + target_cols].dropna(subset=[date_col]).sort_values(date_col)
        answer = f"Time trend for {', '.join(target_cols)} over {date_col}. {len(ts):,} time points."
        return {"answer": answer, "data": {"date_col": date_col, "value_cols": target_cols, "n_points": len(ts)}, "chart_suggestion": "line"}

    def _handle_group_by(self, df, q, cols):
        cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if not cat_cols or not numeric_cols:
            return {"answer": "Need at least one categorical and one numeric column for grouping.", "data": {}, "chart_suggestion": None}
        group_col = next((c for c in cols if c in cat_cols), cat_cols[0])
        val_col = next((c for c in cols if c in numeric_cols), numeric_cols[0])
        grouped = df.groupby(group_col)[val_col].agg(["mean", "sum", "count"]).round(2)
        grouped.columns = ["mean", "sum", "count"]
        result = json.loads(grouped.reset_index().to_json(orient="records"))
        answer = f"Grouped {val_col} by {group_col}: {len(grouped)} groups found."
        return {"answer": answer, "data": result, "chart_suggestion": "bar"}

    def _handle_compare_columns(self, df, q, cols):
        numeric = df.select_dtypes(include=[np.number])
        target = [c for c in cols if c in numeric.columns] or numeric.columns[:3].tolist()
        stats = {}
        for col in target:
            stats[col] = {
                "mean": round(float(df[col].mean()), 4),
                "std": round(float(df[col].std()), 4),
                "cv": round(float(df[col].std() / df[col].mean() * 100), 2) if df[col].mean() != 0 else None,
            }
        answer = f"Comparing {', '.join(target)}: descriptive stats computed."
        return {"answer": answer, "data": stats, "chart_suggestion": "bar"}

    def _handle_summarize(self, df, q, cols):
        summary = {
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
            "numeric_columns": int(len(df.select_dtypes(include=[np.number]).columns)),
            "categorical_columns": int(len(df.select_dtypes(include=["object", "category"]).columns)),
            "missing_values": int(df.isnull().sum().sum()),
        }
        answer = (
            f"Dataset has {summary['rows']:,} rows, {summary['columns']} columns "
            f"({summary['numeric_columns']} numeric, {summary['categorical_columns']} categorical). "
            f"Total missing: {summary['missing_values']:,}."
        )
        return {"answer": answer, "data": summary, "chart_suggestion": None}

    def _handle_suggest_chart(self, df, q, cols):
        return {
            "answer": "Visualization recommended. Check the Charts tab for auto-generated visualizations.",
            "data": {"available_charts": ["histogram", "scatter", "heatmap", "box", "bar", "line"]},
            "chart_suggestion": "scatter",
        }

    def _handle_show_skewness(self, df, q, cols):
        numeric = df.select_dtypes(include=[np.number])
        target = [c for c in cols if c in numeric.columns] or numeric.columns.tolist()
        results = {}
        for col in target[:8]:
            s = float(df[col].skew())
            results[col] = {
                "skewness": round(s, 4),
                "label": "symmetric" if abs(s) < 0.5 else "moderately skewed" if abs(s) < 1 else "highly skewed",
            }
        answer = "; ".join(f"{c}: {v['label']} (skew={v['skewness']})" for c, v in results.items())
        return {"answer": answer, "data": results, "chart_suggestion": "histogram"}

    def _handle_show_unique(self, df, q, cols):
        target = cols or df.columns.tolist()[:8]
        results = {col: int(df[col].nunique()) for col in target}
        answer = "Unique value counts: " + "; ".join(f"{c}: {v:,}" for c, v in results.items())
        return {"answer": answer, "data": results, "chart_suggestion": "bar"}

    def _handle_show_missing(self, df, q, cols):
        missing = df.isnull().sum()
        missing = missing[missing > 0].to_dict()
        missing = {k: int(v) for k, v in missing.items()}
        if not missing:
            answer = "✅ No missing values detected in the dataset."
        else:
            answer = f"Missing values found in {len(missing)} column(s): " + "; ".join(f"{c}: {v}" for c, v in missing.items())
        return {"answer": answer, "data": missing, "chart_suggestion": None}

    def _fallback(self, df, question, error):
        return {
            "answer": f"I analyzed the dataset for '{question}'. Here's a general summary:",
            "data": {
                "rows": int(len(df)),
                "columns": int(len(df.columns)),
                "note": "For more specific insights, try asking about correlations, outliers, trends, or specific column names.",
            },
            "chart_suggestion": None,
            "error": error,
        }


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _safe_val(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return round(float(v), 4)
    return v


def _row_to_dict(row) -> dict:
    return {k: _safe_val(v) for k, v in row.items()}


def _sql_max(cols):
    return "SELECT " + ", ".join(f"MAX({c}) AS max_{c}" for c in cols[:5]) + " FROM dataset;"


def _sql_min(cols):
    return "SELECT " + ", ".join(f"MIN({c}) AS min_{c}" for c in cols[:5]) + " FROM dataset;"
