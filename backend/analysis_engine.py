"""
Analysis Engine Module
Full automated EDA: statistics, distributions, correlations, outliers, anomaly detection.
"""

import json
import numpy as np
import pandas as pd
from typing import Dict, Any, List
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from scipy import stats


class NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles NumPy types."""
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            if np.isnan(obj) or np.isinf(obj):
                return None
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, pd.Timestamp):
            return obj.isoformat()
        return super().default(obj)


def safe_json(obj: Any) -> Any:
    """Recursively convert a structure to JSON-safe types."""
    return json.loads(json.dumps(obj, cls=NumpyEncoder))


class AnalysisEngine:
    """
    Comprehensive automated EDA engine.
    Produces statistical summaries, distributions, correlations, and anomaly detection.
    """

    def full_eda(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Run the complete EDA pipeline.

        Returns a dict with:
          - summary
          - statistics
          - distributions
          - correlations
          - outliers
          - anomalies
          - column_types
        """
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        datetime_cols = df.select_dtypes(include=["datetime64"]).columns.tolist()

        result = {
            "summary": self._summary(df, numeric_cols, categorical_cols, datetime_cols),
            "statistics": self._statistics(df, numeric_cols),
            "distributions": self._distributions(df, numeric_cols, categorical_cols),
            "correlations": self._correlations(df, numeric_cols),
            "outliers": self._outliers(df, numeric_cols),
            "anomalies": self._anomaly_detection(df, numeric_cols),
            "column_types": {
                "numeric": numeric_cols,
                "categorical": categorical_cols,
                "datetime": datetime_cols,
            },
        }
        return safe_json(result)

    # ─── Summary ───────────────────────────────────────────────────────────────

    def _summary(self, df, numeric_cols, categorical_cols, datetime_cols) -> Dict:
        missing_by_col = df.isnull().sum()
        missing_cols = missing_by_col[missing_by_col > 0].to_dict()

        return {
            "total_rows": int(df.shape[0]),
            "total_columns": int(df.shape[1]),
            "numeric_columns": len(numeric_cols),
            "categorical_columns": len(categorical_cols),
            "datetime_columns": len(datetime_cols),
            "total_missing": int(df.isnull().sum().sum()),
            "missing_by_column": {k: int(v) for k, v in missing_cols.items()},
            "duplicate_rows": int(df.duplicated().sum()),
            "memory_usage_kb": round(df.memory_usage(deep=True).sum() / 1024, 2),
        }

    # ─── Statistics ────────────────────────────────────────────────────────────

    def _statistics(self, df: pd.DataFrame, numeric_cols: List[str]) -> Dict:
        stats_dict = {}
        for col in numeric_cols:
            series = df[col].dropna()
            if len(series) == 0:
                continue
            skewness = float(series.skew())
            kurt = float(series.kurtosis())
            q1 = float(series.quantile(0.25))
            q3 = float(series.quantile(0.75))
            iqr = q3 - q1

            stats_dict[col] = {
                "count": int(series.count()),
                "mean": round(float(series.mean()), 4),
                "median": round(float(series.median()), 4),
                "std": round(float(series.std()), 4),
                "variance": round(float(series.var()), 4),
                "min": round(float(series.min()), 4),
                "max": round(float(series.max()), 4),
                "range": round(float(series.max() - series.min()), 4),
                "q1": round(q1, 4),
                "q3": round(q3, 4),
                "iqr": round(iqr, 4),
                "skewness": round(skewness, 4),
                "kurtosis": round(kurt, 4),
                "skewness_label": (
                    "symmetric" if abs(skewness) < 0.5
                    else "moderately skewed" if abs(skewness) < 1
                    else "highly skewed"
                ),
            }
        return stats_dict

    # ─── Distributions ─────────────────────────────────────────────────────────

    def _distributions(self, df: pd.DataFrame, numeric_cols: List[str], categorical_cols: List[str]) -> Dict:
        distributions = {"numeric": {}, "categorical": {}}

        for col in numeric_cols[:8]:  # Limit to avoid payload explosion
            series = df[col].dropna()
            if len(series) < 2:
                continue
            hist, bin_edges = np.histogram(series, bins=min(30, max(5, len(series) // 10)))
            distributions["numeric"][col] = {
                "hist": hist.tolist(),
                "bin_edges": [round(float(x), 4) for x in bin_edges.tolist()],
                "normality_pvalue": None,
            }
            # Shapiro-Wilk normality test (small samples)
            if len(series) <= 5000:
                try:
                    _, p = stats.shapiro(series.sample(min(500, len(series)), random_state=42))
                    distributions["numeric"][col]["normality_pvalue"] = round(float(p), 4)
                    distributions["numeric"][col]["is_normal"] = float(p) > 0.05
                except Exception:
                    pass

        for col in categorical_cols[:6]:
            vc = df[col].value_counts().head(15)
            distributions["categorical"][col] = {
                "labels": vc.index.tolist(),
                "counts": vc.values.tolist(),
                "unique_values": int(df[col].nunique()),
                "top_value": str(vc.index[0]) if len(vc) > 0 else None,
                "top_count": int(vc.iloc[0]) if len(vc) > 0 else 0,
            }

        return distributions

    # ─── Correlations ──────────────────────────────────────────────────────────

    def _correlations(self, df: pd.DataFrame, numeric_cols: List[str]) -> Dict:
        if len(numeric_cols) < 2:
            return {"matrix": {}, "strong_pairs": [], "message": "Need at least 2 numeric columns"}

        corr_df = df[numeric_cols].corr(method="pearson")

        # Find strongly correlated pairs
        strong_pairs = []
        for i in range(len(numeric_cols)):
            for j in range(i + 1, len(numeric_cols)):
                c = float(corr_df.iloc[i, j])
                if not np.isnan(c) and abs(c) >= 0.5:
                    strong_pairs.append({
                        "col1": numeric_cols[i],
                        "col2": numeric_cols[j],
                        "correlation": round(c, 4),
                        "strength": (
                            "very strong" if abs(c) >= 0.9
                            else "strong" if abs(c) >= 0.7
                            else "moderate"
                        ),
                        "direction": "positive" if c > 0 else "negative",
                    })

        strong_pairs.sort(key=lambda x: abs(x["correlation"]), reverse=True)

        # Convert to nested dict for JSON
        matrix = {}
        for col in numeric_cols:
            matrix[col] = {}
            for col2 in numeric_cols:
                val = corr_df.loc[col, col2]
                matrix[col][col2] = None if np.isnan(val) else round(float(val), 4)

        return {
            "matrix": matrix,
            "columns": numeric_cols,
            "strong_pairs": strong_pairs[:10],
        }

    # ─── Outliers ──────────────────────────────────────────────────────────────

    def _outliers(self, df: pd.DataFrame, numeric_cols: List[str]) -> Dict:
        outlier_info = {}

        for col in numeric_cols:
            series = df[col].dropna()
            if len(series) < 4:
                continue

            # IQR method
            q1 = float(series.quantile(0.25))
            q3 = float(series.quantile(0.75))
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            iqr_outliers = series[(series < lower) | (series > upper)]

            # Z-Score method
            z_scores = np.abs(stats.zscore(series))
            zscore_outliers = series[z_scores > 3]

            outlier_info[col] = {
                "iqr_method": {
                    "count": int(len(iqr_outliers)),
                    "lower_bound": round(lower, 4),
                    "upper_bound": round(upper, 4),
                    "pct": round(len(iqr_outliers) / len(series) * 100, 2),
                },
                "zscore_method": {
                    "count": int(len(zscore_outliers)),
                    "pct": round(len(zscore_outliers) / len(series) * 100, 2),
                },
                "severity": (
                    "high" if len(iqr_outliers) / len(series) > 0.1
                    else "medium" if len(iqr_outliers) / len(series) > 0.03
                    else "low"
                ),
            }

        total_outlier_cols = sum(1 for v in outlier_info.values() if v["iqr_method"]["count"] > 0)
        return {
            "by_column": outlier_info,
            "columns_with_outliers": total_outlier_cols,
        }

    # ─── Anomaly Detection ─────────────────────────────────────────────────────

    def _anomaly_detection(self, df: pd.DataFrame, numeric_cols: List[str]) -> Dict:
        """Use Isolation Forest for multivariate anomaly detection."""
        if len(numeric_cols) < 1:
            return {"anomaly_indices": [], "anomaly_count": 0, "message": "No numeric columns"}

        try:
            feature_df = df[numeric_cols].dropna()
            if len(feature_df) < 10:
                return {"anomaly_indices": [], "anomaly_count": 0, "message": "Insufficient data"}

            scaler = StandardScaler()
            X = scaler.fit_transform(feature_df)

            # Contamination estimated from data size
            contamination = min(0.1, max(0.01, 20 / len(feature_df)))
            iso = IsolationForest(contamination=contamination, random_state=42, n_jobs=-1)
            preds = iso.fit_predict(X)

            anomaly_mask = preds == -1
            anomaly_indices = feature_df.index[anomaly_mask].tolist()
            scores = iso.score_samples(X).tolist()

            return {
                "anomaly_count": int(anomaly_mask.sum()),
                "anomaly_pct": round(float(anomaly_mask.mean() * 100), 2),
                "anomaly_indices": [int(i) for i in anomaly_indices[:50]],
                "contamination_used": round(float(contamination), 4),
                "method": "Isolation Forest",
                "features_used": numeric_cols,
            }

        except Exception as e:
            return {"anomaly_count": 0, "error": str(e), "anomaly_indices": []}
