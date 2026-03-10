"""
Data Cleaning Module
Automated pipeline for detecting and handling data quality issues.
"""

import io
import json
import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any


class DataCleaner:
    """
    Automated data cleaning pipeline.
    Handles parsing, missing values, duplicates, type correction, and normalization.
    """

    # ─── File Parsing ──────────────────────────────────────────────────────────

    def parse_file(self, content: bytes, ext: str, filename: str) -> Tuple[pd.DataFrame, Dict]:
        """
        Parse raw bytes into a DataFrame based on file extension.

        Args:
            content: Raw file bytes
            ext: File extension (.csv, .xlsx, .json)
            filename: Original filename for context

        Returns:
            Tuple of (DataFrame, parse_info dict)
        """
        parse_info = {"filename": filename, "format": ext, "warnings": []}

        try:
            if ext == ".csv":
                # Try multiple encodings
                for enc in ["utf-8", "latin-1", "cp1252"]:
                    try:
                        df = pd.read_csv(io.BytesIO(content), encoding=enc)
                        parse_info["encoding"] = enc
                        break
                    except UnicodeDecodeError:
                        continue
                else:
                    raise ValueError("Could not decode CSV with common encodings")

            elif ext in (".xlsx", ".xls"):
                df = pd.read_excel(io.BytesIO(content))
                parse_info["encoding"] = "binary"

            elif ext == ".json":
                raw = json.loads(content.decode("utf-8"))
                if isinstance(raw, list):
                    df = pd.DataFrame(raw)
                elif isinstance(raw, dict):
                    # Try common nested structures
                    for key in ["data", "records", "results", "items"]:
                        if key in raw and isinstance(raw[key], list):
                            df = pd.DataFrame(raw[key])
                            parse_info["warnings"].append(f"Extracted data from '{key}' key")
                            break
                    else:
                        df = pd.DataFrame([raw])
                else:
                    raise ValueError("JSON must be an array or object")
            else:
                raise ValueError(f"Unsupported extension: {ext}")

            parse_info["rows"] = int(df.shape[0])
            parse_info["cols"] = int(df.shape[1])
            return df, parse_info

        except Exception as e:
            raise ValueError(f"Failed to parse {ext} file: {str(e)}")

    # ─── Auto Clean ────────────────────────────────────────────────────────────

    def auto_clean(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Run the full automated cleaning pipeline.

        Returns:
            Tuple of (cleaned_df, cleaning_report)
        """
        report = {
            "original_shape": {"rows": int(df.shape[0]), "cols": int(df.shape[1])},
            "steps": [],
            "quality_score": 0,
            "suggestions": [],
        }

        cleaned = df.copy()

        # Step 1: Strip whitespace from column names
        old_cols = list(cleaned.columns)
        cleaned.columns = cleaned.columns.str.strip().str.replace(r"\s+", "_", regex=True)
        renamed = {o: n for o, n in zip(old_cols, cleaned.columns) if o != n}
        if renamed:
            report["steps"].append({
                "step": "Column Name Normalization",
                "action": f"Renamed {len(renamed)} columns",
                "details": renamed,
            })

        # Step 2: Remove fully empty columns
        empty_cols = cleaned.columns[cleaned.isnull().all()].tolist()
        if empty_cols:
            cleaned.drop(columns=empty_cols, inplace=True)
            report["steps"].append({
                "step": "Empty Column Removal",
                "action": f"Dropped {len(empty_cols)} fully empty columns",
                "details": empty_cols,
            })

        # Step 3: Remove duplicate rows
        n_dupes = int(cleaned.duplicated().sum())
        if n_dupes > 0:
            cleaned.drop_duplicates(inplace=True)
            cleaned.reset_index(drop=True, inplace=True)
            report["steps"].append({
                "step": "Duplicate Removal",
                "action": f"Removed {n_dupes} duplicate rows",
                "details": {"duplicates_removed": n_dupes},
            })

        # Step 4: Missing value analysis and imputation
        missing_info = {}
        for col in cleaned.columns:
            n_miss = int(cleaned[col].isnull().sum())
            if n_miss > 0:
                pct = round(n_miss / len(cleaned) * 100, 2)
                missing_info[col] = {"count": n_miss, "pct": pct}

                if pct > 50:
                    # Too many missing — drop column
                    cleaned.drop(columns=[col], inplace=True)
                    missing_info[col]["action"] = "Column dropped (>50% missing)"
                elif cleaned[col].dtype in [np.float64, np.int64, "float64", "int64"]:
                    median_val = cleaned[col].median()
                    cleaned[col].fillna(median_val, inplace=True)
                    missing_info[col]["action"] = f"Filled with median ({median_val:.2f})"
                else:
                    mode_val = cleaned[col].mode()[0] if len(cleaned[col].mode()) > 0 else "Unknown"
                    cleaned[col].fillna(mode_val, inplace=True)
                    missing_info[col]["action"] = f"Filled with mode ({mode_val})"

        if missing_info:
            report["steps"].append({
                "step": "Missing Value Handling",
                "action": f"Handled missing values in {len(missing_info)} columns",
                "details": missing_info,
            })

        # Step 5: Data type correction
        type_corrections = {}
        for col in cleaned.columns:
            if cleaned[col].dtype == object:
                # Try numeric
                converted = pd.to_numeric(cleaned[col], errors="coerce")
                if converted.notna().sum() / len(cleaned) > 0.8:
                    cleaned[col] = converted
                    type_corrections[col] = "object → numeric"
                    continue
                # Try datetime
                try:
                    converted_dt = pd.to_datetime(cleaned[col], errors="coerce", infer_datetime_format=True)
                    if converted_dt.notna().sum() / len(cleaned) > 0.8:
                        cleaned[col] = converted_dt
                        type_corrections[col] = "object → datetime"
                except Exception:
                    pass

        if type_corrections:
            report["steps"].append({
                "step": "Data Type Correction",
                "action": f"Corrected types for {len(type_corrections)} columns",
                "details": type_corrections,
            })

        # Step 6: Quality Score (0–100)
        score = 100
        score -= min(40, len(missing_info) * 5)
        score -= min(20, n_dupes / max(len(df), 1) * 100)
        score -= min(20, len(empty_cols) * 10)
        report["quality_score"] = max(0, int(score))

        # Step 7: Suggestions
        numeric_cols = cleaned.select_dtypes(include=[np.number]).columns.tolist()
        if len(numeric_cols) > 1:
            report["suggestions"].append(
                f"✅ {len(numeric_cols)} numeric columns detected — correlation analysis recommended."
            )
        date_cols = cleaned.select_dtypes(include=["datetime64"]).columns.tolist()
        if date_cols:
            report["suggestions"].append(
                f"📅 Datetime column(s) detected: {', '.join(date_cols)} — time series analysis available."
            )
        if report["quality_score"] < 70:
            report["suggestions"].append(
                "⚠️ Data quality below 70 — consider reviewing source data collection process."
            )

        report["cleaned_shape"] = {"rows": int(cleaned.shape[0]), "cols": int(cleaned.shape[1])}
        report["dtypes"] = {col: str(dtype) for col, dtype in cleaned.dtypes.items()}

        return cleaned, report
