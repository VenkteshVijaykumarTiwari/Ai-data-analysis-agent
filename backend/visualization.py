"""
Visualization Engine Module
Auto-generates Plotly chart specifications for any dataset.
Returns JSON-serializable chart definitions for the frontend.
"""

import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Dict, Any, List


class VisualizationEngine:
    """
    Automatically selects and generates the most appropriate charts
    based on the dataset's column types and structure.
    """

    CHART_THEME = {
        "bg": "#0d0d1a",
        "paper_bg": "#111122",
        "font_color": "#c0c0d0",
        "grid_color": "#1e1e3a",
        "accent": "#00ff88",
        "accent2": "#00cfff",
        "accent3": "#ff6b6b",
        "colorscale": "Viridis",
    }

    def auto_visualize(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Generate a collection of relevant charts for the dataset.

        Returns:
            Dict with list of chart objects (Plotly JSON + metadata)
        """
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        datetime_cols = df.select_dtypes(include=["datetime64"]).columns.tolist()

        charts = []

        # 1. Correlation Heatmap
        if len(numeric_cols) >= 2:
            chart = self._correlation_heatmap(df, numeric_cols)
            if chart:
                charts.append(chart)

        # 2. Distribution histograms (top 4 numeric)
        for col in numeric_cols[:4]:
            chart = self._histogram(df, col)
            if chart:
                charts.append(chart)

        # 3. Bar charts for categorical columns
        for col in categorical_cols[:3]:
            chart = self._bar_chart(df, col)
            if chart:
                charts.append(chart)

        # 4. Scatter plot (top 2 numeric)
        if len(numeric_cols) >= 2:
            chart = self._scatter_plot(df, numeric_cols[0], numeric_cols[1], categorical_cols)
            if chart:
                charts.append(chart)

        # 5. Box plots
        if len(numeric_cols) >= 1:
            chart = self._box_plot(df, numeric_cols[:5])
            if chart:
                charts.append(chart)

        # 6. Time series line chart
        if datetime_cols and numeric_cols:
            chart = self._time_series(df, datetime_cols[0], numeric_cols[:3])
            if chart:
                charts.append(chart)

        # 7. Pairplot overview (first 4 numeric)
        if len(numeric_cols) >= 3:
            chart = self._pairplot(df, numeric_cols[:4], categorical_cols)
            if chart:
                charts.append(chart)

        return {
            "charts": charts,
            "chart_count": len(charts),
            "numeric_cols": numeric_cols,
            "categorical_cols": categorical_cols,
        }

    # ─── Helpers ───────────────────────────────────────────────────────────────

    def _apply_theme(self, fig: go.Figure, title: str) -> go.Figure:
        t = self.CHART_THEME
        fig.update_layout(
            title=dict(text=title, font=dict(color=t["accent"], size=16)),
            paper_bgcolor=t["paper_bg"],
            plot_bgcolor=t["bg"],
            font=dict(color=t["font_color"]),
            xaxis=dict(gridcolor=t["grid_color"], zerolinecolor=t["grid_color"]),
            yaxis=dict(gridcolor=t["grid_color"], zerolinecolor=t["grid_color"]),
            margin=dict(l=50, r=30, t=60, b=50),
        )
        return fig

    def _to_dict(self, fig: go.Figure, chart_type: str, title: str) -> Dict:
        """Convert Plotly figure to JSON-safe dict."""
        fig_json = json.loads(fig.to_json())
        return {
            "type": chart_type,
            "title": title,
            "figure": fig_json,
        }

    # ─── Chart Builders ────────────────────────────────────────────────────────

    def _correlation_heatmap(self, df: pd.DataFrame, numeric_cols: List[str]) -> Dict | None:
        try:
            corr = df[numeric_cols].corr(method="pearson")
            fig = go.Figure(go.Heatmap(
                z=corr.values.tolist(),
                x=numeric_cols,
                y=numeric_cols,
                colorscale="RdBu",
                zmid=0,
                text=[[f"{v:.2f}" for v in row] for row in corr.values],
                texttemplate="%{text}",
                textfont=dict(size=11),
                colorbar=dict(title="r", tickfont=dict(color=self.CHART_THEME["font_color"])),
            ))
            fig = self._apply_theme(fig, "🔥 Correlation Heatmap")
            return self._to_dict(fig, "heatmap", "Correlation Heatmap")
        except Exception:
            return None

    def _histogram(self, df: pd.DataFrame, col: str) -> Dict | None:
        try:
            series = df[col].dropna()
            fig = go.Figure(go.Histogram(
                x=series.tolist(),
                nbinsx=30,
                marker=dict(
                    color=self.CHART_THEME["accent"],
                    line=dict(color=self.CHART_THEME["bg"], width=0.5),
                    opacity=0.85,
                ),
            ))
            fig = self._apply_theme(fig, f"📊 Distribution: {col}")
            fig.update_layout(bargap=0.05)
            return self._to_dict(fig, "histogram", f"Distribution: {col}")
        except Exception:
            return None

    def _bar_chart(self, df: pd.DataFrame, col: str) -> Dict | None:
        try:
            vc = df[col].value_counts().head(12)
            fig = go.Figure(go.Bar(
                x=vc.index.astype(str).tolist(),
                y=vc.values.tolist(),
                marker=dict(
                    color=vc.values.tolist(),
                    colorscale="Teal",
                    line=dict(color=self.CHART_THEME["bg"], width=0.5),
                ),
                text=vc.values.tolist(),
                textposition="outside",
                textfont=dict(color=self.CHART_THEME["accent"]),
            ))
            fig = self._apply_theme(fig, f"📊 Top Values: {col}")
            return self._to_dict(fig, "bar", f"Top Values: {col}")
        except Exception:
            return None

    def _scatter_plot(self, df: pd.DataFrame, x_col: str, y_col: str, cat_cols: List[str]) -> Dict | None:
        try:
            sample = df.sample(min(500, len(df)), random_state=42)

            color_col = cat_cols[0] if cat_cols else None
            if color_col and df[color_col].nunique() <= 12:
                fig = px.scatter(
                    sample, x=x_col, y=y_col, color=color_col,
                    opacity=0.75,
                )
            else:
                fig = go.Figure(go.Scatter(
                    x=sample[x_col].tolist(),
                    y=sample[y_col].tolist(),
                    mode="markers",
                    marker=dict(
                        color=self.CHART_THEME["accent2"],
                        size=6,
                        opacity=0.65,
                        line=dict(color=self.CHART_THEME["bg"], width=0.3),
                    ),
                ))
            fig = self._apply_theme(fig, f"🔵 Scatter: {x_col} vs {y_col}")
            return self._to_dict(fig, "scatter", f"Scatter: {x_col} vs {y_col}")
        except Exception:
            return None

    def _box_plot(self, df: pd.DataFrame, numeric_cols: List[str]) -> Dict | None:
        try:
            colors = [self.CHART_THEME["accent"], self.CHART_THEME["accent2"],
                      self.CHART_THEME["accent3"], "#ff9900", "#cc88ff"]
            fig = go.Figure()
            for i, col in enumerate(numeric_cols):
                series = df[col].dropna()
                fig.add_trace(go.Box(
                    y=series.tolist(),
                    name=col,
                    marker_color=colors[i % len(colors)],
                    boxmean="sd",
                ))
            fig = self._apply_theme(fig, "📦 Box Plots — Spread & Outliers")
            return self._to_dict(fig, "box", "Box Plots")
        except Exception:
            return None

    def _time_series(self, df: pd.DataFrame, date_col: str, value_cols: List[str]) -> Dict | None:
        try:
            ts_df = df[[date_col] + value_cols].dropna(subset=[date_col])
            ts_df = ts_df.sort_values(date_col)
            colors = [self.CHART_THEME["accent"], self.CHART_THEME["accent2"], self.CHART_THEME["accent3"]]
            fig = go.Figure()
            for i, col in enumerate(value_cols):
                fig.add_trace(go.Scatter(
                    x=ts_df[date_col].astype(str).tolist(),
                    y=ts_df[col].tolist(),
                    mode="lines+markers",
                    name=col,
                    line=dict(color=colors[i % len(colors)], width=2),
                    marker=dict(size=4),
                ))
            fig = self._apply_theme(fig, f"📈 Time Series: {date_col}")
            return self._to_dict(fig, "line", f"Time Series: {date_col}")
        except Exception:
            return None

    def _pairplot(self, df: pd.DataFrame, numeric_cols: List[str], cat_cols: List[str]) -> Dict | None:
        try:
            sample = df.sample(min(300, len(df)), random_state=42)
            color_col = cat_cols[0] if cat_cols and df[cat_cols[0]].nunique() <= 8 else None
            dimensions = [dict(label=col, values=sample[col].tolist()) for col in numeric_cols]

            fig = go.Figure(go.Splom(
                dimensions=dimensions,
                showupperhalf=False,
                marker=dict(
                    size=4,
                    opacity=0.65,
                    colorscale="Teal",
                    line=dict(color=self.CHART_THEME["bg"], width=0.3),
                ),
            ))
            fig = self._apply_theme(fig, "🔲 Pair Plot Matrix")
            fig.update_layout(height=600)
            return self._to_dict(fig, "splom", "Pair Plot Matrix")
        except Exception:
            return None
