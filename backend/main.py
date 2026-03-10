"""
AI Data Analysis Agent - Main FastAPI Application
Production-level backend with full CORS support and modular routing.
"""

import os
import sys
import json
import uuid
import traceback
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
import uvicorn

# Add backend directory to path
sys.path.insert(0, str(Path(__file__).parent))

from data_cleaning import DataCleaner
from analysis_engine import AnalysisEngine
from insight_engine import InsightEngine
from visualization import VisualizationEngine
from query_agent import QueryAgent

# ─── App Setup ────────────────────────────────────────────────────────────────

app = FastAPI(
    title="AI Data Analysis Agent",
    description="Intelligent AI-powered data analysis, insights, and visualization platform",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend static files
FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
DATA_DIR = Path(__file__).parent.parent / "data"
REPORTS_DIR = Path(__file__).parent.parent / "reports"

DATA_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)

# In-memory session store
sessions: dict = {}


# ─── Request Models ───────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    session_id: str
    question: str


class ReportRequest(BaseModel):
    session_id: str
    format: str = "html"


# ─── Helper: Load Session ─────────────────────────────────────────────────────

def get_session_df(session_id: str):
    """Retrieve dataframe from session store."""
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found. Please upload a dataset first.")
    return sessions[session_id]["df"], sessions[session_id]["filename"]


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    return {"status": "AI Data Analysis Agent is running", "version": "1.0.0"}


@app.get("/health")
async def health_check():
    return {"status": "healthy", "sessions_active": len(sessions)}


@app.post("/upload")
async def upload_dataset(file: UploadFile = File(...)):
    """
    Upload a dataset (CSV, Excel, or JSON).
    Returns session ID and dataset preview.
    """
    try:
        # Validate file type
        allowed_extensions = {".csv", ".xlsx", ".xls", ".json"}
        file_ext = Path(file.filename).suffix.lower()
        if file_ext not in allowed_extensions:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{file_ext}'. Allowed: CSV, Excel, JSON"
            )

        # Read file content
        content = await file.read()
        session_id = str(uuid.uuid4())[:8]

        # Parse into DataFrame
        cleaner = DataCleaner()
        df, parse_info = cleaner.parse_file(content, file_ext, file.filename)

        # Store in session
        sessions[session_id] = {
            "df": df,
            "filename": file.filename,
            "original_shape": df.shape,
        }

        # Build preview
        preview = {
            "session_id": session_id,
            "filename": file.filename,
            "shape": {"rows": int(df.shape[0]), "cols": int(df.shape[1])},
            "columns": list(df.columns),
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
            "preview_rows": json.loads(df.head(10).to_json(orient="records", date_format="iso")),
            "parse_info": parse_info,
        }

        return JSONResponse(content=preview)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")


@app.get("/clean/{session_id}")
async def clean_data(session_id: str):
    """
    Run automated data cleaning pipeline.
    Returns cleaning report and cleaned dataset statistics.
    """
    try:
        df, filename = get_session_df(session_id)
        cleaner = DataCleaner()
        cleaned_df, report = cleaner.auto_clean(df)

        # Update session with cleaned data
        sessions[session_id]["df"] = cleaned_df
        sessions[session_id]["cleaned"] = True

        return JSONResponse(content=report)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Cleaning failed: {str(e)}")


@app.get("/analyze/{session_id}")
async def analyze_dataset(session_id: str):
    """
    Perform full automated EDA on the dataset.
    Returns statistics, distributions, correlations, and outliers.
    """
    try:
        df, filename = get_session_df(session_id)
        engine = AnalysisEngine()
        analysis = engine.full_eda(df)
        return JSONResponse(content=analysis)

    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@app.get("/insights/{session_id}")
async def generate_insights(session_id: str):
    """
    Generate AI-driven natural language insights about the dataset.
    """
    try:
        df, filename = get_session_df(session_id)
        engine = AnalysisEngine()
        analysis = engine.full_eda(df)

        insight_engine = InsightEngine()
        insights = insight_engine.generate(df, analysis, filename)
        return JSONResponse(content=insights)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Insight generation failed: {str(e)}")


@app.get("/visualize/{session_id}")
async def generate_visualizations(session_id: str):
    """
    Auto-generate charts and visualizations for the dataset.
    Returns Plotly chart specs as JSON.
    """
    try:
        df, filename = get_session_df(session_id)
        viz_engine = VisualizationEngine()
        charts = viz_engine.auto_visualize(df)
        return JSONResponse(content=charts)

    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Visualization failed: {str(e)}")


@app.post("/query")
async def natural_language_query(request: QueryRequest):
    """
    Answer a natural language question about the dataset.
    """
    try:
        df, filename = get_session_df(request.session_id)
        agent = QueryAgent()
        result = agent.answer(df, request.question, filename)
        return JSONResponse(content=result)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")


@app.post("/report")
async def generate_report(request: ReportRequest):
    """
    Generate a downloadable HTML/PDF report.
    """
    try:
        df, filename = get_session_df(request.session_id)

        engine = AnalysisEngine()
        analysis = engine.full_eda(df)

        insight_engine = InsightEngine()
        insights = insight_engine.generate(df, analysis, filename)

        viz_engine = VisualizationEngine()
        charts = viz_engine.auto_visualize(df)

        # Build HTML report
        report_path = REPORTS_DIR / f"report_{request.session_id}.html"
        _write_html_report(df, filename, analysis, insights, charts, report_path)

        return JSONResponse(content={
            "report_url": f"/download/report_{request.session_id}.html",
            "session_id": request.session_id,
        })

    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Report generation failed: {str(e)}")


@app.get("/download/{filename}")
async def download_report(filename: str):
    """Serve generated report files."""
    report_path = REPORTS_DIR / filename
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="Report not found")
    return FileResponse(
        path=str(report_path),
        media_type="text/html",
        filename=filename,
    )


# ─── Report Builder ───────────────────────────────────────────────────────────

def _write_html_report(df, filename, analysis, insights, charts, output_path):
    """Generate a self-contained HTML report."""
    import plotly.io as pio

    charts_html = ""
    for chart in charts.get("charts", []):
        try:
            import plotly.graph_objects as go
            fig = go.Figure(chart.get("figure", {}))
            charts_html += pio.to_html(fig, full_html=False, include_plotlyjs=False)
        except Exception:
            pass

    insight_items = "".join(
        f"<li>{ins}</li>" for ins in insights.get("insights", [])
    )
    reco_items = "".join(
        f"<li>{r}</li>" for r in insights.get("recommendations", [])
    )

    stats_rows = ""
    for col, stat in analysis.get("statistics", {}).items():
        if isinstance(stat, dict):
            stats_rows += f"<tr><td><strong>{col}</strong></td>"
            stats_rows += f"<td>{stat.get('mean','N/A')}</td>"
            stats_rows += f"<td>{stat.get('std','N/A')}</td>"
            stats_rows += f"<td>{stat.get('min','N/A')}</td>"
            stats_rows += f"<td>{stat.get('max','N/A')}</td></tr>"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>AI Analysis Report – {filename}</title>
<script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
<style>
  body {{ font-family: 'Segoe UI', sans-serif; background: #0a0a0f; color: #e0e0e0; padding: 40px; }}
  h1 {{ color: #00ff88; }} h2 {{ color: #00cfff; border-bottom: 1px solid #333; padding-bottom: 8px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 16px 0; }}
  th {{ background: #1a1a2e; color: #00cfff; padding: 10px; text-align: left; }}
  td {{ padding: 8px 10px; border-bottom: 1px solid #222; }}
  ul {{ line-height: 2; }} .chart-container {{ margin: 24px 0; background: #111; border-radius: 12px; padding: 16px; }}
  .badge {{ display:inline-block; background:#00ff8822; color:#00ff88; border:1px solid #00ff8844; border-radius:6px; padding:4px 12px; margin:4px; font-size:13px; }}
</style>
</head>
<body>
<h1>📊 AI Data Analysis Report</h1>
<p><strong>Dataset:</strong> {filename} &nbsp;|&nbsp; <strong>Rows:</strong> {df.shape[0]} &nbsp;|&nbsp; <strong>Columns:</strong> {df.shape[1]}</p>
<h2>🔍 Key Insights</h2><ul>{insight_items}</ul>
<h2>💡 Recommendations</h2><ul>{reco_items}</ul>
<h2>📈 Statistical Summary</h2>
<table><tr><th>Column</th><th>Mean</th><th>Std Dev</th><th>Min</th><th>Max</th></tr>{stats_rows}</table>
<h2>📊 Visualizations</h2>
<div class="chart-container">{charts_html}</div>
</body></html>"""

    output_path.write_text(html, encoding="utf-8")


# ─── Entry Point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("🚀 Starting AI Data Analysis Agent...")
    print("📡 Backend: http://localhost:8000")
    print("🌐 Frontend: Open frontend/index.html in your browser")
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
