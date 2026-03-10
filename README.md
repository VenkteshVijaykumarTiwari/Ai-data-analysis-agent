# ⬡ AI Data Analysis Agent

> **Production-level AI-powered data analysis system** — upload any dataset and get instant automated EDA, visualizations, anomaly detection, and natural language query support.

---

## 📸 Overview

The **AI Data Analysis Agent** is a full-stack AI engineering project that acts as an intelligent data analyst. It automatically analyzes datasets, generates insights, detects anomalies using machine learning, creates interactive visualizations, and answers natural language questions about your data.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────┐
│                    FRONTEND (Browser)                │
│  index.html · style.css · script.js                 │
│  Plotly.js visualizations · Chat interface           │
└──────────────────┬──────────────────────────────────┘
                   │ REST API (HTTP/JSON)
┌──────────────────▼──────────────────────────────────┐
│                FastAPI Backend                       │
│  main.py — Router, session management, report gen   │
│                                                      │
│  ┌────────────┐  ┌──────────────┐  ┌─────────────┐ │
│  │DataCleaner │  │AnalysisEngine│  │InsightEngine│ │
│  │            │  │              │  │             │ │
│  │• Parsing   │  │• Statistics  │  │• NL insights│ │
│  │• Imputation│  │• Correlations│  │• Recommen.  │ │
│  │• Type fix  │  │• Outliers    │  │• Health KPIs│ │
│  │• Dedup     │  │• Anomaly Det.│  │             │ │
│  └────────────┘  └──────────────┘  └─────────────┘ │
│                                                      │
│  ┌──────────────────┐  ┌────────────────────────┐  │
│  │VisualizationEngine│  │     QueryAgent         │  │
│  │                  │  │                        │  │
│  │• Heatmaps        │  │• Intent classification │  │
│  │• Histograms      │  │• Column extraction     │  │
│  │• Scatter plots   │  │• Pandas execution      │  │
│  │• Box plots       │  │• NL → data answer      │  │
│  │• Time series     │  │                        │  │
│  │• Pair plots      │  │                        │  │
│  └──────────────────┘  └────────────────────────┘  │
└─────────────────────────────────────────────────────┘
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| **Frontend** | HTML5, CSS3, Vanilla JS, Plotly.js |
| **Backend** | Python 3.10+, FastAPI, Uvicorn |
| **Data** | Pandas, NumPy, SciPy |
| **ML / AI** | Scikit-Learn (Isolation Forest, StandardScaler) |
| **Visualization** | Plotly (interactive JSON charts) |
| **Statistics** | SciPy (Shapiro-Wilk, Z-Score, IQR) |

---

## ✨ Features

### 1. Dataset Upload
- Drag & drop or click-to-browse upload
- Supports **CSV**, **Excel (.xlsx/.xls)**, and **JSON**
- Multi-encoding detection (UTF-8, Latin-1, CP1252)
- Instant dataset preview table

### 2. Automated Data Cleaning
- Column name normalization
- Empty column removal
- Duplicate row detection & removal
- Missing value imputation (median for numeric, mode for categorical)
- Data type correction (string → numeric / datetime auto-detection)
- **Data Quality Score** (0–100)

### 3. Full Automated EDA
- Descriptive statistics (mean, median, std, variance, IQR, skewness, kurtosis)
- Correlation matrix with strong-pair detection
- Outlier analysis (IQR method + Z-Score)
- Distribution analysis with normality testing (Shapiro-Wilk)

### 4. ML Anomaly Detection
- **Isolation Forest** for multivariate anomaly detection
- Automatic contamination estimation
- Anomaly indices and percentage reporting

### 5. Auto-Generated Visualizations
- Correlation heatmap
- Distribution histograms (per column)
- Bar charts for categorical data
- Scatter plots with optional color grouping
- Box plots for spread visualization
- Time series line charts (if datetime detected)
- Pair plot matrix

### 6. AI Insight Engine
- Natural language insights generated from statistics
- Business-focused observations
- Data health score with visual ring indicator
- Actionable recommendations

### 7. Natural Language Query
- Type questions like:
  - *"Which product has the highest revenue?"*
  - *"Show me the correlation between price and units sold"*
  - *"Are there any outliers in the discount column?"*
  - *"What is the average customer age by region?"*
- Intent classification with 15+ query patterns
- Returns both text answer and structured data

### 8. Report Generation
- One-click HTML report generation
- Includes insights, stats, charts, and recommendations
- Downloadable as a self-contained file

---

## 🚀 How to Run

### Option 1: One-Command Start (Recommended)
```bash
python start.py
```
This will:
1. Auto-install all dependencies
2. Start the FastAPI backend on `http://localhost:8000`
3. Open `frontend/index.html` in your browser

---

### Option 2: Manual Setup

**Step 1: Install dependencies**
```bash
pip install -r requirements.txt
```

**Step 2: Start the backend**
```bash
cd backend
python main.py
```

**Step 3: Open the frontend**
```
Open frontend/index.html in your browser
```

---

### Option 3: Development Mode
```bash
cd backend
uvicorn main:app --reload --port 8000
```

---

## 📂 Project Structure

```
AI-Data-Analysis-Agent/
│
├── backend/
│   ├── main.py              # FastAPI app, routes, session management
│   ├── data_cleaning.py     # File parsing + auto-cleaning pipeline
│   ├── analysis_engine.py   # Full EDA: stats, correlations, outliers, anomalies
│   ├── insight_engine.py    # AI insight + recommendation generation
│   ├── visualization.py     # Plotly auto-chart generation
│   └── query_agent.py       # NL query → pandas execution engine
│
├── frontend/
│   ├── index.html           # Single-page app layout
│   ├── style.css            # Design system (dark, terminal-editorial)
│   └── script.js            # API calls, UI rendering, Plotly rendering
│
├── data/
│   └── sample_sales_data.csv   # Sample dataset for testing
│
├── reports/                    # Generated HTML reports
├── requirements.txt
├── start.py                    # One-command launcher
└── README.md
```

---

## 🧪 Testing with Sample Data

Use the included `data/sample_sales_data.csv`:
- 60 rows of retail sales records
- Columns: Date, Region, Product Category, Revenue, Profit, Customer Age, Ratings
- Contains numeric, categorical, and datetime columns
- Good for testing correlations, distributions, and time trends

**Example queries to try:**
- `"What is the average profit?"`
- `"Which region has the most sales?"`
- `"Show me the correlation between revenue and profit"`
- `"Are there any outliers in units sold?"`

---

## 🎯 Interview: What This Demonstrates

### AI Engineering
- ML pipeline design (Isolation Forest, StandardScaler)
- Statistical analysis automation (EDA pipeline)
- Rule-based NLP for query understanding

### Machine Learning
- Anomaly detection with **Isolation Forest**
- Feature normalization with **StandardScaler**
- Statistical tests: **Shapiro-Wilk**, IQR, Z-Score

### Data Analytics
- Full automated EDA pipeline
- Correlation analysis, outlier detection, distribution analysis
- Domain-aware insight extraction

### AI Agent Design
- Intent classification from natural language
- Dynamic routing to appropriate analysis functions
- Context-aware response generation

### Full-Stack AI System Development
- Production FastAPI REST API with session management
- Modular, extensible backend architecture
- Responsive frontend with real-time Plotly visualizations
- Error handling, progress indicators, and UX polish

---

## 🔮 Future Improvements

- [ ] **OpenAI / LLM integration** for richer natural language answers
- [ ] **AutoML** — auto-train and evaluate prediction models
- [ ] **PDF report export** with charts embedded
- [ ] **Real-time streaming** analysis for large files
- [ ] **Database connectors** (PostgreSQL, MySQL, BigQuery)
- [ ] **Column relationship graphs** using networkx
- [ ] **Time series forecasting** with Prophet or statsmodels
- [ ] **Multi-dataset comparison** mode

---

## 📄 License

MIT License — free to use, modify, and showcase in your portfolio.

---

*Built as a portfolio-level AI Engineering project demonstrating full-stack AI system design, statistical analysis automation, and ML-powered anomaly detection.*
