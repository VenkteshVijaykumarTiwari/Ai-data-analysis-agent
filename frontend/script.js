/**
 * AI Data Analysis Agent — Frontend Controller
 * Manages API communication, UI state, and visualization rendering.
 */

const API = 'http://localhost:8000';
let SESSION_ID = null;
let COLUMNS = [];
let CHART_DATA = [];

// ─── Init ──────────────────────────────────────────────────────────────────

document.addEventListener('DOMContentLoaded', () => {
  checkBackend();
  setupFileUpload();
  setupChatInput();
  populateSuggestions();
});

// ─── Backend Health Check ──────────────────────────────────────────────────

async function checkBackend() {
  const dot = document.getElementById('statusDot');
  const txt = document.getElementById('statusText');
  try {
    const r = await fetch(`${API}/health`, { signal: AbortSignal.timeout(4000) });
    if (r.ok) {
      dot.className = 'status-dot online';
      txt.textContent = 'Backend Online';
    } else throw new Error();
  } catch {
    dot.className = 'status-dot error';
    txt.textContent = 'Backend Offline';
    showToast('⚠️ Start the backend: cd backend && python main.py', 'error', 6000);
  }
}

// ─── File Upload ───────────────────────────────────────────────────────────

function setupFileUpload() {
  const dz = document.getElementById('dropZone');
  const fi = document.getElementById('fileInput');

  dz.addEventListener('click', () => fi.click());
  fi.addEventListener('change', e => { if (e.target.files[0]) handleFile(e.target.files[0]); });

  dz.addEventListener('dragover', e => { e.preventDefault(); dz.classList.add('drag-over'); });
  dz.addEventListener('dragleave', () => dz.classList.remove('drag-over'));
  dz.addEventListener('drop', e => {
    e.preventDefault();
    dz.classList.remove('drag-over');
    if (e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]);
  });
}

async function handleFile(file) {
  const allowed = ['.csv', '.xlsx', '.xls', '.json'];
  const ext = '.' + file.name.split('.').pop().toLowerCase();
  if (!allowed.includes(ext)) {
    showToast('❌ Unsupported file type. Use CSV, Excel, or JSON.', 'error');
    return;
  }

  showProgress(true, 'Uploading dataset…', 20);

  const form = new FormData();
  form.append('file', file);

  try {
    showProgress(true, 'Parsing file…', 40);
    const r = await fetch(`${API}/upload`, { method: 'POST', body: form });
    if (!r.ok) {
      const err = await r.json();
      throw new Error(err.detail || 'Upload failed');
    }
    const data = await r.json();
    showProgress(true, 'Building preview…', 80);

    SESSION_ID = data.session_id;
    COLUMNS = data.columns;

    setTimeout(() => {
      showProgress(false);
      renderPreview(data);
      showToast(`✅ Loaded "${file.name}" — ${data.shape.rows.toLocaleString()} rows`, 'success');
      scrollToSection('upload');
    }, 400);

  } catch (err) {
    showProgress(false);
    showToast(`❌ ${err.message}`, 'error');
  }
}

function renderPreview(data) {
  document.getElementById('previewSection').style.display = 'block';
  document.getElementById('previewFilename').textContent = data.filename;
  document.getElementById('previewMeta').textContent =
    `Session: ${data.session_id} · ${data.shape.rows.toLocaleString()} rows · ${data.shape.cols} columns`;

  // Stat chips
  const cols = Object.entries(data.dtypes);
  const numeric = cols.filter(([,t]) => t.includes('int') || t.includes('float')).length;
  const catCount = cols.filter(([,t]) => t === 'object').length;
  const strip = document.getElementById('statStrip');
  strip.innerHTML = [
    ['Rows', data.shape.rows.toLocaleString()],
    ['Columns', data.shape.cols],
    ['Numeric', numeric],
    ['Categorical', catCount],
    ['Session', data.session_id],
  ].map(([lbl, val]) => `
    <div class="stat-chip">
      <div class="stat-chip-val">${val}</div>
      <div class="stat-chip-lbl">${lbl}</div>
    </div>`).join('');

  // Table
  const thead = document.getElementById('previewThead');
  const tbody = document.getElementById('previewTbody');
  thead.innerHTML = '<tr>' + data.columns.map(c =>
    `<th title="${data.dtypes[c]}">${c}<br/><span style="color:var(--text-dim);font-size:9px">${data.dtypes[c]}</span></th>`
  ).join('') + '</tr>';

  tbody.innerHTML = data.preview_rows.map(row =>
    '<tr>' + data.columns.map(c =>
      `<td>${row[c] === null || row[c] === undefined ? '<span style="color:var(--text-dim)">null</span>' : String(row[c])}</td>`
    ).join('') + '</tr>'
  ).join('');

  updateNav('upload');
}

// ─── Full Analysis Pipeline ────────────────────────────────────────────────

async function runFullAnalysis() {
  if (!SESSION_ID) { showToast('Upload a dataset first', 'error'); return; }

  const btn = document.getElementById('analyzeBtn');
  btn.disabled = true;
  btn.textContent = '⏳ Analyzing…';
  showToast('🔬 Running full analysis pipeline…', 'info', 3000);

  try {
    // 1. Clean
    showProgress(true, 'Cleaning data…', 15);
    const cleanR = await fetch(`${API}/clean/${SESSION_ID}`);
    const cleanData = await cleanR.json();

    // 2. Analyze
    showProgress(true, 'Running EDA…', 35);
    const anaR = await fetch(`${API}/analyze/${SESSION_ID}`);
    const anaData = await anaR.json();

    // 3. Visualize
    showProgress(true, 'Generating charts…', 55);
    const vizR = await fetch(`${API}/visualize/${SESSION_ID}`);
    const vizData = await vizR.json();
    CHART_DATA = vizData;

    // 4. Insights
    showProgress(true, 'Extracting insights…', 80);
    const insR = await fetch(`${API}/insights/${SESSION_ID}`);
    const insData = await insR.json();

    showProgress(true, 'Rendering…', 95);

    setTimeout(() => {
      showProgress(false);
      renderAnalysis(cleanData, anaData);
      renderCharts(vizData);
      renderInsights(insData);
      revealSections();
      btn.disabled = false;
      btn.textContent = '✅ Analysis Complete';
      showToast('🎉 Analysis complete! Explore the tabs.', 'success');
      scrollToSection('analysis');
    }, 300);

  } catch (err) {
    showProgress(false);
    btn.disabled = false;
    btn.textContent = '⚡ Run Full Analysis';
    showToast(`❌ Analysis failed: ${err.message}`, 'error');
  }
}

function revealSections() {
  ['analysis', 'charts', 'insights', 'query'].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.style.display = 'block';
  });
  updateNav('analysis');
}

// ─── Render: Analysis ─────────────────────────────────────────────────────

function renderAnalysis(cleanData, anaData) {
  // Cleaning Report
  const cEl = document.getElementById('cleaningReport');
  let html = `
    <div class="quality-score">
      <div class="qs-val">${cleanData.quality_score}</div>
      <div class="qs-lbl">Quality Score<br/><span style="font-size:10px;color:var(--text-dim)">/100</span></div>
    </div>
    <div style="margin-bottom:12px;font-size:13px;color:var(--text-dim)">
      ${cleanData.original_shape.rows.toLocaleString()} → ${cleanData.cleaned_shape.rows.toLocaleString()} rows &nbsp;|&nbsp;
      ${cleanData.original_shape.cols} → ${cleanData.cleaned_shape.cols} columns
    </div>`;

  (cleanData.steps || []).forEach(step => {
    const icons = { 'Column Name': '✏️', 'Empty': '🗑️', 'Duplicate': '♻️', 'Missing': '🔧', 'Data Type': '🔄' };
    const icon = Object.entries(icons).find(([k]) => step.step.includes(k))?.[1] || '⚙️';
    html += `
      <div class="clean-step">
        <div class="cs-icon">${icon}</div>
        <div>
          <div class="cs-title">${step.step}</div>
          <div class="cs-detail">${step.action}</div>
        </div>
      </div>`;
  });

  if (cleanData.suggestions?.length) {
    html += '<div style="margin-top:16px">' + cleanData.suggestions.map(s =>
      `<div style="padding:8px 0;font-size:13px;color:var(--text-dim)">${s}</div>`
    ).join('') + '</div>';
  }
  cEl.innerHTML = html;

  // Stats Table
  const stats = anaData.statistics || {};
  if (Object.keys(stats).length === 0) {
    document.getElementById('statsTable').innerHTML = '<p style="color:var(--text-dim)">No numeric columns found.</p>';
  } else {
    const cols = Object.keys(stats);
    document.getElementById('statsTable').innerHTML = `
      <div class="stats-scroll">
      <table class="stats-tbl">
        <thead>
          <tr>
            <th>Column</th>
            <th>Count</th>
            <th>Mean</th>
            <th>Median</th>
            <th>Std Dev</th>
            <th>Min</th>
            <th>Max</th>
            <th>Skew</th>
          </tr>
        </thead>
        <tbody>
          ${cols.map(c => {
            const s = stats[c];
            const skewColor = Math.abs(s.skewness) > 1 ? 'color:var(--gold)' : '';
            return `<tr>
              <td>${c}</td>
              <td>${s.count.toLocaleString()}</td>
              <td>${fmt(s.mean)}</td>
              <td>${fmt(s.median)}</td>
              <td>${fmt(s.std)}</td>
              <td>${fmt(s.min)}</td>
              <td>${fmt(s.max)}</td>
              <td style="${skewColor}">${fmt(s.skewness)}</td>
            </tr>`;
          }).join('')}
        </tbody>
      </table></div>`;
  }

  // Correlations
  const pairs = anaData.correlations?.strong_pairs || [];
  if (pairs.length === 0) {
    document.getElementById('corrPairs').innerHTML = '<p style="color:var(--text-dim)">No strong correlations found (|r| ≥ 0.5).</p>';
  } else {
    document.getElementById('corrPairs').innerHTML = pairs.map(p => {
      const abs = Math.abs(p.correlation);
      const col = p.direction === 'positive' ? 'var(--green)' : 'var(--red)';
      const w = (abs * 100).toFixed(1);
      return `
        <div class="corr-pair">
          <div class="corr-cols">${p.col1} ↔ ${p.col2}</div>
          <div class="corr-bar-wrap"><div class="corr-bar" style="width:${w}%;background:${col}"></div></div>
          <div class="corr-val" style="color:${col}">${p.correlation > 0 ? '+' : ''}${p.correlation}</div>
          <div class="corr-strength" style="background:${col}22;color:${col}">${p.strength}</div>
        </div>`;
    }).join('');
  }

  // Outliers
  const outByCols = anaData.outliers?.by_column || {};
  const outEntries = Object.entries(outByCols).filter(([,v]) => v.iqr_method.count > 0);
  if (outEntries.length === 0) {
    document.getElementById('outliersReport').innerHTML = '<p style="color:var(--green)">✅ No significant outliers detected.</p>';
  } else {
    document.getElementById('outliersReport').innerHTML = outEntries.map(([col, info]) => `
      <div class="outlier-row">
        <div class="outlier-col">${col}</div>
        <div class="outlier-severity sev-${info.severity}">${info.severity}</div>
        <div style="font-family:var(--mono);font-size:11px;color:var(--text-dim)">
          IQR: [${fmt(info.iqr_method.lower_bound)}, ${fmt(info.iqr_method.upper_bound)}]
        </div>
        <div class="outlier-count">${info.iqr_method.count} outliers (${info.iqr_method.pct}%)</div>
      </div>`).join('');
  }

  // Anomaly
  const anom = anaData.anomalies || {};
  const ac = anom.anomaly_count || 0;
  document.getElementById('anomalyReport').innerHTML = `
    <div class="anomaly-banner">
      <div class="anomaly-count-big">${ac}</div>
      <div class="anomaly-info">
        <strong style="font-size:16px;color:#fff">Multivariate Anomalies Detected</strong>
        <p>${anom.anomaly_pct || 0}% of records flagged &nbsp;|&nbsp; Method: ${anom.method || 'Isolation Forest'}</p>
        <p>Features used: ${(anom.features_used || []).join(', ') || 'N/A'}</p>
      </div>
    </div>`;
}

// ─── Render: Charts ───────────────────────────────────────────────────────

function renderCharts(vizData) {
  const grid = document.getElementById('chartsGrid');
  const charts = vizData.charts || [];
  document.getElementById('chartsCount').textContent = `${charts.length} charts generated`;

  if (charts.length === 0) {
    grid.innerHTML = '<div class="loader-wrap"><p>No charts generated. Try a dataset with more numeric columns.</p></div>';
    return;
  }

  grid.innerHTML = '';
  charts.forEach((chart, i) => {
    const card = document.createElement('div');
    card.className = 'chart-card';
    const plotId = `plot-${i}`;
    card.innerHTML = `
      <div class="chart-card-title">${chart.title || chart.type}</div>
      <div class="chart-plot" id="${plotId}"></div>`;
    grid.appendChild(card);

    // Render Plotly
    try {
      const fig = chart.figure;
      Plotly.newPlot(plotId, fig.data, {
        ...fig.layout,
        autosize: true,
        responsive: true,
        margin: { l: 50, r: 20, t: 50, b: 50 },
      }, { responsive: true, displaylogo: false });
    } catch (e) {
      document.getElementById(plotId).innerHTML = `<p style="color:var(--text-dim);padding:20px">Chart error: ${e.message}</p>`;
    }
  });
}

// ─── Render: Insights ─────────────────────────────────────────────────────

function renderInsights(insData) {
  // Health ring
  const health = insData.data_health || {};
  const score = health.score || 0;
  const ringFill = document.getElementById('ringFill');
  const circumference = 201;
  const offset = circumference - (score / 100 * circumference);
  setTimeout(() => {
    ringFill.style.strokeDashoffset = offset;
    ringFill.style.stroke = health.color || 'var(--green)';
  }, 200);
  document.getElementById('ringLabel').textContent = score;
  document.getElementById('healthLabel').textContent = `${health.label || 'Calculating'} — Score: ${score}/100`;

  // Insight cards
  const grid = document.getElementById('insightsGrid');
  grid.innerHTML = (insData.insights || []).map((ins, i) => `
    <div class="insight-card" style="animation-delay:${i * 0.05}s">${ins}</div>
  `).join('');

  // Recommendations
  const rGrid = document.getElementById('recommendationsGrid');
  rGrid.innerHTML = (insData.recommendations || []).map(r => `
    <div class="reco-item">
      <div class="reco-icon">→</div>
      <div>${r}</div>
    </div>`).join('');
}

// ─── Query Agent ──────────────────────────────────────────────────────────

function populateSuggestions() {
  const suggestions = [
    'What is the average value?',
    'Show me the distribution',
    'Which column has the most outliers?',
    'Is there a correlation between columns?',
    'Describe the dataset',
    'What are the anomalies?',
    'Show min and max values',
    'Which category appears most?',
  ];
  document.getElementById('qsChips').innerHTML = suggestions.map(s =>
    `<div class="qs-chip" onclick="fillQuery('${s}')">${s}</div>`
  ).join('');
}

function fillQuery(text) {
  document.getElementById('chatInput').value = text;
  document.getElementById('chatInput').focus();
}

function setupChatInput() {
  document.getElementById('chatInput').addEventListener('keydown', e => {
    if (e.key === 'Enter') sendQuery();
  });
}

async function sendQuery() {
  const input = document.getElementById('chatInput');
  const question = input.value.trim();
  if (!question) return;
  if (!SESSION_ID) { showToast('Upload and analyze a dataset first.', 'error'); return; }

  input.value = '';
  addChatMsg(question, 'user');
  const typing = addTypingIndicator();

  try {
    const r = await fetch(`${API}/query`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: SESSION_ID, question }),
    });
    const data = await r.json();
    typing.remove();
    addChatMsg(data.answer, 'agent', data.data);
  } catch (err) {
    typing.remove();
    addChatMsg(`❌ Query failed: ${err.message}`, 'agent');
  }
}

function addChatMsg(text, role, data = null) {
  const win = document.getElementById('chatWindow');
  const div = document.createElement('div');
  div.className = `chat-msg ${role}`;

  let dataHtml = '';
  if (data && Object.keys(data).length > 0) {
    const preview = JSON.stringify(data, null, 2).slice(0, 800);
    dataHtml = `<div class="msg-data">${preview}${preview.length >= 800 ? '\n…(truncated)' : ''}</div>`;
  }

  div.innerHTML = `
    <div class="msg-label">${role === 'user' ? 'YOU' : '⬡ AGENT'}</div>
    <div class="msg-bubble">${text}${dataHtml}</div>`;
  win.appendChild(div);
  win.scrollTop = win.scrollHeight;
  return div;
}

function addTypingIndicator() {
  const win = document.getElementById('chatWindow');
  const div = document.createElement('div');
  div.className = 'chat-msg agent';
  div.innerHTML = `
    <div class="msg-label">⬡ AGENT</div>
    <div class="msg-bubble"><div class="typing-dots"><span></span><span></span><span></span></div></div>`;
  win.appendChild(div);
  win.scrollTop = win.scrollHeight;
  return div;
}

// ─── Report Download ──────────────────────────────────────────────────────

async function downloadReport() {
  if (!SESSION_ID) { showToast('Run analysis first.', 'error'); return; }
  showToast('📄 Generating report…', 'info', 3000);
  try {
    const r = await fetch(`${API}/report`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: SESSION_ID, format: 'html' }),
    });
    const data = await r.json();
    const a = document.createElement('a');
    a.href = `${API}${data.report_url}`;
    a.download = `analysis_report_${SESSION_ID}.html`;
    a.click();
    showToast('✅ Report downloaded!', 'success');
  } catch (err) {
    showToast(`❌ Report failed: ${err.message}`, 'error');
  }
}

// ─── UI Helpers ────────────────────────────────────────────────────────────

function showProgress(show, label = '', pct = 0) {
  const el = document.getElementById('uploadProgress');
  el.style.display = show ? 'block' : 'none';
  if (show) {
    document.getElementById('progressBar').style.width = pct + '%';
    document.getElementById('progressLabel').textContent = label;
  }
}

function showToast(msg, type = 'info', duration = 3500) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.className = `toast ${type} show`;
  clearTimeout(t._timer);
  t._timer = setTimeout(() => t.className = 'toast', duration);
}

function scrollToSection(id) {
  const el = document.getElementById(id);
  if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
  updateNav(id);
}

function updateNav(active) {
  document.querySelectorAll('.nav-link').forEach(el => {
    el.classList.toggle('active', el.dataset.section === active);
  });
}

function fmt(v) {
  if (v === null || v === undefined) return '—';
  if (typeof v === 'number') return Math.abs(v) > 10000 ? v.toExponential(2) : v.toLocaleString(undefined, { maximumFractionDigits: 4 });
  return v;
}

// Nav clicks
document.querySelectorAll('.nav-link').forEach(el => {
  el.addEventListener('click', e => {
    e.preventDefault();
    scrollToSection(el.dataset.section);
  });
});
