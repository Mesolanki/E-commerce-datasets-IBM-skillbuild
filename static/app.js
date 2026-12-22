/* SkillBuild Studio — Polished Interactive Controller */

const state = {
  view: "overview",
  datasets: [],
  presets: [],
  activeDataset: "merged_orders",
  schema: null,
  explorer: { page: 1, pageSize: 25, search: "", sortBy: "", sortDir: "asc", colMode: "compact" },
  lastModel: null,
  activePresetId: null,
  activeMlTab: "charts",
  theme: localStorage.getItem("sb_theme") || "light",
  qaCount: 0,
};

const VIEW_LABELS = {
  overview: "Overview",
  explorer: "Data Explorer",
  eda: "Visual EDA",
  ml: "ML Studio",
  insights: "AI Insights & Q&A",
};

const PALETTE = ["#0f62fe", "#0d9488", "#6d28d9", "#d97706", "#e11d48", "#0284c7", "#16a34a", "#db2777"];

const ICONS = {
  revenue: `<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="12" y1="2" x2="12" y2="22"/><path d="M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/></svg>`,
  trend: `<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="23 6 13.5 15.5 8.5 10.5 1 18"/><polyline points="17 6 23 6 23 12"/></svg>`,
  users: `<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M23 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>`,
  alert: `<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="1 4 1 10 7 10"/><path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10"/></svg>`,
  star: `<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/></svg>`,
  rows: `<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="8" y1="6" x2="21" y2="6"/><line x1="8" y1="12" x2="21" y2="12"/><line x1="8" y1="18" x2="21" y2="18"/><line x1="3" y1="6" x2="3.01" y2="6"/><line x1="3" y1="12" x2="3.01" y2="12"/><line x1="3" y1="18" x2="3.01" y2="18"/></svg>`,
  cols: `<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="3" width="18" height="18" rx="2"/><line x1="9" y1="3" x2="9" y2="21"/><line x1="15" y1="3" x2="15" y2="21"/></svg>`,
  moon: `<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/>`,
  sun: `<circle cx="12" cy="12" r="5"/><line x1="12" y1="1" x2="12" y2="3"/><line x1="12" y1="21" x2="12" y2="23"/><line x1="4.22" y1="4.22" x2="5.64" y2="5.64"/><line x1="18.36" y1="18.36" x2="19.78" y2="19.78"/><line x1="1" y1="12" x2="3" y2="12"/><line x1="21" y1="12" x2="23" y2="12"/>`,
};

// ---------- Helpers ----------

function esc(v) {
  if (v === null || v === undefined) return "";
  return String(v)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function fmtNum(n, decimals = 0) {
  if (n === null || n === undefined || Number.isNaN(Number(n))) return "—";
  return Number(n).toLocaleString("en-GB", { minimumFractionDigits: decimals, maximumFractionDigits: decimals });
}

function fmtBytes(bytes) {
  if (!bytes) return "Virtual";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function toast(msg, type = "info") {
  const c = document.getElementById("toast-container");
  const el = document.createElement("div");
  el.className = `toast ${type}`;
  el.textContent = msg;
  c.appendChild(el);
  setTimeout(() => el.remove(), 3800);
}

async function api(url, opts = {}) {
  const res = await fetch(url, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `Request failed (${res.status})`);
  return data;
}

function applyTheme(theme) {
  state.theme = theme;
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem("sb_theme", theme);
  document.getElementById("theme-label").textContent = theme === "light" ? "Dark Mode" : "Light Mode";
  document.getElementById("theme-icon").innerHTML = theme === "light" ? ICONS.moon : ICONS.sun;
}

function plotlyLayout(extra = {}) {
  const isDark = state.theme === "dark";
  const grid = isDark ? "#233044" : "#eef2f6";
  const text = isDark ? "#cbd5e1" : "#334155";
  const zero = isDark ? "#334155" : "#cbd5e1";

  return {
    autosize: true,
    margin: { t: 28, r: 22, b: 48, l: 54, ...(extra.margin || {}) },
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    colorway: PALETTE,
    font: { family: 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif', color: text, size: 12 },
    hoverlabel: {
      bgcolor: isDark ? "#1e293b" : "#0f172a",
      font: { color: "#f8fafc", size: 12 },
      bordercolor: "transparent",
    },
    xaxis: {
      automargin: true,
      gridcolor: grid,
      zerolinecolor: zero,
      linecolor: grid,
      ...(extra.xaxis || {}),
    },
    yaxis: {
      automargin: true,
      gridcolor: grid,
      zerolinecolor: zero,
      linecolor: grid,
      ...(extra.yaxis || {}),
    },
    ...Object.fromEntries(
      Object.entries(extra).filter(([k]) => !["xaxis", "yaxis", "margin"].includes(k))
    ),
  };
}

const PLOTLY_CFG = { responsive: true, displaylogo: false, modeBarButtonsToRemove: ["lasso2d", "select2d"] };

function resizeVisiblePlots() {
  document.querySelectorAll(".view.active .js-plotly-plot").forEach((el) => {
    try { Plotly.Plots.resize(el); } catch {}
  });
}

function formatSmartCell(col, val) {
  if (val === null || val === undefined || val === "") return '<span class="cell-null">null</span>';
  const c = col.toLowerCase();
  if (c === "order_status") {
    const cls = val === "Delivered" ? "pill-success" : val === "Returned" ? "pill-danger" : "pill-amber";
    return `<span class="pill ${cls}">${esc(val)}</span>`;
  }
  if (c === "is_prime_member") {
    return val === "Yes"
      ? `<span class="pill pill-primary">Prime</span>`
      : `<span class="pill pill-muted">Standard</span>`;
  }
  if (c === "is_returned") {
    return Number(val) === 1
      ? `<span class="pill pill-danger">1 (Returned)</span>`
      : `<span class="pill pill-success">0 (Kept)</span>`;
  }
  if (c === "customer_rating" && !Number.isNaN(Number(val))) {
    return `<span class="cell-num"><strong>${Number(val).toFixed(0)}</strong> ★</span>`;
  }
  if (c.endsWith("_gbp") && !Number.isNaN(Number(val))) {
    return `<span class="cell-num">£${fmtNum(val, 2)}</span>`;
  }
  if (c === "discount_pct" && !Number.isNaN(Number(val))) {
    return Number(val) > 0
      ? `<span class="pill pill-violet">-${Number(val)}%</span>`
      : `<span class="muted">0%</span>`;
  }
  if (typeof val === "number") return `<span class="cell-num">${esc(val)}</span>`;
  return esc(val);
}

function renderSimpleTable(tableEl, rows) {
  const thead = tableEl.querySelector("thead");
  const tbody = tableEl.querySelector("tbody");
  if (!rows || !rows.length) {
    thead.innerHTML = "";
    tbody.innerHTML = '<tr><td class="muted">No rows to display.</td></tr>';
    return;
  }
  const cols = Object.keys(rows[0]);
  thead.innerHTML = `<tr>${cols.map((c) => `<th>${esc(c.replaceAll("_", " "))}</th>`).join("")}</tr>`;
  tbody.innerHTML = rows
    .map((r) => `<tr>${cols.map((c) => `<td>${formatSmartCell(c, r[c])}</td>`).join("")}</tr>`)
    .join("");
}

function mdLight(text) {
  return esc(text)
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/`(.+?)`/g, "<code>$1</code>")
    .replace(/\*(.+?)\*/g, "<em>$1</em>");
}

function highlightPython(code) {
  const escaped = esc(code);
  const kw = /\b(import|from|as|def|return|print|if|else|for|in|True|False|None)\b/g;
  return escaped
    .split("\n")
    .map((line) => {
      if (line.trim().startsWith("#")) return `<span class="tok-cmt">${line}</span>`;
      return line
        .replace(/(&quot;.*?&quot;|&#39;.*?&#39;)/g, '<span class="tok-str">$1</span>')
        .replace(kw, '<span class="tok-kw">$1</span>')
        .replace(/\b(\d+(?:\.\d+)?)\b/g, '<span class="tok-num">$1</span>');
    })
    .join("\n");
}

function closeMobileSidebar() {
  document.getElementById("sidebar").classList.remove("open");
  document.getElementById("sidebar-backdrop").classList.add("hidden");
}

// ---------- Navigation & Dataset ----------

function switchView(view) {
  state.view = view;
  closeMobileSidebar();
  document.querySelectorAll(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.view === view));
  document.querySelectorAll(".view").forEach((s) => s.classList.toggle("active", s.id === `view-${view}`));
  const label = VIEW_LABELS[view] || "Studio";
  document.getElementById("page-title").textContent = label;
  document.getElementById("breadcrumb-view").textContent = label;

  if (view === "overview") loadOverview();
  if (view === "explorer") loadExplorer();
  if (view === "eda") { setupEdaControls(); setTimeout(renderEdaChart, 30); }
  if (view === "ml") setupMlControls();
  if (view === "insights") loadInsights();

  setTimeout(resizeVisiblePlots, 90);
}

async function selectDataset(name, skipReloadView = false) {
  state.activeDataset = name;
  state.explorer.page = 1;
  state.explorer.sortBy = "";
  document.getElementById("global-dataset-select").value = name;
  document.getElementById("btn-download-csv").href = `/api/datasets/${encodeURIComponent(name)}/download`;
  document.getElementById("btn-export-clean").href = `/api/datasets/${encodeURIComponent(name)}/download?drop_na=true&drop_dupes=true`;

  try {
    state.schema = await api(`/api/datasets/${encodeURIComponent(name)}/schema`);
    document.getElementById("dataset-badge").textContent = `${name} · ${fmtNum(state.schema.rows)} × ${state.schema.columns_count}`;
    document.getElementById("sidebar-ds-stats").innerHTML = `
      <span class="mini-stat">${fmtNum(state.schema.rows)} rows</span>
      <span class="mini-stat">${state.schema.columns_count} cols</span>
      <span class="mini-stat">${state.schema.duplicate_rows} dupes</span>
    `;
    const edaPill = document.getElementById("eda-chart-ds-pill");
    if (edaPill) edaPill.textContent = name;
    document.querySelectorAll(".dataset-card").forEach((c) => c.classList.toggle("active-ds", c.dataset.ds === name));

    if (!skipReloadView) {
      if (state.view === "explorer") loadExplorer();
      if (state.view === "eda") { setupEdaControls(); renderEdaChart(); }
      if (state.view === "ml") setupMlControls();
      if (state.view === "insights") loadInsights();
    }
  } catch (err) {
    toast(err.message, "error");
  }
}

// ---------- Overview ----------

async function loadDatasetsList() {
  const data = await api("/api/datasets");
  state.datasets = data.datasets || [];
  state.presets = data.presets || [];
  if (!state.datasets.some((d) => d.name === state.activeDataset) && state.datasets.length) {
    state.activeDataset = state.datasets[0].name;
  }

  const sel = document.getElementById("global-dataset-select");
  sel.innerHTML = state.datasets
    .map((d) => `<option value="${esc(d.name)}">${esc(d.label)} (${fmtNum(d.rows)})</option>`)
    .join("");
  sel.value = state.activeDataset;

  const grid = document.getElementById("datasets-grid");
  grid.innerHTML = state.datasets
    .map(
      (d) => `
      <div class="dataset-card ${d.name === state.activeDataset ? "active-ds" : ""}" data-ds="${esc(d.name)}">
        <div class="card-head">
          <h3>${esc(d.label)}</h3>
          <span class="pill ${d.is_virtual ? "pill-teal" : "pill-muted"}">${d.is_virtual ? "ML Ready" : fmtBytes(d.size_bytes)}</span>
        </div>
        <p class="card-desc">${esc(d.description)}</p>
        <div class="meta-row">
          <span><strong>${fmtNum(d.rows)}</strong> rows</span>
          <span><strong>${d.columns}</strong> cols</span>
          <span><strong>${d.missing_pct}%</strong> missing</span>
          <span><strong>${d.numeric_columns}</strong> num</span>
        </div>
        <div class="card-actions">
          <button class="btn btn-secondary btn-sm" data-open-explorer="${esc(d.name)}">Explore</button>
          <button class="btn btn-primary btn-sm" data-open-ml="${esc(d.name)}">Train ML</button>
        </div>
      </div>`
    )
    .join("");

  grid.querySelectorAll("[data-open-explorer]").forEach((b) =>
    b.addEventListener("click", async () => { await selectDataset(b.dataset.openExplorer, true); switchView("explorer"); })
  );
  grid.querySelectorAll("[data-open-ml]").forEach((b) =>
    b.addEventListener("click", async () => { await selectDataset(b.dataset.openMl, true); switchView("ml"); })
  );

  renderPresets();
}

function renderPresets() {
  const html = state.presets
    .map((p) => {
      const cls = p.task === "regression" ? "preset-regression" : p.task === "clustering" ? "preset-clustering" : "";
      const pill = p.task === "regression" ? "pill-teal" : p.task === "clustering" ? "pill-violet" : "pill-primary";
      return `
        <div class="preset-card ${cls}">
          <div class="card-head">
            <h3>${esc(p.title)}</h3>
            <span class="pill ${pill}">${esc(p.badge)}</span>
          </div>
          <p class="card-desc">${esc(p.description)}</p>
          <div class="card-actions">
            <button class="btn btn-primary btn-sm" data-preset="${esc(p.id)}">Launch &amp; Train →</button>
          </div>
        </div>`;
    })
    .join("");
  document.getElementById("presets-grid").innerHTML = html;

  document.getElementById("ml-inline-presets").innerHTML = state.presets
    .map((p) => `<button class="btn btn-secondary btn-sm" data-preset="${esc(p.id)}">${esc(p.title)}</button>`)
    .join("");

  const topRecipes = document.getElementById("ml-top-recipes");
  if (topRecipes) {
    topRecipes.innerHTML = state.presets
      .map((p) => {
        const kind = p.task === "regression" ? "reg" : p.task === "clustering" ? "clu" : "cls";
        const active = state.activePresetId === p.id ? "active" : "";
        return `<button type="button" class="recipe-pill ${kind} ${active}" data-preset="${esc(p.id)}"><span class="recipe-dot"></span><span>${esc(p.title)}</span></button>`;
      })
      .join("");
  }

  document.querySelectorAll("[data-preset]").forEach((b) =>
    b.addEventListener("click", () => launchPreset(b.dataset.preset))
  );
}

function setMlTaskTab(task) {
  document.getElementById("ml-task").value = task;
  document.querySelectorAll("#ml-task-tabs .seg-btn").forEach((b) =>
    b.classList.toggle("active", b.dataset.task === task)
  );
}

function switchMlResultTab(tab) {
  state.activeMlTab = tab;
  document.querySelectorAll("#ml-result-tabs .subtab").forEach((b) =>
    b.classList.toggle("active", b.dataset.mltab === tab)
  );
  ["charts", "predict", "table", "code"].forEach((t) => {
    const el = document.getElementById(`ml-panel-${t}`);
    if (el) el.classList.toggle("hidden", t !== tab);
  });
  if (tab === "charts") setTimeout(resizeVisiblePlots, 60);
}

async function launchPreset(presetId) {
  const preset = state.presets.find((p) => p.id === presetId);
  if (!preset) return;
  state.activePresetId = presetId;
  document.querySelectorAll("#ml-top-recipes .recipe-pill").forEach((b) =>
    b.classList.toggle("active", b.dataset.preset === presetId)
  );
  await selectDataset(preset.dataset, true);
  switchView("ml");
  setupMlControls();
  setMlTaskTab(preset.task);
  refreshMlTaskUI();
  document.getElementById("ml-algorithm").value = preset.algorithm;
  if (preset.target) document.getElementById("ml-target").value = preset.target;
  if (preset.n_clusters) {
    document.getElementById("ml-clusters").value = preset.n_clusters;
    document.getElementById("ml-clusters-val").textContent = preset.n_clusters;
  }
  document.querySelectorAll("#ml-features-list input[type=checkbox]").forEach((cb) => {
    cb.checked = preset.features.includes(cb.value);
  });
  updateFeatureCount();
  await trainModel();
}

async function loadOverview() {
  try {
    const ov = await api("/api/overview");
    const kpiGrid = document.getElementById("kpi-grid");
    const wrap = document.getElementById("overview-charts-wrap");
    if (!ov.has_ecommerce) {
      wrap.classList.add("hidden");
      kpiGrid.innerHTML = `<div class="kpi-card"><div class="kpi-label">Datasets Ready</div><div class="kpi-value">${state.datasets.length}</div></div>`;
      return;
    }
    const k = ov.kpis;
    kpiGrid.innerHTML = `
      <div class="kpi-card">
        <div class="kpi-top"><span class="kpi-label">Total Revenue</span><span class="kpi-icon">${ICONS.revenue}</span></div>
        <div class="kpi-value">£${fmtNum(k.total_revenue_gbp, 0)}</div>
        <div class="kpi-sub">${fmtNum(k.unique_orders)} orders · ${fmtNum(k.line_items)} items</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-top"><span class="kpi-label">Net Profit</span><span class="kpi-icon teal">${ICONS.trend}</span></div>
        <div class="kpi-value">£${fmtNum(k.total_profit_gbp, 0)}</div>
        <div class="kpi-sub">${k.profit_margin_pct}% gross margin</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-top"><span class="kpi-label">Customers</span><span class="kpi-icon violet">${ICONS.users}</span></div>
        <div class="kpi-value">${fmtNum(k.unique_customers)}</div>
        <div class="kpi-sub">${k.prime_share_pct}% Prime order share</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-top"><span class="kpi-label">Return Rate</span><span class="kpi-icon amber">${ICONS.alert}</span></div>
        <div class="kpi-value">${k.return_rate_pct}%</div>
        <div class="kpi-sub">Binary target ready for ML</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-top"><span class="kpi-label">Avg Rating</span><span class="kpi-icon">${ICONS.star}</span></div>
        <div class="kpi-value">${k.avg_rating ?? "—"} <span style="font-size:17px;color:#f59e0b">★</span></div>
        <div class="kpi-sub">Post-delivery review score</div>
      </div>
    `;

    wrap.classList.remove("hidden");

    Plotly.newPlot(
      "ov-chart-monthly",
      [
        { x: ov.monthly.labels, y: ov.monthly.revenue, name: "Revenue", type: "scatter", mode: "lines+markers", line: { color: "#0f62fe", width: 2.8, shape: "spline" }, fill: "tozeroy", fillcolor: "rgba(15,98,254,0.08)", hovertemplate: "£%{y:,.0f}<extra>Revenue</extra>" },
        { x: ov.monthly.labels, y: ov.monthly.profit, name: "Net Profit", type: "scatter", mode: "lines+markers", line: { color: "#0d9488", width: 2.6, shape: "spline" }, hovertemplate: "£%{y:,.0f}<extra>Profit</extra>" },
      ],
      plotlyLayout({ legend: { orientation: "h", y: 1.16, x: 0 }, yaxis: { tickprefix: "£" }, hovermode: "x unified" }),
      PLOTLY_CFG
    );

    Plotly.newPlot(
      "ov-chart-category",
      [
        { x: ov.categories.labels, y: ov.categories.revenue, name: "Revenue", type: "bar", marker: { color: "#0f62fe" }, hovertemplate: "£%{y:,.0f}<extra>Revenue</extra>" },
        { x: ov.categories.labels, y: ov.categories.profit, name: "Profit", type: "bar", marker: { color: "#0d9488" }, hovertemplate: "£%{y:,.0f}<extra>Profit</extra>" },
      ],
      plotlyLayout({ barmode: "group", legend: { orientation: "h", y: 1.16, x: 0 }, yaxis: { tickprefix: "£" }, margin: { b: 64 } }),
      PLOTLY_CFG
    );

    Plotly.newPlot(
      "ov-chart-returns",
      [
        {
          x: ov.categories.labels,
          y: ov.categories.return_rate,
          type: "bar",
          marker: { color: "#6d28d9" },
          text: ov.categories.return_rate.map((v) => `${v}%`),
          textposition: "outside",
          cliponaxis: false,
          hovertemplate: "%{x}: %{y:.2f}%<extra></extra>",
        },
      ],
      plotlyLayout({ yaxis: { ticksuffix: "%", rangemode: "tozero" }, margin: { t: 32, b: 64 } }),
      PLOTLY_CFG
    );

    Plotly.newPlot(
      "ov-chart-region",
      [
        {
          y: [...ov.regions.labels].reverse(),
          x: [...ov.regions.revenue].reverse(),
          type: "bar",
          orientation: "h",
          marker: { color: "#0284c7" },
          hovertemplate: "%{y}: £%{x:,.0f}<extra></extra>",
        },
      ],
      plotlyLayout({ xaxis: { tickprefix: "£" }, margin: { t: 18, l: 118, b: 42 } }),
      PLOTLY_CFG
    );
  } catch (err) {
    toast(err.message, "error");
  }
}

// ---------- Data Explorer ----------

async function loadExplorer() {
  if (!state.schema) return;
  const s = state.schema;
  const totalCells = s.rows * s.columns_count || 1;
  const missCells = s.columns.reduce((acc, c) => acc + c.missing, 0);
  document.getElementById("explorer-stats").innerHTML = `
    <div class="kpi-card"><div class="kpi-top"><span class="kpi-label">Rows</span><span class="kpi-icon">${ICONS.rows}</span></div><div class="kpi-value">${fmtNum(s.rows)}</div></div>
    <div class="kpi-card"><div class="kpi-top"><span class="kpi-label">Columns</span><span class="kpi-icon teal">${ICONS.cols}</span></div><div class="kpi-value">${s.columns_count}</div></div>
    <div class="kpi-card"><div class="kpi-top"><span class="kpi-label">Missing Cells</span><span class="kpi-icon amber">${ICONS.alert}</span></div><div class="kpi-value">${fmtNum(missCells)}</div><div class="kpi-sub">${((missCells / totalCells) * 100).toFixed(2)}% of total cells</div></div>
    <div class="kpi-card"><div class="kpi-top"><span class="kpi-label">Duplicate Rows</span><span class="kpi-icon violet">${ICONS.rows}</span></div><div class="kpi-value">${fmtNum(s.duplicate_rows)}</div></div>
  `;

  // Rich Column Profile with completeness fill-bar (zero horizontal scroll)
  const profPanel = document.getElementById("column-profile-panel");
  profPanel.innerHTML = `
    <div class="table-wrap">
      <table class="data-table table-wrap-cells">
        <thead><tr><th>Column</th><th>Type</th><th>Completeness</th><th>Unique</th><th>Summary</th><th>Description</th></tr></thead>
        <tbody>
          ${s.columns
            .map((c) => {
              const fillPct = Math.max(0, 100 - c.missing_pct);
              const kindPill = c.kind === "numeric" ? "pill-primary" : c.kind === "date" ? "pill-violet" : "pill-muted";
              const summary =
                c.kind === "numeric" && c.mean !== undefined
                  ? `mean ${c.mean} · ${c.min}–${c.max}`
                  : (c.top_values || []).slice(0, 2).map((t) => `${esc(t.value)} (${t.count})`).join(", ");
              return `
                <tr>
                  <td><strong>${esc(c.name)}</strong></td>
                  <td><span class="pill ${kindPill}">${esc(c.kind)}</span></td>
                  <td>
                    <div class="fill-bar-wrap">
                      <div class="fill-bar"><span style="width:${fillPct}%;background:${fillPct < 80 ? "#d97706" : "#0d9488"}"></span></div>
                      <span class="cell-num">${fillPct.toFixed(0)}%</span>
                    </div>
                  </td>
                  <td class="cell-num">${fmtNum(c.unique)}</td>
                  <td class="muted">${summary || "—"}</td>
                  <td class="muted">${esc(c.description || "—")}</td>
                </tr>`;
            })
            .join("")}
        </tbody>
      </table>
    </div>`;

  const q = new URLSearchParams({
    page: state.explorer.page,
    page_size: state.explorer.pageSize,
    search: state.explorer.search,
    sort_by: state.explorer.sortBy,
    sort_dir: state.explorer.sortDir,
  });

  try {
    const data = await api(`/api/datasets/${encodeURIComponent(state.activeDataset)}/preview?${q}`);
    const tableEl = document.getElementById("explorer-table");
    const tableWrap = tableEl.parentElement;
    const thead = tableEl.querySelector("thead");
    const tbody = tableEl.querySelector("tbody");

    // In compact mode, show up to 8 key columns so Explorer fits screen with zero horizontal scroll.
    const preferred = [
      "order_id", "order_date", "customer_name", "region", "is_prime_member",
      "category", "quantity", "total_revenue_gbp", "net_profit_gbp", "order_status", "customer_rating",
    ];
    let displayCols = data.columns;
    const isCompact = state.explorer.colMode === "compact" && data.columns.length > 8;
    if (isCompact) {
      const picked = preferred.filter((c) => data.columns.includes(c));
      displayCols = picked.length >= 5 ? picked.slice(0, 8) : data.columns.slice(0, 8);
    }
    tableEl.classList.toggle("compact-fit", isCompact);
    tableWrap.classList.toggle("allow-x", !isCompact && data.columns.length > 8);

    thead.innerHTML = `<tr>${displayCols
      .map((c) => {
        const arrow = state.explorer.sortBy === c ? (state.explorer.sortDir === "asc" ? " ▲" : " ▼") : "";
        return `<th data-sort="${esc(c)}" title="${esc(c)}">${esc(c.replaceAll("_", " "))}${arrow}</th>`;
      })
      .join("")}</tr>`;

    thead.querySelectorAll("th").forEach((th) =>
      th.addEventListener("click", () => {
        const col = th.dataset.sort;
        if (state.explorer.sortBy === col) {
          state.explorer.sortDir = state.explorer.sortDir === "asc" ? "desc" : "asc";
        } else {
          state.explorer.sortBy = col;
          state.explorer.sortDir = "asc";
        }
        state.explorer.page = 1;
        loadExplorer();
      })
    );

    tbody.innerHTML = data.rows.length
      ? data.rows.map((r) => `<tr>${displayCols.map((c) => `<td>${formatSmartCell(c, r[c])}</td>`).join("")}</tr>`).join("")
      : `<tr><td colspan="${displayCols.length}" class="muted" style="text-align:center;padding:28px;">No matching rows found.</td></tr>`;

    const hiddenNote = isCompact ? ` · showing ${displayCols.length} of ${data.columns.length} cols` : "";
    document.getElementById("explorer-page-info").textContent =
      `Page ${data.page} of ${data.total_pages} · ${fmtNum(data.total_filtered)} rows${hiddenNote}`;
    document.getElementById("btn-prev-page").disabled = data.page <= 1;
    document.getElementById("btn-next-page").disabled = data.page >= data.total_pages;
  } catch (err) {
    toast(err.message, "error");
  }
}

// ---------- Visual EDA ----------

function setEdaChartType(type) {
  document.getElementById("eda-type").value = type;
  document.querySelectorAll("#eda-type-cards .ctype-card").forEach((b) =>
    b.classList.toggle("active", b.dataset.ctype === type)
  );
  refreshEdaFieldVisibility();
}

function setupEdaControls() {
  if (!state.schema) return;
  const cols = state.schema.columns;
  const numCols = cols.filter((c) => c.kind === "numeric").map((c) => c.name);
  const allCols = cols.map((c) => c.name);
  const catCols = cols.filter((c) => c.kind === "categorical" || c.kind === "boolean").map((c) => c.name);

  const fill = (id, list, addNone = false) => {
    const el = document.getElementById(id);
    const prev = el.value;
    el.innerHTML = (addNone ? '<option value="">None</option>' : "") + list.map((c) => `<option value="${esc(c)}">${esc(c)}</option>`).join("");
    if (list.includes(prev)) el.value = prev;
  };

  fill("eda-x", allCols);
  fill("eda-y", numCols, true);
  fill("eda-color", catCols, true);

  if (allCols.includes("total_revenue_gbp")) {
    setEdaChartType("bar");
    document.getElementById("eda-x").value = allCols.includes("category") ? "category" : catCols[0] || allCols[0];
    document.getElementById("eda-y").value = "total_revenue_gbp";
  } else if (numCols.length) {
    setEdaChartType("histogram");
    document.getElementById("eda-x").value = numCols[0];
  }

  const presets = [];
  if (allCols.includes("order_date") && numCols.includes("total_revenue_gbp")) {
    presets.push({ label: "Weekly Revenue", type: "timeseries", x: "order_date", y: "total_revenue_gbp", agg: "sum" });
  }
  if (allCols.includes("category") && numCols.includes("net_profit_gbp")) {
    presets.push({ label: "Profit by Category", type: "bar", x: "category", y: "net_profit_gbp", agg: "sum" });
  }
  if (allCols.includes("discount_pct") && numCols.includes("net_profit_gbp")) {
    presets.push({ label: "Discount vs Profit", type: "scatter", x: "discount_pct", y: "net_profit_gbp", color: allCols.includes("category") ? "category" : "" });
  }
  if (allCols.includes("shipping_mode") && numCols.includes("total_revenue_gbp")) {
    presets.push({ label: "Value by Shipping", type: "box", x: "shipping_mode", y: "total_revenue_gbp" });
  }
  if (numCols.length >= 2) {
    presets.push({ label: "Correlations", type: "correlation" });
  }

  const chips = document.getElementById("eda-quick-chips");
  chips.innerHTML = presets.map((p, i) => `<button type="button" class="chip" data-eda-chip="${i}">${esc(p.label)}</button>`).join("");
  chips.querySelectorAll("[data-eda-chip]").forEach((b) =>
    b.addEventListener("click", () => {
      const p = presets[Number(b.dataset.edaChip)];
      setEdaChartType(p.type);
      if (p.x) document.getElementById("eda-x").value = p.x;
      if (p.y) document.getElementById("eda-y").value = p.y;
      if (p.color !== undefined) document.getElementById("eda-color").value = p.color;
      if (p.agg) document.getElementById("eda-agg").value = p.agg;
      renderEdaChart();
    })
  );
}

function refreshEdaFieldVisibility() {
  const t = document.getElementById("eda-type").value;
  document.getElementById("eda-x-wrap").classList.toggle("hidden", t === "correlation");
  document.getElementById("eda-y-wrap").classList.toggle("hidden", t === "histogram" || t === "correlation");
  document.getElementById("eda-color-wrap").classList.toggle("hidden", t !== "scatter");
  document.getElementById("eda-agg-wrap").classList.toggle("hidden", t !== "bar" && t !== "timeseries");
}

async function renderEdaChart() {
  const payload = {
    dataset: state.activeDataset,
    chart_type: document.getElementById("eda-type").value,
    x: document.getElementById("eda-x").value || null,
    y: document.getElementById("eda-y").value || null,
    color: document.getElementById("eda-color").value || null,
    agg: document.getElementById("eda-agg").value || "sum",
  };
  try {
    const res = await api("/api/charts", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const titleEl = document.getElementById("eda-chart-title");
    const target = "eda-plot";

    if (res.chart_type === "histogram") {
      titleEl.textContent = `Distribution of ${res.x_label}`;
      Plotly.newPlot(target, [{ x: res.values, type: "histogram", marker: { color: "#0f62fe", opacity: 0.88 } }], plotlyLayout({ xaxis: { title: res.x_label }, yaxis: { title: "Frequency" } }), PLOTLY_CFG);
    } else if (res.chart_type === "bar") {
      titleEl.textContent = `${res.y_label} by ${res.x_label}`;
      Plotly.newPlot(target, [{ x: res.labels, y: res.values, type: "bar", marker: { color: "#0f62fe" } }], plotlyLayout({ xaxis: { title: res.x_label }, yaxis: { title: res.y_label }, margin: { b: 70 } }), PLOTLY_CFG);
    } else if (res.chart_type === "box") {
      titleEl.textContent = `${res.y_label} by ${res.x_label}`;
      Plotly.newPlot(target, res.series.map((s) => ({ y: s.values, name: s.name, type: "box", boxmean: true })), plotlyLayout({ yaxis: { title: res.y_label }, showlegend: false, margin: { b: 64 } }), PLOTLY_CFG);
    } else if (res.chart_type === "scatter") {
      titleEl.textContent = `${res.y_label} vs ${res.x_label}`;
      let traces = [];
      if (res.color) {
        const groups = {};
        res.color.forEach((g, idx) => {
          if (!groups[g]) groups[g] = { x: [], y: [] };
          groups[g].x.push(res.x[idx]);
          groups[g].y.push(res.y[idx]);
        });
        traces = Object.entries(groups).slice(0, 12).map(([name, pts]) => ({ x: pts.x, y: pts.y, name, mode: "markers", type: "scatter", marker: { size: 6.5, opacity: 0.78 } }));
      } else {
        traces = [{ x: res.x, y: res.y, mode: "markers", type: "scatter", marker: { size: 6.5, color: "#0f62fe", opacity: 0.65 } }];
      }
      Plotly.newPlot(target, traces, plotlyLayout({ xaxis: { title: res.x_label }, yaxis: { title: res.y_label }, legend: { orientation: "h", y: 1.12 } }), PLOTLY_CFG);
    } else if (res.chart_type === "timeseries") {
      titleEl.textContent = `${res.y_label} over ${res.x_label}`;
      Plotly.newPlot(target, [{ x: res.dates, y: res.values, type: "scatter", mode: "lines+markers", line: { color: "#0d9488", width: 2.8, shape: "spline" }, fill: "tozeroy", fillcolor: "rgba(13,148,136,0.12)" }], plotlyLayout({ xaxis: { title: res.x_label }, yaxis: { title: res.y_label }, hovermode: "x unified" }), PLOTLY_CFG);
    } else if (res.chart_type === "correlation") {
      titleEl.textContent = `Correlation Matrix (${state.activeDataset})`;
      Plotly.newPlot(target, [{ z: res.z, x: res.labels, y: res.labels, type: "heatmap", colorscale: "RdBu", zmin: -1, zmax: 1, text: res.z.map((r) => r.map((v) => v.toFixed(2))), texttemplate: "%{text}", hoverongaps: false }], plotlyLayout({ margin: { t: 24, r: 20, b: 100, l: 120 } }), PLOTLY_CFG);
    }
  } catch (err) {
    toast(err.message, "error");
  }
}

// ---------- ML Studio ----------

function setupMlControls() {
  if (!state.schema) return;
  const cols = state.schema.columns;
  const targetEl = document.getElementById("ml-target");
  targetEl.innerHTML = cols.map((c) => `<option value="${esc(c.name)}">${esc(c.name)} (${c.kind})</option>`).join("");
  if (cols.some((c) => c.name === "is_returned")) targetEl.value = "is_returned";
  refreshMlTaskUI();
  renderFeatureChecklist();
  autoSelectFeatures();
}

function refreshMlTaskUI() {
  if (!state.schema) return;
  const task = document.getElementById("ml-task").value;
  document.getElementById("ml-algorithm").innerHTML = (state.schema.algorithms[task] || [])
    .map((a) => `<option value="${esc(a.id)}">${esc(a.label)}</option>`)
    .join("");
  document.getElementById("ml-target-wrap").classList.toggle("hidden", task === "clustering");
  document.getElementById("ml-split-wrap").classList.toggle("hidden", task === "clustering");
  document.getElementById("ml-clusters-wrap").classList.toggle("hidden", task !== "clustering");

  const targetEl = document.getElementById("ml-target");
  if (task === "classification" && state.schema.columns.some((c) => c.name === "is_returned")) {
    targetEl.value = "is_returned";
  } else if (task === "regression" && state.schema.columns.some((c) => c.name === "customer_rating")) {
    targetEl.value = "customer_rating";
  }
}

function renderFeatureChecklist() {
  if (!state.schema) return;
  const target = document.getElementById("ml-target").value;
  const task = document.getElementById("ml-task").value;
  const list = document.getElementById("ml-features-list");
  list.innerHTML = state.schema.columns
    .filter((c) => task === "clustering" || c.name !== target)
    .map(
      (c) => `
      <label class="feat-item" data-fname="${esc(c.name.toLowerCase())}" title="${esc(c.name)}">
        <span class="feat-left">
          <input type="checkbox" value="${esc(c.name)}" />
          <span class="feat-name">${esc(c.name)}</span>
        </span>
        <span class="feat-kind">${esc(c.kind.slice(0, 3))}</span>
      </label>`
    )
    .join("");
  list.querySelectorAll("input[type=checkbox]").forEach((cb) => cb.addEventListener("change", updateFeatureCount));
  updateFeatureCount();
}

function autoSelectFeatures() {
  if (!state.schema) return;
  const task = document.getElementById("ml-task").value;
  const target = document.getElementById("ml-target").value;
  const skip = new Set([
    target, "order_item_id", "order_id", "customer_id", "product_id", "customer_name", "product_name",
    "order_date", "account_created_date", "order_year_month", "order_status", "is_returned",
  ]);
  if (target === "net_profit_gbp") {
    skip.add("total_revenue_gbp"); skip.add("total_cost_gbp"); skip.add("profit_margin_pct");
  }
  document.querySelectorAll("#ml-features-list input[type=checkbox]").forEach((cb) => {
    const col = state.schema.columns.find((c) => c.name === cb.value);
    if (!col) return;
    cb.checked = task === "clustering"
      ? col.kind === "numeric" && !skip.has(cb.value) && !cb.value.includes("rating") && !cb.value.includes("review")
      : !skip.has(cb.value) && col.unique < 300;
  });
  updateFeatureCount();
}

function updateFeatureCount() {
  document.getElementById("ml-feat-count").textContent =
    document.querySelectorAll("#ml-features-list input[type=checkbox]:checked").length;
}

function metricTile(label, value, pct = null) {
  const bar = pct !== null
    ? `<div class="metric-meter"><span style="width:${Math.max(0, Math.min(100, pct))}%"></span></div>`
    : "";
  return `<div class="metric-tile"><div class="metric-tile-label">${esc(label)}</div><div class="metric-tile-val">${esc(value)}</div>${bar}</div>`;
}

async function trainModel() {
  const btn = document.getElementById("btn-train-model");
  const task = document.getElementById("ml-task").value;
  const features = [...document.querySelectorAll("#ml-features-list input[type=checkbox]:checked")].map((c) => c.value);
  if (!features.length) {
    toast("Please select at least one feature column.", "error");
    return;
  }

  document.getElementById("ml-empty-state").classList.add("hidden");
  document.getElementById("ml-results-body").classList.add("hidden");
  document.getElementById("ml-loading").classList.remove("hidden");
  btn.disabled = true;

  try {
    const res = await api("/api/ml/train", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        dataset: state.activeDataset,
        task,
        algorithm: document.getElementById("ml-algorithm").value,
        target: task === "clustering" ? null : document.getElementById("ml-target").value,
        features,
        test_size: Number(document.getElementById("ml-test-size").value),
        impute_strategy: document.getElementById("ml-impute").value,
        scale_numeric: document.getElementById("ml-scale").checked,
        n_clusters: Number(document.getElementById("ml-clusters").value),
      }),
    });
    state.lastModel = res;
    renderMlResults(res);
    toast(`${res.algorithm_label} trained successfully!`, "success");
  } catch (err) {
    document.getElementById("ml-empty-state").classList.remove("hidden");
    toast(err.message, "error");
  } finally {
    document.getElementById("ml-loading").classList.add("hidden");
    btn.disabled = false;
  }
}

function renderMlResults(res) {
  document.getElementById("ml-empty-state").classList.add("hidden");
  document.getElementById("ml-results-body").classList.remove("hidden");

  document.getElementById("ml-result-title").textContent = res.algorithm_label;
  document.getElementById("ml-result-meta").textContent =
    res.task === "clustering"
      ? `${res.dataset} · ${fmtNum(res.rows_used)} rows · ${res.features.length} features`
      : `${res.dataset} · target: ${res.target} · ${fmtNum(res.train_size)} train / ${fmtNum(res.test_size)} test rows`;
  document.getElementById("ml-result-badge").textContent = `${res.task.toUpperCase()} · READY`;

  const m = res.metrics;
  const mg = document.getElementById("ml-metrics-grid");
  if (res.task === "classification") {
    mg.innerHTML =
      metricTile("Accuracy", `${(m.accuracy * 100).toFixed(1)}%`, m.accuracy * 100) +
      metricTile("Precision (wtd)", `${(m.precision * 100).toFixed(1)}%`, m.precision * 100) +
      metricTile("Recall (wtd)", `${(m.recall * 100).toFixed(1)}%`, m.recall * 100) +
      metricTile("F1 Score (wtd)", `${(m.f1_score * 100).toFixed(1)}%`, m.f1_score * 100) +
      (m.roc_auc !== null ? metricTile("ROC AUC", m.roc_auc.toFixed(3), m.roc_auc * 100) : "");
  } else if (res.task === "regression") {
    mg.innerHTML =
      metricTile("R² Score", m.r2_score.toFixed(4), Math.max(0, m.r2_score * 100)) +
      metricTile("RMSE", fmtNum(m.rmse, 3)) +
      metricTile("MAE", fmtNum(m.mae, 3));
  } else {
    mg.innerHTML =
      metricTile("Clusters (k)", m.clusters) +
      metricTile("Silhouette", m.silhouette_score ?? "—", m.silhouette_score ? ((m.silhouette_score + 1) / 2) * 100 : null) +
      metricTile("Inertia", fmtNum(m.inertia, 1)) +
      metricTile("2D PCA Var", `${m.pca_variance_pct}%`, m.pca_variance_pct);
  }

  const cg = document.getElementById("ml-charts-grid");
  cg.innerHTML = "";
  const addChart = (id, title, span2 = false) => {
    const div = document.createElement("div");
    div.className = `card chart-card${span2 ? " chart-span-2" : ""}`;
    div.innerHTML = `<div class="card-title-row"><span class="card-title">${esc(title)}</span></div><div id="${id}" class="plot-box${span2 ? " plot-box-wide" : ""}"></div>`;
    cg.appendChild(div);
  };

  const shortFeat = (s) => (s.length > 34 ? `${s.slice(0, 32)}…` : s);
  const hasTable = res.task === "classification" || res.task === "clustering";
  const hasPredict = Boolean(res.model_id && res.prediction_schema?.length);
  document.getElementById("mltab-btn-table").classList.toggle("hidden", !hasTable);
  document.getElementById("mltab-btn-predict").classList.toggle("hidden", !hasPredict);

  if (res.task === "classification") {
    addChart("ml-plot-cm", "Confusion Matrix");
    Plotly.newPlot("ml-plot-cm", [{ z: res.confusion_matrix, x: res.classes.map((c) => `Pred ${c}`), y: res.classes.map((c) => `True ${c}`), type: "heatmap", colorscale: "Blues", text: res.confusion_matrix.map((r) => r.map(String)), texttemplate: "%{text}", showscale: false }], plotlyLayout({ margin: { t: 20, l: 74, b: 48 }, yaxis: { autorange: "reversed" } }), PLOTLY_CFG);

    if (res.roc_curve) {
      addChart("ml-plot-roc", `ROC Curve (AUC = ${res.roc_curve.auc})`);
      Plotly.newPlot("ml-plot-roc", [
        { x: res.roc_curve.fpr, y: res.roc_curve.tpr, name: "Model", type: "scatter", mode: "lines", line: { color: "#0f62fe", width: 2.6 }, fill: "tozeroy", fillcolor: "rgba(15,98,254,0.08)" },
        { x: [0, 1], y: [0, 1], name: "Random", type: "scatter", mode: "lines", line: { color: "#94a3b8", dash: "dash" } },
      ], plotlyLayout({ xaxis: { title: "False Positive Rate" }, yaxis: { title: "True Positive Rate" }, legend: { orientation: "h", y: 1.15 } }), PLOTLY_CFG);
    }

    if (res.feature_importance?.length) {
      addChart("ml-plot-imp", `Top Feature Drivers (${res.feature_importance[0].metric})`, true);
      const fi = [...res.feature_importance].slice(0, 12).reverse();
      Plotly.newPlot("ml-plot-imp", [{ x: fi.map((f) => f.importance), y: fi.map((f) => shortFeat(f.feature)), customdata: fi.map((f) => f.feature), hovertemplate: "%{customdata}: %{x:.4f}<extra></extra>", type: "bar", orientation: "h", marker: { color: "#0d9488" } }], plotlyLayout({ margin: { t: 18, l: 190, b: 40, r: 24 } }), PLOTLY_CFG);
    }

    document.getElementById("ml-table-title").textContent = "Classification Report";
    renderSimpleTable(document.getElementById("ml-detail-table"), res.classification_report);
  } else if (res.task === "regression") {
    addChart("ml-plot-avp", "Actual vs Predicted");
    const avp = res.actual_vs_predicted;
    const minV = Math.min(...avp.actual, ...avp.predicted);
    const maxV = Math.max(...avp.actual, ...avp.predicted);
    Plotly.newPlot("ml-plot-avp", [
      { x: avp.actual, y: avp.predicted, mode: "markers", type: "scatter", name: "Predictions", marker: { color: "#0f62fe", size: 5.5, opacity: 0.65 } },
      { x: [minV, maxV], y: [minV, maxV], mode: "lines", type: "scatter", name: "Ideal Fit", line: { color: "#dc2626", dash: "dash", width: 2 } },
    ], plotlyLayout({ xaxis: { title: "Actual" }, yaxis: { title: "Predicted" }, legend: { orientation: "h", y: 1.15 } }), PLOTLY_CFG);

    addChart("ml-plot-res", "Residuals Distribution");
    Plotly.newPlot("ml-plot-res", [{ x: avp.residuals, type: "histogram", marker: { color: "#6d28d9", opacity: 0.85 } }], plotlyLayout({ xaxis: { title: "Actual − Predicted" }, yaxis: { title: "Count" } }), PLOTLY_CFG);

    if (res.feature_importance?.length) {
      addChart("ml-plot-imp", `Top Feature Drivers (${res.feature_importance[0].metric})`, true);
      const fi = [...res.feature_importance].slice(0, 12).reverse();
      Plotly.newPlot("ml-plot-imp", [{ x: fi.map((f) => f.importance), y: fi.map((f) => shortFeat(f.feature)), customdata: fi.map((f) => f.feature), hovertemplate: "%{customdata}: %{x:.4f}<extra></extra>", type: "bar", orientation: "h", marker: { color: "#0d9488" } }], plotlyLayout({ margin: { t: 18, l: 190, b: 40, r: 24 } }), PLOTLY_CFG);
    }
  } else {
    addChart("ml-plot-pca", `2D PCA Clusters (${res.metrics.pca_variance_pct}% variance)`);
    const sc = res.pca_scatter;
    const byC = {};
    sc.cluster.forEach((cl, i) => {
      if (!byC[cl]) byC[cl] = { x: [], y: [] };
      byC[cl].x.push(sc.x[i]); byC[cl].y.push(sc.y[i]);
    });
    Plotly.newPlot("ml-plot-pca", Object.entries(byC).map(([cl, pts]) => ({ x: pts.x, y: pts.y, name: `Cluster ${cl}`, mode: "markers", type: "scatter", marker: { size: 5.5, opacity: 0.75 } })), plotlyLayout({ xaxis: { title: `PC1 (${sc.explained_var[0]}%)` }, yaxis: { title: `PC2 (${sc.explained_var[1]}%)` } }), PLOTLY_CFG);

    addChart("ml-plot-elbow", "Elbow Curve (Inertia vs k)");
    Plotly.newPlot("ml-plot-elbow", [{ x: res.elbow.map((e) => e.k), y: res.elbow.map((e) => e.inertia), type: "scatter", mode: "lines+markers", line: { color: "#0f62fe", width: 2.5 } }], plotlyLayout({ xaxis: { title: "Clusters (k)", dtick: 1 }, yaxis: { title: "Inertia" } }), PLOTLY_CFG);

    addChart("ml-plot-ccount", "Cluster Sizes", true);
    Plotly.newPlot("ml-plot-ccount", [{ x: res.cluster_counts.map((c) => c.cluster), y: res.cluster_counts.map((c) => c.count), type: "bar", marker: { color: "#0d9488" } }], plotlyLayout({ yaxis: { title: "Rows" } }), PLOTLY_CFG);

    document.getElementById("ml-table-title").textContent = "Cluster Profile (Feature Means)";
    renderSimpleTable(document.getElementById("ml-detail-table"), res.cluster_profiles);
  }

  // Live Prediction Form
  document.getElementById("ml-predict-output").innerHTML = "";
  if (hasPredict) {
    document.getElementById("ml-predict-form").innerHTML = res.prediction_schema
      .map((f) =>
        f.kind === "categorical"
          ? `<div class="field"><label for="pred-${esc(f.name)}" title="${esc(f.name)}">${esc(f.name)}</label><select class="select" id="pred-${esc(f.name)}" name="${esc(f.name)}">${f.options.map((o) => `<option value="${esc(o)}">${esc(o)}</option>`).join("")}</select></div>`
          : `<div class="field"><label for="pred-${esc(f.name)}" title="${esc(f.name)}">${esc(f.name)} <span class="muted">(${f.min}–${f.max})</span></label><input class="input" type="number" step="${f.is_int ? "1" : "any"}" id="pred-${esc(f.name)}" name="${esc(f.name)}" value="${esc(f.default)}" /></div>`
      )
      .join("");
  }

  // Syntax-highlighted Python code
  const codeEl = document.getElementById("ml-python-code");
  codeEl.dataset.raw = res.python_code || "";
  codeEl.innerHTML = highlightPython(res.python_code || "");

  // Ensure valid active sub-tab & resize plots
  const validTab =
    state.activeMlTab === "table" && !hasTable ? "charts"
    : state.activeMlTab === "predict" && !hasPredict ? "charts"
    : state.activeMlTab;
  switchMlResultTab(validTab);
  setTimeout(resizeVisiblePlots, 80);
}

async function runLivePrediction(e) {
  e.preventDefault();
  if (!state.lastModel?.model_id) return;
  const values = Object.fromEntries(new FormData(e.target).entries());
  try {
    const res = await api(`/api/ml/predict/${encodeURIComponent(state.lastModel.model_id)}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ values }),
    });
    const out = document.getElementById("ml-predict-output");
    const probs = res.probabilities
      ? `<div class="prob-list">${res.probabilities
          .map(
            (p) => `
            <span class="prob-item">
              <span>${esc(p.label)}</span>
              <span class="prob-mini-bar"><span style="width:${(p.probability * 100).toFixed(0)}%"></span></span>
              <strong>${(p.probability * 100).toFixed(1)}%</strong>
            </span>`
          )
          .join("")}</div>`
      : "";
    out.innerHTML = `<div class="predict-result-box"><span class="muted">${esc(res.target)}:</span><span class="pred-big">${esc(res.prediction)}</span>${probs}</div>`;
  } catch (err) {
    toast(err.message, "error");
  }
}

// ---------- AI Insights & Q&A ----------

async function loadInsights() {
  try {
    const data = await api(`/api/insights?dataset=${encodeURIComponent(state.activeDataset)}`);
    document.getElementById("insights-grid").innerHTML = data.insights
      .map(
        (ins) => `
        <div class="insight-card">
          <div class="card-head">
            <h3>${esc(ins.title)}</h3>
            <span class="pill pill-primary">${esc(ins.tag)}</span>
          </div>
          <div class="insight-metric">${esc(ins.metric)}</div>
          <p class="card-desc">${esc(ins.detail)}</p>
        </div>`
      )
      .join("");
  } catch (err) {
    toast(err.message, "error");
  }
}

async function askQuestion(question) {
  const q = question.trim();
  if (!q) return;
  try {
    const res = await api("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: q, dataset: state.activeDataset }),
    });
    const thread = document.getElementById("ask-thread");
    const entry = document.createElement("div");
    entry.className = "qa-entry";
    entry.innerHTML = `<div class="qa-q">Q: ${esc(q)}</div><div class="qa-a"><div>${mdLight(res.answer)}</div></div>`;
    if (res.table?.length) {
      const wrap = document.createElement("div");
      wrap.className = "table-wrap mt-12";
      const tbl = document.createElement("table");
      tbl.className = "data-table table-wrap-cells";
      tbl.innerHTML = "<thead></thead><tbody></tbody>";
      renderSimpleTable(tbl, res.table);
      wrap.appendChild(tbl);
      entry.querySelector(".qa-a").appendChild(wrap);
    }
    thread.prepend(entry);
    state.qaCount++;
    document.getElementById("btn-clear-chat").classList.remove("hidden");
    document.getElementById("ask-input").value = "";
  } catch (err) {
    toast(err.message, "error");
  }
}

// ---------- Upload & Drag-and-Drop ----------

async function handleCsvUpload(file) {
  if (!file) return;
  if (!file.name.toLowerCase().endsWith(".csv")) {
    toast("Please drop or select a .csv file.", "error");
    return;
  }
  const fd = new FormData();
  fd.append("file", file);
  try {
    const res = await api("/api/datasets/upload", { method: "POST", body: fd });
    toast(`Imported ${res.dataset.name} (${fmtNum(res.dataset.rows)} rows)`, "success");
    await loadDatasetsList();
    await selectDataset(res.dataset.name);
  } catch (err) {
    toast(err.message, "error");
  }
}

// ---------- Events & Init ----------

function bindEvents() {
  document.querySelectorAll(".nav-item").forEach((b) => b.addEventListener("click", () => switchView(b.dataset.view)));

  document.getElementById("hero-open-ml").addEventListener("click", () => switchView("ml"));
  document.getElementById("hero-open-eda").addEventListener("click", () => switchView("eda"));
  document.getElementById("hero-open-ask").addEventListener("click", () => switchView("insights"));
  document.getElementById("ov-goto-eda").addEventListener("click", () => switchView("eda"));
  document.getElementById("ov-upload-btn").addEventListener("click", () => document.getElementById("csv-upload-input").click());

  document.getElementById("btn-mobile-menu").addEventListener("click", () => {
    document.getElementById("sidebar").classList.toggle("open");
    document.getElementById("sidebar-backdrop").classList.toggle("hidden");
  });
  document.getElementById("sidebar-backdrop").addEventListener("click", closeMobileSidebar);

  document.getElementById("global-dataset-select").addEventListener("change", (e) => selectDataset(e.target.value));
  document.getElementById("btn-upload-trigger").addEventListener("click", () => document.getElementById("csv-upload-input").click());
  document.getElementById("csv-upload-input").addEventListener("change", (e) => { handleCsvUpload(e.target.files[0]); e.target.value = ""; });

  document.getElementById("btn-theme-toggle").addEventListener("click", () => {
    applyTheme(state.theme === "light" ? "dark" : "light");
    if (state.view === "overview") loadOverview();
    if (state.view === "eda") renderEdaChart();
    if (state.view === "ml" && state.lastModel) renderMlResults(state.lastModel);
  });

  // Global drag-and-drop CSV import
  let dragDepth = 0;
  const overlay = document.getElementById("drop-overlay");
  window.addEventListener("dragenter", (e) => {
    if (!e.dataTransfer?.types?.includes("Files")) return;
    e.preventDefault();
    dragDepth++;
    overlay.classList.remove("hidden");
  });
  window.addEventListener("dragover", (e) => { if (e.dataTransfer?.types?.includes("Files")) e.preventDefault(); });
  window.addEventListener("dragleave", () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (!dragDepth) overlay.classList.add("hidden");
  });
  window.addEventListener("drop", (e) => {
    e.preventDefault();
    dragDepth = 0;
    overlay.classList.add("hidden");
    const file = e.dataTransfer?.files?.[0];
    if (file) handleCsvUpload(file);
  });

  // Keyboard shortcut: "/" focuses search in Explorer
  window.addEventListener("keydown", (e) => {
    if (e.key === "/" && state.view === "explorer" && document.activeElement.tagName !== "INPUT") {
      e.preventDefault();
      document.getElementById("explorer-search").focus();
    }
    if (e.key === "Escape") {
      overlay.classList.add("hidden");
      closeMobileSidebar();
    }
  });

  // Explorer
  let searchTimer = null;
  document.getElementById("explorer-search").addEventListener("input", (e) => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => { state.explorer.search = e.target.value; state.explorer.page = 1; loadExplorer(); }, 220);
  });
  document.getElementById("explorer-page-size").addEventListener("change", (e) => {
    state.explorer.pageSize = Number(e.target.value); state.explorer.page = 1; loadExplorer();
  });
  document.getElementById("btn-prev-page").addEventListener("click", () => {
    if (state.explorer.page > 1) { state.explorer.page--; loadExplorer(); }
  });
  document.getElementById("btn-next-page").addEventListener("click", () => { state.explorer.page++; loadExplorer(); });
  document.getElementById("btn-toggle-profile").addEventListener("click", () => {
    document.getElementById("column-profile-panel").classList.toggle("hidden");
  });
  document.querySelectorAll("#explorer-col-mode .seg-btn").forEach((b) =>
    b.addEventListener("click", () => {
      state.explorer.colMode = b.dataset.cmode;
      document.querySelectorAll("#explorer-col-mode .seg-btn").forEach((x) =>
        x.classList.toggle("active", x.dataset.cmode === b.dataset.cmode)
      );
      loadExplorer();
    })
  );

  // EDA
  document.querySelectorAll("#eda-type-cards .ctype-card").forEach((b) =>
    b.addEventListener("click", () => { setEdaChartType(b.dataset.ctype); renderEdaChart(); })
  );
  document.getElementById("btn-render-chart").addEventListener("click", renderEdaChart);

  // ML Studio
  document.querySelectorAll("#ml-task-tabs .seg-btn").forEach((b) =>
    b.addEventListener("click", () => {
      setMlTaskTab(b.dataset.task);
      state.activePresetId = null;
      document.querySelectorAll("#ml-top-recipes .recipe-pill").forEach((p) => p.classList.remove("active"));
      refreshMlTaskUI();
      renderFeatureChecklist();
      autoSelectFeatures();
    })
  );
  document.querySelectorAll("#ml-result-tabs .subtab").forEach((b) =>
    b.addEventListener("click", () => switchMlResultTab(b.dataset.mltab))
  );
  document.getElementById("ml-task").addEventListener("change", () => { setMlTaskTab(document.getElementById("ml-task").value); refreshMlTaskUI(); renderFeatureChecklist(); autoSelectFeatures(); });
  document.getElementById("ml-target").addEventListener("change", () => { renderFeatureChecklist(); autoSelectFeatures(); });
  document.getElementById("ml-clusters").addEventListener("input", (e) => { document.getElementById("ml-clusters-val").textContent = e.target.value; });
  document.getElementById("ml-feat-filter").addEventListener("input", (e) => {
    const q = e.target.value.toLowerCase().trim();
    document.querySelectorAll("#ml-features-list .feat-item").forEach((el) => {
      el.classList.toggle("hidden", q && !el.dataset.fname.includes(q));
    });
  });
  document.getElementById("btn-feat-auto").addEventListener("click", autoSelectFeatures);
  document.getElementById("btn-feat-none").addEventListener("click", () => {
    document.querySelectorAll("#ml-features-list input[type=checkbox]").forEach((cb) => (cb.checked = false));
    updateFeatureCount();
  });
  document.getElementById("btn-train-model").addEventListener("click", trainModel);
  document.getElementById("ml-predict-form").addEventListener("submit", runLivePrediction);
  document.getElementById("btn-copy-code").addEventListener("click", async (e) => {
    const raw = document.getElementById("ml-python-code").dataset.raw || document.getElementById("ml-python-code").textContent;
    try {
      await navigator.clipboard.writeText(raw);
      e.target.textContent = "Copied ✓";
      setTimeout(() => (e.target.textContent = "Copy Code"), 1800);
      toast("Python code copied!", "success");
    } catch {
      toast("Could not copy automatically — select text manually.", "info");
    }
  });

  // AI Insights
  document.getElementById("ask-form").addEventListener("submit", (e) => {
    e.preventDefault();
    askQuestion(document.getElementById("ask-input").value);
  });
  document.querySelectorAll("#ask-chips .chip").forEach((c) =>
    c.addEventListener("click", () => askQuestion(c.dataset.q))
  );
  document.getElementById("btn-clear-chat").addEventListener("click", () => {
    document.getElementById("ask-thread").innerHTML = "";
    document.getElementById("btn-clear-chat").classList.add("hidden");
  });

  window.addEventListener("resize", resizeVisiblePlots);
}

async function init() {
  applyTheme(state.theme);
  bindEvents();
  try {
    await loadDatasetsList();
    await selectDataset(state.activeDataset, true);
    await loadOverview();
  } catch (err) {
    toast(`Startup error: ${err.message}`, "error");
  }
}

init();
