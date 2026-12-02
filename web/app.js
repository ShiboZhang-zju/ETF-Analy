const $ = (id) => document.getElementById(id);

const state = {
  lastPayload: null,
  lastRotationPayload: null,
  appMode: "single",
};

const ASSET_COLORS = {
  "510300": "#60a5fa",
  "518880": "#fbbf24",
  "513100": "#c084fc",
  "510500": "#34d399",
  "511010": "#2dd4bf",
  CASH: "#64748b",
};
const FALLBACK_PALETTE = [
  "#38bdf8",
  "#34d399",
  "#f472b6",
  "#fb7185",
  "#a3e635",
  "#22d3ee",
  "#a78bfa",
  "#f97316",
];

function getSymbolColor(sym, idx = 0) {
  if (ASSET_COLORS[sym]) return ASSET_COLORS[sym];
  return FALLBACK_PALETTE[idx % FALLBACK_PALETTE.length];
}

function positionTooltip(evt) {
  const tooltip = $("chart-tooltip");
  const tipW = tooltip.offsetWidth || 220;
  const tipH = tooltip.offsetHeight || 90;
  let left = evt.clientX + 14;
  if (left + tipW > window.innerWidth - 10) {
    left = Math.max(10, evt.clientX - tipW - 14);
  }
  let top = evt.clientY - 24;
  if (top + tipH > window.innerHeight - 10) {
    top = Math.max(10, window.innerHeight - tipH - 10);
  }
  top = Math.max(10, top);
  tooltip.style.left = `${left}px`;
  tooltip.style.top = `${top}px`;
}

function escapeHtml(text) {
  return String(text)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function formatNoteHtml(markdownLine) {
  const stripped = markdownLine.replace(/^- /, "");
  return escapeHtml(stripped)
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/`(.+?)`/g, "<code>$1</code>");
}

function formatNum(val, suffix = "", digits = 2) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) {
    return "-";
  }
  return `${Number(val).toFixed(digits)}${suffix}`;
}

function setMetricCard(elId, val, suffix = "%", colorize = true) {
  const el = $(elId);
  el.classList.remove("val-pos", "val-neg");
  if (val === null || val === undefined || Number.isNaN(Number(val))) {
    el.textContent = "-";
    return;
  }
  const num = Number(val);
  el.textContent = `${num.toFixed(2)}${suffix}`;
  if (colorize) {
    if (num > 0) el.classList.add("val-pos");
    else if (num < 0) el.classList.add("val-neg");
  }
}

function showError(msg) {
  const box = $("form-error");
  if (!msg) {
    box.classList.add("hidden");
    box.textContent = "";
  } else {
    box.textContent = msg;
    box.classList.remove("hidden");
  }
}

function syncSliderLabels() {
  $("fast-val").textContent = `${$("fast_window").value} 日`;
  $("slow-val").textContent = `${$("slow_window").value} 日`;
  $("bb-window-val").textContent = `${$("bb_window").value} 日`;
  $("bb-std-val").textContent = `${Number($("bb_std").value).toFixed(1)}σ`;
  const smaW = Number($("sma_weight_pct").value);
  $("sma-weight-val").textContent = `双均线 ${smaW}% + 布林带 ${100 - smaW}%`;
  const sl = Number($("stop_loss_pct").value);
  $("sl-val").textContent = sl === 0 ? "关闭 (0%)" : `${sl}%`;
}

function syncStrategyUI() {
  const strat = $("strategy_type").value;
  const showSma = strat === "sma_cross" || strat === "hybrid_portfolio";
  const showBb = strat === "bollinger_mr" || strat === "hybrid_portfolio";
  const showHybrid = strat === "hybrid_portfolio";
  $("sma-params").classList.toggle("hidden", !showSma);
  $("bb-params").classList.toggle("hidden", !showBb);
  $("hybrid-params").classList.toggle("hidden", !showHybrid);
}

function syncQuickChips() {
  const sym = $("symbol").value.trim().toUpperCase();
  const src = $("source").value;
  document.querySelectorAll(".chip").forEach((chip) => {
    const matched =
      chip.dataset.symbol.toUpperCase() === sym &&
      chip.dataset.source === src;
    chip.classList.toggle("active", matched);
  });
}

function syncDemoNotice(isDemo) {
  const active = Boolean(isDemo);
  const banner = $("demo-banner");
  const demoPill = $("demo-pill");
  if (banner) {
    banner.classList.toggle("hidden", !active);
  }
  if (demoPill) {
    demoPill.classList.toggle("hidden", !active);
  }
}

function buildRequest(runExperiments) {
  const slPct = Number($("stop_loss_pct").value);
  const rawCash = $("cash").value.trim();
  const parsedCash = rawCash === "" ? NaN : Number(rawCash);
  return {
    symbol: $("symbol").value.trim() || "SPY",
    source: $("source").value,
    period: $("period").value,
    start: $("start").value || null,
    end: $("end").value || null,
    refresh: $("refresh").checked,
    demo: $("demo").checked,
    cash: parsedCash,
    commission: Number($("commission").value),
    strategy_type: $("strategy_type").value,
    fast_window: Number($("fast_window").value),
    slow_window: Number($("slow_window").value),
    bb_window: Number($("bb_window").value),
    bb_std: Number($("bb_std").value),
    sma_weight: Number($("sma_weight_pct").value) / 100.0,
    stop_loss: slPct === 0 ? null : slPct / 100.0,
    run_experiments: runExperiments,
  };
}

function renderNotes(listId, notes) {
  const ul = $(listId);
  if (!notes || !notes.length) {
    ul.innerHTML = `<li class="muted">暂无解读数据</li>`;
    return;
  }
  ul.innerHTML = notes.map((n) => `<li>${formatNoteHtml(n)}</li>`).join("");
}

function renderTable(containerId, rows) {
  const container = $(containerId);
  if (!rows || !rows.length) {
    container.innerHTML = `<p class="muted">暂无数据</p>`;
    return;
  }
  const cols = Object.keys(rows[0]);
  const thead = `<thead><tr>${cols.map((c) => `<th>${escapeHtml(c)}</th>`).join("")}</tr></thead>`;
  const tbody = `<tbody>${rows
    .map(
      (r) =>
        `<tr>${cols
          .map((c) => {
            const v = r[c];
            const txt =
              v === null || v === undefined
                ? "-"
                : typeof v === "number" && !Number.isInteger(v)
                ? v.toFixed(2)
                : String(v);
            let cls = "";
            if ((c.includes("Return") || c.includes("收益") || c.includes("盈亏")) && typeof v === "number") {
              cls = v > 0 ? "val-pos" : v < 0 ? "val-neg" : "";
            }
            return `<td class="${cls}">${escapeHtml(txt)}</td>`;
          })
          .join("")}</tr>`
    )
    .join("")}</tbody>`;
  container.innerHTML = `<table>${thead}${tbody}</table>`;
}

function buildPolylinePath(values, xAt, yAt) {
  let d = "";
  let started = false;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (v === null || v === undefined || Number.isNaN(v)) {
      started = false;
      continue;
    }
    const x = xAt(i).toFixed(2);
    const y = yAt(v).toFixed(2);
    d += `${started ? "L" : "M"}${x} ${y} `;
    started = true;
  }
  return d.trim();
}

function renderLineChart(containerId, config) {
  const container = $(containerId);
  const { dates, lines, markers = [], formatTooltip } = config;
  if (!dates || dates.length < 2) {
    container.innerHTML = `<p class="muted">数据点不足，无法绘图</p>`;
    return;
  }

  const width = 920;
  const height = 290;
  const pad = { top: 18, right: 20, bottom: 28, left: 64 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  let minV = Infinity;
  let maxV = -Infinity;
  for (const line of lines) {
    for (const v of line.values) {
      if (v !== null && v !== undefined && !Number.isNaN(v)) {
        if (v < minV) minV = v;
        if (v > maxV) maxV = v;
      }
    }
  }
  if (!Number.isFinite(minV) || !Number.isFinite(maxV)) return;
  if (minV === maxV) {
    minV -= 1;
    maxV += 1;
  }
  const margin = (maxV - minV) * 0.06;
  minV -= margin;
  maxV += margin;

  const xAt = (i) => pad.left + (i / (dates.length - 1)) * plotW;
  const yAt = (v) => pad.top + ((maxV - v) / (maxV - minV)) * plotH;

  const gridTicks = 4;
  let gridSvg = "";
  for (let t = 0; t <= gridTicks; t++) {
    const ratio = t / gridTicks;
    const val = maxV - ratio * (maxV - minV);
    const y = (pad.top + ratio * plotH).toFixed(1);
    gridSvg += `<line x1="${pad.left}" y1="${y}" x2="${width - pad.right}" y2="${y}" stroke="#334155" stroke-dasharray="3 3" />`;
    gridSvg += `<text x="${pad.left - 8}" y="${Number(y) + 4}" text-anchor="end" fill="#94a3b8" font-size="11">${val.toFixed(val > 1000 ? 0 : 2)}</text>`;
  }

  const xTicks = [0, Math.floor(dates.length * 0.25), Math.floor(dates.length * 0.5), Math.floor(dates.length * 0.75), dates.length - 1];
  let xAxisSvg = "";
  for (const idx of xTicks) {
    const x = xAt(idx).toFixed(1);
    xAxisSvg += `<text x="${x}" y="${height - 6}" text-anchor="middle" fill="#94a3b8" font-size="11">${dates[idx]}</text>`;
  }

  const pathsSvg = lines
    .map((line) => {
      const d = buildPolylinePath(line.values, xAt, yAt);
      return `<path d="${d}" fill="none" stroke="${line.color}" stroke-width="${line.width || 1.8}" />`;
    })
    .join("");

  const dateToIndex = new Map(dates.map((dt, idx) => [dt, idx]));
  const markersSvg = markers
    .map((m) => {
      const idx = dateToIndex.get(m.date);
      if (idx === undefined) return "";
      const x = xAt(idx);
      const y = yAt(m.price);
      if (m.type === "buy") {
        return `<polygon points="${x},${y - 6} ${x - 5},${y + 4} ${x + 5},${y + 4}" fill="#10b981" />`;
      }
      return `<polygon points="${x},${y + 6} ${x - 5},${y - 4} ${x + 5},${y - 4}" fill="#ef4444" />`;
    })
    .join("");

  container.innerHTML = `
    <svg viewBox="0 0 ${width} ${height}" style="width:100%;height:auto;display:block;">
      ${gridSvg}
      ${xAxisSvg}
      ${pathsSvg}
      ${markersSvg}
      <line class="crosshair" x1="0" y1="${pad.top}" x2="0" y2="${height - pad.bottom}" stroke="#64748b" stroke-width="1" stroke-dasharray="3 3" opacity="0" />
      <rect class="hover-zone" x="${pad.left}" y="${pad.top}" width="${plotW}" height="${plotH}" fill="transparent" />
    </svg>
  `;

  const svg = container.querySelector("svg");
  const crosshair = svg.querySelector(".crosshair");
  const hoverZone = svg.querySelector(".hover-zone");
  const tooltip = $("chart-tooltip");

  hoverZone.addEventListener("mousemove", (evt) => {
    const rect = svg.getBoundingClientRect();
    const relX = ((evt.clientX - rect.left) / rect.width) * width;
    const clamped = Math.max(pad.left, Math.min(width - pad.right, relX));
    const idx = Math.round(((clamped - pad.left) / plotW) * (dates.length - 1));
    const xPos = xAt(idx);
    crosshair.setAttribute("x1", xPos.toFixed(1));
    crosshair.setAttribute("x2", xPos.toFixed(1));
    crosshair.setAttribute("opacity", "1");

    tooltip.innerHTML = formatTooltip(idx);
    tooltip.classList.remove("hidden");

    const tipW = tooltip.offsetWidth || 220;
    const tipH = tooltip.offsetHeight || 90;
    let left = evt.clientX + 14;
    if (left + tipW > window.innerWidth - 10) {
      left = Math.max(10, evt.clientX - tipW - 14);
    }
    let top = evt.clientY - 24;
    if (top + tipH > window.innerHeight - 10) {
      top = Math.max(10, window.innerHeight - tipH - 10);
    }
    top = Math.max(10, top);

    tooltip.style.left = `${left}px`;
    tooltip.style.top = `${top}px`;
  });

  hoverZone.addEventListener("mouseleave", () => {
    crosshair.setAttribute("opacity", "0");
    tooltip.classList.add("hidden");
  });
}

function renderComparisonBars(containerId, items) {
  const container = $(containerId);
  if (!items || !items.length) {
    container.innerHTML = "";
    return;
  }
  const width = 900;
  const height = 220;
  const pad = { top: 20, right: 20, bottom: 48, left: 56 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const vals = items.map((d) => Number(d.value) || 0);
  const minV = Math.min(0, ...vals);
  const maxV = Math.max(0, ...vals);
  const span = maxV - minV || 1;
  const yZero = pad.top + (maxV / span) * plotH;
  const slotW = plotW / items.length;
  const barW = Math.min(54, slotW * 0.56);

  const barsSvg = items
    .map((item, idx) => {
      const v = Number(item.value) || 0;
      const barH = (Math.abs(v) / span) * plotH;
      const x = pad.left + idx * slotW + (slotW - barW) / 2;
      const y = v >= 0 ? yZero - barH : yZero;
      const color = item.color || (v >= 0 ? "#10b981" : "#ef4444");
      const labelY = v >= 0 ? y - 5 : y + barH + 13;
      return `
        <rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${Math.max(2, barH).toFixed(1)}" rx="4" fill="${color}" />
        <text x="${(x + barW / 2).toFixed(1)}" y="${labelY.toFixed(1)}" text-anchor="middle" fill="#e2e8f0" font-size="11">${v.toFixed(2)}%</text>
        <text x="${(x + barW / 2).toFixed(1)}" y="${height - 14}" text-anchor="middle" fill="#94a3b8" font-size="11">${escapeHtml(item.label)}</text>
      `;
    })
    .join("");

  container.innerHTML = `
    <svg viewBox="0 0 ${width} ${height}" style="width:100%;height:auto;display:block;">
      <line x1="${pad.left}" y1="${yZero.toFixed(1)}" x2="${width - pad.right}" y2="${yZero.toFixed(1)}" stroke="#64748b" />
      ${barsSvg}
    </svg>
  `;
}

function renderAll(payload) {
  state.lastPayload = payload;
  const { meta, baseline, experiment_a, experiment_b, experiment_c, artifacts } = payload;

  syncDemoNotice(meta.is_demo);

  const pill = $("status-pill");
  const modeLabel = meta.is_demo ? "离线合成演示 (--demo)" : `${meta.source}${meta.from_cache ? " · 缓存命中" : " · 实时拉取"}`;
  pill.textContent = `${meta.symbol} · ${modeLabel} · ${meta.start_date} ~ ${meta.end_date} (${meta.rows} 日)`;
  pill.className = "pill pill-ok";

  const m = baseline.metrics;
  setMetricCard("kpi-return", m.return_pct, "%", true);
  setMetricCard("kpi-bh", m.buy_hold_return_pct, "%", true);
  setMetricCard("kpi-dd", m.max_drawdown_pct, "%", true);
  setMetricCard("kpi-sharpe", m.sharpe_ratio, "", false);
  $("kpi-trades").textContent = String(m.trades);
  setMetricCard("kpi-winrate", m.win_rate_pct, "%", false);

  const s = baseline.series;
  const markers = [];
  const tradeEventsByDate = new Map();
  for (const tr of baseline.trades) {
    markers.push({ date: tr.entry_time, price: tr.entry_price, type: "buy" });
    markers.push({ date: tr.exit_time, price: tr.exit_price, type: "sell" });

    if (!tradeEventsByDate.has(tr.entry_time)) {
      tradeEventsByDate.set(tr.entry_time, []);
    }
    tradeEventsByDate.get(tr.entry_time).push({ type: "买入", price: tr.entry_price });

    if (!tradeEventsByDate.has(tr.exit_time)) {
      tradeEventsByDate.set(tr.exit_time, []);
    }
    tradeEventsByDate.get(tr.exit_time).push({
      type: "卖出",
      price: tr.exit_price,
      returnPct: tr.return_pct,
    });
  }

  const isBB = meta.strategy_type === "bollinger_mr";
  const isHybrid = meta.strategy_type === "hybrid_portfolio";

  const compCard = $("hybrid-comparison-card");
  if (isHybrid && baseline.comparison_rows && baseline.comparison_rows.length) {
    compCard.classList.remove("hidden");
    renderTable("hybrid-comparison-table", baseline.comparison_rows);
    const imp = baseline.improvements || {};
    const badges = [];
    const addBadge = (label, val, unit = "") => {
      if (val === null || val === undefined || Number.isNaN(Number(val))) return;
      const num = Number(val);
      const cls = num > 0 ? "positive" : num < 0 ? "negative" : "";
      const sign = num > 0 ? "+" : "";
      badges.push(`<span class="improvement-badge ${cls}">${label}: ${sign}${num.toFixed(2)}${unit}</span>`);
    };
    addBadge("回撤改善 vs 双均线", imp.dd_vs_sma, "%");
    addBadge("回撤改善 vs 布林带", imp.dd_vs_bb, "%");
    addBadge("夏普提升 vs 双均线", imp.sharpe_vs_sma, "");
    addBadge("夏普提升 vs 布林带", imp.sharpe_vs_bb, "");
    $("hybrid-improvements").innerHTML = badges.join("");
  } else {
    compCard.classList.add("hidden");
    $("hybrid-comparison-table").innerHTML = "";
    $("hybrid-improvements").innerHTML = "";
  }

  $("price-chart-title").textContent = isHybrid
    ? "价格走势、双均线与布林带叠加及买卖点"
    : isBB
    ? "价格走势、布林带上下轨与买卖点"
    : "价格走势、双均线与买卖点";
  $("price-chart-legend").innerHTML = isHybrid
    ? `
      <span><i class="dot dot-price"></i>收盘价</span>
      <span><i class="dot dot-fast"></i>SMA(${meta.fast_window})</span>
      <span><i class="dot dot-slow"></i>SMA(${meta.slow_window})</span>
      <span><i class="dot dot-sell"></i>布林上轨</span>
      <span><i class="dot dot-buy"></i>布林下轨</span>
    `
    : isBB
    ? `
      <span><i class="dot dot-price"></i>收盘价</span>
      <span><i class="dot dot-sell"></i>布林上轨</span>
      <span><i class="dot dot-slow"></i>布林中轨</span>
      <span><i class="dot dot-buy"></i>布林下轨</span>
      <span><i class="dot dot-buy"></i>买入</span>
      <span><i class="dot dot-sell"></i>卖出</span>
    `
    : `
      <span><i class="dot dot-price"></i>收盘价</span>
      <span><i class="dot dot-fast"></i>短期均线</span>
      <span><i class="dot dot-slow"></i>长期均线</span>
      <span><i class="dot dot-buy"></i>买入</span>
      <span><i class="dot dot-sell"></i>卖出</span>
    `;

  const smaPct = Math.round((meta.sma_weight ?? 0.5) * 100);
  const bbPct = 100 - smaPct;
  $("equity-chart-title").textContent = isHybrid
    ? `账户净值对比：组合 (${smaPct}% SMA + ${bbPct}% BB) vs 单策略 vs 买入持有`
    : "账户净值曲线：策略 vs 买入持有（Buy & Hold）";
  $("equity-chart-legend").innerHTML = isHybrid
    ? `
      <span><i class="dot dot-equity"></i>组合策略净值</span>
      <span><i class="dot dot-slow"></i>100% 双均线</span>
      <span><i class="dot dot-buy"></i>100% 布林带</span>
      <span><i class="dot dot-bh"></i>买入持有基准</span>
    `
    : `
      <span><i class="dot dot-equity"></i><span>${isBB ? "布林带均值回归 + 止损策略" : "双均线 + 止损策略"}</span></span>
      <span><i class="dot dot-bh"></i>买入躺平基准</span>
    `;
  $("exp-b-title").textContent = isHybrid
    ? "实验 B：多策略组合在不同单边手续费下的摩擦对照"
    : isBB
    ? "实验 B：紧轨道高频 (10/1.5σ) vs 宽轨道低频 (20/2.0σ) 手续费摩擦"
    : "实验 B：短均线高频 (5/10) vs 长均线低频 (20/60) 手续费摩擦";

  const priceLines = isHybrid
    ? [
        { values: s.close, color: "#e2e8f0", width: 1.6 },
        { values: s.fast_sma, color: "#f59e0b", width: 1.2 },
        { values: s.slow_sma, color: "#a78bfa", width: 1.2 },
        { values: s.bb_upper, color: "#f87171", width: 1.0 },
        { values: s.bb_lower, color: "#34d399", width: 1.0 },
      ]
    : isBB
    ? [
        { values: s.close, color: "#e2e8f0", width: 1.7 },
        { values: s.bb_upper, color: "#f87171", width: 1.2 },
        { values: s.bb_mid, color: "#a78bfa", width: 1.4 },
        { values: s.bb_lower, color: "#34d399", width: 1.2 },
      ]
    : [
        { values: s.close, color: "#e2e8f0", width: 1.7 },
        { values: s.fast_sma, color: "#f59e0b", width: 1.4 },
        { values: s.slow_sma, color: "#a78bfa", width: 1.4 },
      ];

  renderLineChart("price-chart-box", {
    dates: s.dates,
    lines: priceLines,
    markers,
    formatTooltip: (i) => {
      const dt = s.dates[i];
      const events = tradeEventsByDate.get(dt) || [];
      const eventsHtml = events
        .map((ev) => {
          const color = ev.type === "买入" ? "#10b981" : "#ef4444";
          const retTxt =
            ev.returnPct !== undefined && ev.returnPct !== null
              ? ` (${ev.returnPct >= 0 ? "+" : ""}${Number(ev.returnPct).toFixed(2)}%)`
              : "";
          return `<div style="margin-top:3px;color:${color};"><strong>${ev.type}成交:</strong> ${formatNum(ev.price, "", 2)}${retTxt}</div>`;
        })
        .join("");

      const indicatorRows = isHybrid
        ? `
          <div>SMA(${meta.fast_window}/${meta.slow_window}): ${formatNum(s.fast_sma[i], "", 2)} / ${formatNum(s.slow_sma[i], "", 2)}</div>
          <div>布林上/下轨: ${formatNum(s.bb_upper[i], "", 2)} / ${formatNum(s.bb_lower[i], "", 2)}</div>
        `
        : isBB
        ? `
          <div>布林上轨: ${formatNum(s.bb_upper[i], "", 2)}</div>
          <div>布林中轨(${meta.bb_window}): ${formatNum(s.bb_mid[i], "", 2)}</div>
          <div>布林下轨: ${formatNum(s.bb_lower[i], "", 2)}</div>
        `
        : `
          <div>SMA(${meta.fast_window}): ${formatNum(s.fast_sma[i], "", 2)}</div>
          <div>SMA(${meta.slow_window}): ${formatNum(s.slow_sma[i], "", 2)}</div>
        `;

      return `
        <div><strong>${dt}</strong></div>
        <div>收盘价: ${formatNum(s.close[i], "", 2)}</div>
        ${indicatorRows}
        ${eventsHtml}
      `;
    },
  });

  const equityLines = isHybrid
    ? [
        { values: s.equity, color: "#38bdf8", width: 2.8 },
        { values: s.sma_equity, color: "#a78bfa", width: 1.5 },
        { values: s.bb_equity, color: "#10b981", width: 1.5 },
        { values: s.buy_hold_equity, color: "#f59e0b", width: 1.4 },
      ]
    : [
        { values: s.equity, color: "#38bdf8", width: 2.0 },
        { values: s.buy_hold_equity, color: "#f59e0b", width: 1.6 },
      ];

  renderLineChart("equity-chart-box", {
    dates: s.dates,
    lines: equityLines,
    formatTooltip: (i) =>
      isHybrid
        ? `
          <div><strong>${s.dates[i]}</strong></div>
          <div style="color:#38bdf8;"><strong>组合策略:</strong> ${formatNum(s.equity[i], "", 0)}</div>
          <div style="color:#a78bfa;">100% 双均线: ${formatNum(s.sma_equity[i], "", 0)}</div>
          <div style="color:#10b981;">100% 布林带: ${formatNum(s.bb_equity[i], "", 0)}</div>
          <div style="color:#f59e0b;">买入持有: ${formatNum(s.buy_hold_equity[i], "", 0)}</div>
        `
        : `
          <div><strong>${s.dates[i]}</strong></div>
          <div>策略净值: ${formatNum(s.equity[i], "", 0)}</div>
          <div>买入持有: ${formatNum(s.buy_hold_equity[i], "", 0)}</div>
        `,
  });

  renderNotes("baseline-notes", baseline.interpretations);

  $("trades-count-badge").textContent = `${baseline.trades.length} 笔`;
  renderTable(
    "trades-table",
    baseline.trades.map((t, idx) => {
      const row = { "序号": idx + 1 };
      if (t.strategy) {
        row["子策略"] = t.strategy;
      }
      row["买入日期"] = t.entry_time;
      row["卖出日期"] = t.exit_time;
      row["买入价"] = t.entry_price;
      row["卖出价"] = t.exit_price;
      row["股数"] = t.size;
      row["盈亏金额"] = t.pnl;
      row["收益率 [%]"] = t.return_pct;
      return row;
    })
  );

  const fastOnlyHint = "当前仅运行了基准快速回测，请点击“运行完整分析与 3 组实验”刷新数据";

  if (experiment_a) {
    renderComparisonBars(
      "exp-a-bars",
      experiment_a.rows.map((r) => ({
        label: `止损 ${r["止损阈值"]}`,
        value: r["Return [%]"],
      }))
    );
    renderTable("exp-a-table", experiment_a.rows);
    renderNotes("exp-a-notes", experiment_a.interpretations);
  } else {
    $("exp-a-bars").innerHTML = "";
    $("exp-a-table").innerHTML = `<p class="muted">${fastOnlyHint}</p>`;
    $("exp-a-notes").innerHTML = `<li class="muted">${fastOnlyHint}</li>`;
  }

  if (experiment_b) {
    renderComparisonBars(
      "exp-b-bars",
      experiment_b.rows.map((r) => {
        const stratName = String(r["策略类型"] || "");
        const isHighFreq = stratName.includes("5/10") || stratName.includes("10/1.5");
        const shortTag = stratName.includes("5/10")
          ? "5/10"
          : stratName.includes("20/60")
          ? "20/60"
          : stratName.includes("10/1.5")
          ? "10/1.5σ"
          : stratName.includes("20/2.0")
          ? "20/2.0σ"
          : "组合";
        return {
          label: `${shortTag} (${r["单边手续费"]})`,
          value: r["Return [%]"],
          color: isHighFreq ? "#f59e0b" : "#38bdf8",
        };
      })
    );
    renderTable("exp-b-table", experiment_b.rows);
    renderNotes("exp-b-notes", experiment_b.interpretations);
  } else {
    $("exp-b-bars").innerHTML = "";
    $("exp-b-table").innerHTML = `<p class="muted">${fastOnlyHint}</p>`;
    $("exp-b-notes").innerHTML = `<li class="muted">${fastOnlyHint}</li>`;
  }

  const gridSection = $("exp-c-grid-section");
  if (experiment_c) {
    const bestLabel = experiment_c.best_param_label || `${experiment_c.best_fast}/${experiment_c.best_slow}`;
    $("exp-c-best-badge").textContent = experiment_c.strategy_type === "hybrid_portfolio"
      ? `组合方案: ${bestLabel}`
      : `训练集最优: ${bestLabel}`;
    $("exp-c-split").innerHTML = `
      <div class="split-block split-train">
        <strong>训练集 (前 60% In-Sample)</strong>
        <div>${experiment_c.train_start} ~ ${experiment_c.train_end}（${experiment_c.train_rows} 日）</div>
      </div>
      <div class="split-block split-test">
        <strong>测试集 (后 40% Out-of-Sample)</strong>
        <div>${experiment_c.test_start} ~ ${experiment_c.test_end}（${experiment_c.test_rows} 日）</div>
      </div>
    `;
    renderTable("exp-c-table", experiment_c.summary_rows);
    renderNotes("exp-c-notes", experiment_c.interpretations);
    if (experiment_c.grid_top_rows && experiment_c.grid_top_rows.length) {
      gridSection.classList.remove("hidden");
      renderTable("exp-c-grid-table", experiment_c.grid_top_rows);
    } else {
      gridSection.classList.add("hidden");
      $("exp-c-grid-table").innerHTML = "";
    }
  } else {
    $("exp-c-best-badge").textContent = "-";
    $("exp-c-split").innerHTML = "";
    $("exp-c-table").innerHTML = `<p class="muted">${fastOnlyHint}</p>`;
    $("exp-c-notes").innerHTML = `<li class="muted">${fastOnlyHint}</li>`;
    gridSection.classList.add("hidden");
    $("exp-c-grid-table").innerHTML = "";
  }

  const dl = $("download-report-btn");
  const openLink = $("open-bokeh-link");
  if (artifacts) {
    dl.href = `${artifacts.report_url}?t=${Date.now()}`;
    dl.download = `${meta.symbol}_report.md`;
    dl.classList.remove("hidden");

    openLink.href = `${artifacts.bokeh_html_url}?t=${Date.now()}`;
    openLink.classList.remove("hidden");

    $("bokeh-container").innerHTML = `<iframe src="${artifacts.bokeh_html_url}?t=${Date.now()}" title="Backtesting.py 交互式图表"></iframe>`;
    $("markdown-preview").textContent = artifacts.markdown_report;
  } else {
    dl.classList.add("hidden");
    dl.setAttribute("href", "#");
    openLink.classList.add("hidden");
    openLink.setAttribute("href", "#");
    $("bokeh-container").innerHTML = `<p class="muted">${fastOnlyHint}。</p>`;
    $("markdown-preview").textContent = `${fastOnlyHint}。`;
  }

  syncShowcaseActive(meta);
}

function syncShowcaseActive(meta) {
  document.querySelectorAll(".showcase-card").forEach((card) => {
    const isMatch =
      meta &&
      !meta.is_demo &&
      card.dataset.symbol === meta.symbol &&
      card.dataset.source === meta.source;
    card.classList.toggle("active", Boolean(isMatch));
  });
}

function renderCachedShowcase(items) {
  const section = $("cached-showcase");
  const grid = $("cached-showcase-grid");
  if (!section || !grid) return;

  if (!items || !items.length) {
    section.classList.add("hidden");
    grid.innerHTML = "";
    return;
  }

  section.classList.remove("hidden");
  grid.innerHTML = items
    .map((item) => {
      const retCls = item.return_pct > 0 ? "val-pos" : item.return_pct < 0 ? "val-neg" : "";
      const bhCls = item.buy_hold_return_pct > 0 ? "val-pos" : item.buy_hold_return_pct < 0 ? "val-neg" : "";
      return `
        <article class="showcase-card" data-symbol="${escapeHtml(item.symbol)}" data-source="${escapeHtml(item.source)}">
          <div class="showcase-head">
            <span class="showcase-title">${escapeHtml(item.symbol)} · ${escapeHtml(item.label)}</span>
            <span class="badge-note">${escapeHtml(item.source)} 后复权</span>
          </div>
          <div class="showcase-metrics">
            <div class="showcase-metric-item">
              <span>策略总收益</span>
              <strong class="${retCls}">${formatNum(item.return_pct, "%")}</strong>
            </div>
            <div class="showcase-metric-item">
              <span>买入持有</span>
              <strong class="${bhCls}">${formatNum(item.buy_hold_return_pct, "%")}</strong>
            </div>
            <div class="showcase-metric-item">
              <span>最大回撤</span>
              <strong class="val-neg">${formatNum(item.max_drawdown_pct, "%")}</strong>
            </div>
            <div class="showcase-metric-item">
              <span>夏普 / 交易</span>
              <strong>${formatNum(item.sharpe_ratio, "")} / ${item.trades}次</strong>
            </div>
          </div>
          <div class="showcase-actions">
            <span>${escapeHtml(item.start_date)} ~ ${escapeHtml(item.end_date)} (${item.rows}日)</span>
            <button type="button" class="btn btn-ghost showcase-load-btn" data-symbol="${escapeHtml(item.symbol)}" data-source="${escapeHtml(item.source)}">
              查看实盘完整分析
            </button>
          </div>
        </article>
      `;
    })
    .join("");

  grid.querySelectorAll(".showcase-load-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("symbol").value = btn.dataset.symbol;
      $("source").value = btn.dataset.source;
      $("demo").checked = false;
      $("start").value = "";
      $("end").value = "";
      syncQuickChips();
      syncDemoNotice(false);
      runAnalysis(true);
    });
  });

  if (state.lastPayload) {
    syncShowcaseActive(state.lastPayload.meta);
  }
}

async function loadCachedShowcase() {
  try {
    const res = await fetch("/api/cached");
    if (!res.ok) return;
    const data = await res.json();
    renderCachedShowcase(data.items || []);
  } catch {
    // 忽略展示区异步加载异常，不影响主回测功能
  }
}

async function runAnalysis(runExperiments) {
  showError("");
  const reqBody = buildRequest(runExperiments);

  if (Number.isNaN(reqBody.cash) || reqBody.cash < 1000) {
    showError("初始资金必须为不小于 1000 的数字。");
    return;
  }
  if (reqBody.start && reqBody.end && reqBody.start >= reqBody.end) {
    showError("开始日期必须严格早于结束日期。");
    return;
  }
  if (
    (reqBody.strategy_type === "sma_cross" || reqBody.strategy_type === "hybrid_portfolio") &&
    reqBody.fast_window >= reqBody.slow_window
  ) {
    showError(`短期均线 (${reqBody.fast_window}) 必须严格小于长期均线 (${reqBody.slow_window})。`);
    return;
  }

  $("loading-bar").classList.remove("hidden");
  $("run-full-btn").disabled = true;
  $("run-fast-btn").disabled = true;

  try {
    const res = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(reqBody),
    });

    const rawText = await res.text();
    let data = null;
    if (rawText) {
      try {
        data = JSON.parse(rawText);
      } catch {
        data = null;
      }
    }

    if (!res.ok) {
      const detail =
        data && data.detail
          ? typeof data.detail === "string"
            ? data.detail
            : JSON.stringify(data.detail)
          : rawText.slice(0, 200).trim();
      throw new Error(detail ? `请求失败 (${res.status}): ${detail}` : `请求失败 (${res.status})`);
    }

    if (!data) {
      throw new Error(`服务器返回了非 JSON 响应 (${res.status}): ${rawText.slice(0, 120).trim()}`);
    }

    renderAll(data);
    if (!reqBody.demo && reqBody.run_experiments) {
      loadCachedShowcase();
    }
  } catch (err) {
    showError(err.message);
    $("status-pill").textContent = "执行失败 · 请检查参数或切换离线演示模式";
    $("status-pill").className = "pill pill-warn";
  } finally {
    $("loading-bar").classList.add("hidden");
    $("run-full-btn").disabled = false;
    $("run-fast-btn").disabled = false;
  }
}

function initUI() {
  ["fast_window", "slow_window", "bb_window", "bb_std", "sma_weight_pct", "stop_loss_pct"].forEach((id) => {
    $(id).addEventListener("input", syncSliderLabels);
  });
  syncSliderLabels();

  $("strategy_type").addEventListener("change", syncStrategyUI);
  syncStrategyUI();

  $("symbol").addEventListener("input", syncQuickChips);
  $("source").addEventListener("change", syncQuickChips);
  syncQuickChips();

  $("demo").addEventListener("change", () => {
    syncDemoNotice($("demo").checked);
  });
  syncDemoNotice($("demo").checked);

  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      $("symbol").value = chip.dataset.symbol;
      $("source").value = chip.dataset.source;
      syncQuickChips();
    });
  });

  document.querySelectorAll("#single-mode-root .tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll("#single-mode-root .tab").forEach((t) => t.classList.remove("active"));
      document.querySelectorAll("#single-mode-root .tab-panel").forEach((p) => p.classList.remove("active"));
      tab.classList.add("active");
      $(`tab-${tab.dataset.tab}`).classList.add("active");
    });
  });

  document.querySelectorAll(".rot-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".rot-tab").forEach((t) => t.classList.remove("active"));
      document.querySelectorAll(".rot-tab-panel").forEach((p) => p.classList.remove("active"));
      tab.classList.add("active");
      $(`rot-tab-${tab.dataset.rotTab}`).classList.add("active");
    });
  });

  document.querySelectorAll(".mode-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchAppMode(btn.dataset.appMode));
  });

  [
    "rot_lookback",
    "rot_rebalance_days",
    "rot_switch_buffer",
    "rot_stop_loss_pct",
    "rot_vol_window",
  ].forEach((id) => {
    $(id).addEventListener("input", syncRotationSliderLabels);
  });
  syncRotationSliderLabels();

  $("rot_demo").addEventListener("change", () => {
    if (state.appMode === "rotation") {
      syncDemoNotice($("rot_demo").checked);
    }
  });

  document.querySelectorAll(".rot-sym-cb").forEach((cb) => {
    cb.addEventListener("change", syncRotationTopKOptions);
  });
  $("rot_extra_symbols").addEventListener("input", syncRotationTopKOptions);
  syncRotationTopKOptions();

  $("run-rotation-btn").addEventListener("click", runRotationAnalysis);
  $("run-full-btn").addEventListener("click", () => runAnalysis(true));
  $("run-fast-btn").addEventListener("click", () => runAnalysis(false));

  const paperInitBtn = $("paper-init-btn");
  if (paperInitBtn) paperInitBtn.addEventListener("click", initPaperFromUI);
  const paperDailyBtn = $("paper-daily-btn");
  if (paperDailyBtn) paperDailyBtn.addEventListener("click", syncPaperDailyFromUI);

  // 加载本地已缓存实盘标的（如 518880 黄金ETF / 513100 纳指ETF）
  loadCachedShowcase();
  // 页面加载时自动用默认配置跑一次完整演示回测
  runAnalysis(true);
}

function syncRotationSliderLabels() {
  $("rot-lb-val").textContent = `${$("rot_lookback").value} 日`;
  $("rot-rb-val").textContent = `${$("rot_rebalance_days").value} 日`;
  $("rot-buf-val").textContent = `${Number($("rot_switch_buffer").value).toFixed(1)}%`;
  const sl = Number($("rot_stop_loss_pct").value);
  $("rot-sl-val").textContent = sl === 0 ? "关闭 (0%)" : `${sl}%`;
  $("rot-vw-val").textContent = `${$("rot_vol_window").value} 日`;
}

function switchAppMode(mode) {
  state.appMode = mode;
  document.querySelectorAll(".mode-tab").forEach((b) => {
    b.classList.toggle("active", b.dataset.appMode === mode);
  });
  const isRot = mode === "rotation";
  const isPaper = mode === "paper";
  $("single-mode-root").classList.toggle("hidden", isRot || isPaper);
  $("rotation-mode-root").classList.toggle("hidden", !isRot);
  $("paper-mode-root").classList.toggle("hidden", !isPaper);

  if (isPaper) {
    syncDemoNotice(false);
    const dl = $("download-report-btn");
    dl.classList.add("hidden");
    fetchPaperStatus();
    return;
  }

  if (isRot) {
    syncDemoNotice($("rot_demo").checked);
    if (!state.lastRotationPayload) {
      runRotationAnalysis();
    } else {
      const dl = $("download-report-btn");
      if (state.lastRotationPayload.artifacts) {
        dl.href = `${state.lastRotationPayload.artifacts.report_url}?t=${Date.now()}`;
        dl.download = "rotation_report.md";
        dl.classList.remove("hidden");
      }
    }
  } else {
    syncDemoNotice($("demo").checked);
    if (state.lastPayload && state.lastPayload.artifacts) {
      const dl = $("download-report-btn");
      dl.href = `${state.lastPayload.artifacts.report_url}?t=${Date.now()}`;
      dl.download = `${state.lastPayload.meta.symbol}_report.md`;
      dl.classList.remove("hidden");
    }
  }
}

function showRotError(msg) {
  const box = $("rot-form-error");
  if (!msg) {
    box.classList.add("hidden");
    box.textContent = "";
  } else {
    box.textContent = msg;
    box.classList.remove("hidden");
  }
}

function collectRotationSymbols() {
  const symbols = [];
  document.querySelectorAll(".rot-sym-cb:checked").forEach((cb) => {
    if (!symbols.includes(cb.value)) symbols.push(cb.value);
  });
  const extra = $("rot_extra_symbols").value.trim();
  if (extra) {
    extra.split(",").forEach((part) => {
      const s = part.trim();
      if (s && !symbols.includes(s)) symbols.push(s);
    });
  }
  return symbols;
}

function syncRotationTopKOptions() {
  const sel = $("rot_top_k");
  if (!sel) return;
  const maxK = Math.max(1, collectRotationSymbols().length);
  const prev = Number(sel.value) || 1;
  const targetVal = Math.min(prev, maxK);
  const opts = [];
  for (let k = 1; k <= maxK; k += 1) {
    const label =
      k === 1
        ? "Top-1（集中押注最强 1 只）"
        : k === 2
        ? "Top-2（分散持有前 2 名）"
        : `Top-${k}（同时持有前 ${k} 名）`;
    opts.push(`<option value="${k}">${label}</option>`);
  }
  sel.innerHTML = opts.join("");
  sel.value = String(targetVal);
}

function renderHoldingTimeline(segments, totalRows, startDate, endDate, symbols) {
  const box = $("rot-timeline-box");
  const legendEl = $("rot-timeline-legend");
  const summaryEl = $("rot-holding-summary");

  if (!segments || !segments.length) {
    box.innerHTML = `<p class="muted">暂无持仓时间轴数据</p>`;
    legendEl.innerHTML = "";
    summaryEl.innerHTML = "";
    return;
  }

  const dayTotals = {};
  segments.forEach((seg) => {
    dayTotals[seg.symbol] = (dayTotals[seg.symbol] || 0) + seg.days;
  });

  const sortedStates = Object.keys(dayTotals).sort((a, b) => {
    if (a === "CASH") return 1;
    if (b === "CASH") return -1;
    return dayTotals[b] - dayTotals[a];
  });
  const usedStates = sortedStates.length ? sortedStates : [...symbols, "CASH"];

  const colorMap = {};
  let fallbackIdx = 0;
  usedStates.forEach((label) => {
    if (ASSET_COLORS[label]) {
      colorMap[label] = ASSET_COLORS[label];
    } else {
      colorMap[label] = getSymbolColor(label, fallbackIdx);
      fallbackIdx += 1;
    }
  });

  const legendStates = usedStates.slice(0, 8);
  legendEl.innerHTML = legendStates
    .map(
      (sym) =>
        `<span><i class="dot" style="background:${colorMap[sym]};"></i>${escapeHtml(sym === "CASH" ? "CASH (空仓避险)" : sym)}</span>`
    )
    .join("");

  const segHtml = segments
    .map((seg, idx) => {
      const widthPct = Math.max(0.4, (seg.days / totalRows) * 100);
      const color = colorMap[seg.symbol] || getSymbolColor(seg.symbol, idx);
      return `<div class="timeline-seg" data-seg-idx="${idx}" style="width:${widthPct.toFixed(3)}%;background:${color};"></div>`;
    })
    .join("");

  box.innerHTML = `
    <div class="timeline-strip">${segHtml}</div>
    <div class="timeline-axis">
      <span>${escapeHtml(startDate)}</span>
      <span>共 ${totalRows} 个共同交易日（${segments.length} 个连续持仓区间）</span>
      <span>${escapeHtml(endDate)}</span>
    </div>
  `;

  summaryEl.innerHTML = Object.entries(dayTotals)
    .sort((a, b) => b[1] - a[1])
    .map(([sym, days]) => {
      const pct = ((days / totalRows) * 100).toFixed(1);
      return `<span class="improvement-badge"><i class="dot" style="background:${colorMap[sym] || "#94a3b8"};margin-right:6px;"></i>${escapeHtml(sym)}: ${days} 日 (${pct}%)</span>`;
    })
    .join("");

  const tooltip = $("chart-tooltip");
  box.querySelectorAll(".timeline-seg").forEach((el) => {
    el.addEventListener("mousemove", (evt) => {
      const seg = segments[Number(el.dataset.segIdx)];
      if (!seg) return;
      const retColor = seg.return_pct > 0 ? "#10b981" : seg.return_pct < 0 ? "#ef4444" : "#cbd5e1";
      tooltip.innerHTML = `
        <div><strong>持有标的: ${escapeHtml(seg.symbol)}</strong></div>
        <div>区间: ${escapeHtml(seg.start_date)} ~ ${escapeHtml(seg.end_date)}</div>
        <div>持有天数: ${seg.days} 个交易日</div>
        <div style="color:${retColor};">区间净值变化: ${seg.return_pct >= 0 ? "+" : ""}${Number(seg.return_pct).toFixed(2)}%</div>
      `;
      tooltip.classList.remove("hidden");
      positionTooltip(evt);
    });
    el.addEventListener("mouseleave", () => {
      tooltip.classList.add("hidden");
    });
  });
}

function renderRotationAll(payload) {
  state.lastRotationPayload = payload;
  const { meta, metrics, series, holding_segments, trades, experiment_1, experiment_2, experiment_3, experiment_4, artifacts } = payload;

  syncDemoNotice(meta.is_demo);
  const pill = $("status-pill");
  const modeTag = meta.is_demo ? "离线合成演示" : "本地缓存/实盘";
  const topKTag = `Top-${meta.top_k || 1}`;
  const weightTag = meta.weighting_method === "inv_vol" ? "波动倒数" : "等权";
  const havenTag = meta.safe_haven_symbol ? `避险${meta.safe_haven_symbol}` : "现金避险";
  pill.textContent = `动量轮动 ${topKTag}·${weightTag}·${havenTag} [${meta.symbols.join("/")}] · ${modeTag} · ${meta.start_date} ~ ${meta.end_date} (${meta.rows} 日)`;
  pill.className = "pill pill-ok";

  setMetricCard("rot-kpi-return", metrics.return_pct, "%", true);
  setMetricCard("rot-kpi-ew", metrics.equal_weight_return_pct, "%", true);
  setMetricCard("rot-kpi-dd", metrics.max_drawdown_pct, "%", true);
  setMetricCard("rot-kpi-sharpe", metrics.sharpe_ratio, "", false);
  $("rot-kpi-trades").textContent = String(metrics.trades);
  const defRatio = metrics.defensive_ratio_pct !== undefined && metrics.defensive_ratio_pct !== null
    ? metrics.defensive_ratio_pct
    : metrics.cash_ratio_pct;
  $("rot-kpi-sl").textContent = `${metrics.stop_loss_count} 次 / ${formatNum(defRatio, "%", 1)}`;

  const assetLines = meta.symbols.map((sym, idx) => ({
    symbol: sym,
    values: series.asset_equities[sym],
    color: getSymbolColor(sym, idx),
    width: 1.25,
  }));

  $("rot-equity-legend").innerHTML = [
    `<span><i class="dot dot-equity"></i>当前轮动策略</span>`,
    `<span><i class="dot dot-bh"></i>等权持有 (1/N)</span>`,
    ...assetLines.map(
      (l) => `<span><i class="dot" style="background:${l.color};"></i>${escapeHtml(l.symbol)}</span>`
    ),
  ].join("");

  renderLineChart("rot-equity-chart-box", {
    dates: series.dates,
    lines: [
      { values: series.rotation_equity, color: "#38bdf8", width: 2.8 },
      { values: series.equal_weight_equity, color: "#f59e0b", width: 1.7 },
      ...assetLines,
    ],
    formatTooltip: (i) => {
      const assetRows = assetLines
        .map(
          (l) =>
            `<div style="color:${l.color};">${escapeHtml(l.symbol)}: ${formatNum(l.values[i], "", 0)}</div>`
        )
        .join("");
      return `
        <div><strong>${series.dates[i]}</strong>（持仓: <strong>${escapeHtml(series.holdings[i])}</strong>）</div>
        <div style="color:#38bdf8;"><strong>轮动策略:</strong> ${formatNum(series.rotation_equity[i], "", 0)}</div>
        <div style="color:#f59e0b;">等权基准: ${formatNum(series.equal_weight_equity[i], "", 0)}</div>
        ${assetRows}
      `;
    },
  });

  renderHoldingTimeline(holding_segments, meta.rows, meta.start_date, meta.end_date, meta.symbols);

  // 实验 1：Top-1 vs Top-2 (无硬止损 / 方案 A / 方案 B) vs 等权持有
  if (experiment_1) {
    const shortExp1Label = (name, idx) => {
      if (!name) return `方案 ${idx + 1}`;
      if (name.includes("等权")) return "等权 1/N";
      const prefix = name.startsWith("Top-1") ? "T1" : name.startsWith("Top-2") ? "T2" : "";
      if (name.includes("无硬止损")) return prefix ? `${prefix} 无止损` : "无止损";
      if (name.includes("方案 A")) return prefix ? `${prefix} 方案A` : "方案A";
      if (name.includes("方案 B")) return prefix ? `${prefix} 方案B` : "方案B";
      return name;
    };
    const barColors = ["#a78bfa", "#10b981", "#38bdf8", "#c084fc", "#fb7185", "#22d3ee", "#f59e0b"];
    renderComparisonBars(
      "rot-exp1-bars",
      experiment_1.rows.map((r, idx) => ({
        label: shortExp1Label(r["方案"], idx),
        value: r["Return [%]"],
        color: r["方案"] && r["方案"].includes("等权") ? "#f59e0b" : barColors[idx % barColors.length],
      }))
    );
    renderTable("rot-exp1-table", experiment_1.rows);
    renderNotes("rot-exp1-notes", experiment_1.interpretations);

    const exp1LineItems = [
      { key: "scheme_b_equity", label: "Top-1 方案B（替补）", color: "#38bdf8", width: 2.1 },
      { key: "scheme_a_equity", label: "Top-1 方案A（冷静）", color: "#10b981", width: 2.1 },
      { key: "no_sl_equity", label: "Top-1 无止损", color: "#a78bfa", width: 1.5 },
    ];
    if (series.top2_scheme_b_equity && series.top2_scheme_a_equity) {
      exp1LineItems.push(
        { key: "top2_scheme_b_equity", label: "Top-2 方案B（替补）", color: "#22d3ee", width: 2.2 },
        { key: "top2_scheme_a_equity", label: "Top-2 方案A（冷静）", color: "#fb7185", width: 2.2 },
        { key: "top2_no_sl_equity", label: "Top-2 无止损", color: "#c084fc", width: 1.5 }
      );
    }
    exp1LineItems.push({ key: "equal_weight_equity", label: "等权持有 (1/N)", color: "#f59e0b", width: 1.7 });

    const activeExp1Lines = exp1LineItems.filter((item) => Array.isArray(series[item.key]) && series[item.key].length);
    const legendEl = $("rot-exp1-lines-legend");
    if (legendEl) {
      legendEl.innerHTML = activeExp1Lines
        .map((item) => `<span><i class="dot" style="background:${item.color};"></i>${escapeHtml(item.label)}</span>`)
        .join("");
    }

    renderLineChart("rot-exp1-lines", {
      dates: series.dates,
      lines: activeExp1Lines.map((item) => ({
        values: series[item.key],
        color: item.color,
        width: item.width,
      })),
      formatTooltip: (i) => {
        const rows = activeExp1Lines
          .map(
            (item) =>
              `<div style="color:${item.color};">${escapeHtml(item.label)}: ${formatNum(series[item.key][i], "", 0)}</div>`
          )
          .join("");
        return `<div><strong>${series.dates[i]}</strong></div>${rows}`;
      },
    });
  }

  // 实验 2
  if (experiment_2) {
    renderComparisonBars(
      "rot-exp2-bars",
      experiment_2.rows.map((r) => ({
        label: `${r["调仓周期"]} / ${r["防抖阈值"]}`,
        value: r["Return [%]"],
      }))
    );
    renderTable("rot-exp2-table", experiment_2.rows);
    renderNotes("rot-exp2-notes", experiment_2.interpretations);
  }

  // 实验 3
  if (experiment_3) {
    $("rot-exp3-best-badge").textContent = `训练集最优: lb=${experiment_3.best_lookback}, rb=${experiment_3.best_rebalance_days}`;
    $("rot-exp3-split").innerHTML = `
      <div class="split-block split-train">
        <strong>训练集 (前 60% In-Sample)</strong>
        <div>${experiment_3.train_start} ~ ${experiment_3.train_end}（${experiment_3.train_rows} 日）</div>
      </div>
      <div class="split-block split-test">
        <strong>测试集 (后 40% Out-of-Sample)</strong>
        <div>${experiment_3.test_start} ~ ${experiment_3.test_end}（${experiment_3.test_rows} 日）</div>
      </div>
    `;
    renderTable("rot-exp3-table", experiment_3.summary_rows);
    renderNotes("rot-exp3-notes", experiment_3.interpretations);
    renderTable("rot-exp3-grid-table", experiment_3.grid_top_rows);
  }

  // 实验 4：防守与加权消融对比
  if (experiment_4) {
    $("rot-exp4-badge").textContent = `OOS 区间: ${experiment_4.oos_start} ~ ${experiment_4.oos_end}`;
    renderTable("rot-exp4-table", experiment_4.rows);
    renderNotes("rot-exp4-notes", experiment_4.interpretations);

    const havenSym = experiment_4.safe_haven_symbol || "511010";
    const exp4LineItems = [
      { key: "exp4_iv_haven_equity", label: `波动率倒数 + ${havenSym} 国债`, color: "#38bdf8", width: 2.5 },
      { key: "exp4_eq_haven_equity", label: `等权 + ${havenSym} 国债`, color: "#10b981", width: 2.0 },
      { key: "exp4_iv_cash_equity", label: "波动率倒数 + 现金", color: "#c084fc", width: 1.8 },
      { key: "exp4_eq_cash_equity", label: "等权 + 现金（基线）", color: "#fb7185", width: 1.6 },
      { key: "exp4_ew_equity", label: "等权持有 (1/N)", color: "#f59e0b", width: 1.6 },
    ].filter((item) => Array.isArray(series[item.key]) && series[item.key].length);

    const exp4Dates = series.exp4_dates || series.dates;
    const exp4Legend = $("rot-exp4-lines-legend");
    if (exp4Legend) {
      exp4Legend.innerHTML = exp4LineItems
        .map((item) => `<span><i class="dot" style="background:${item.color};"></i>${escapeHtml(item.label)}</span>`)
        .join("");
    }
    renderLineChart("rot-exp4-lines", {
      dates: exp4Dates,
      lines: exp4LineItems.map((item) => ({
        values: series[item.key],
        color: item.color,
        width: item.width,
      })),
      formatTooltip: (i) => {
        const rows = exp4LineItems
          .map(
            (item) =>
              `<div style="color:${item.color};">${escapeHtml(item.label)}: ${formatNum(series[item.key][i], "", 0)}</div>`
          )
          .join("");
        return `<div><strong>${exp4Dates[i]}</strong></div>${rows}`;
      },
    });
  }

  // 换仓流水与报告
  $("rot-trades-badge").textContent = `${trades.length} 笔`;
  renderTable(
    "rot-trades-table",
    trades.map((t, idx) => ({
      "序号": idx + 1,
      "信号日": t.signal_date,
      "成交日 (T+1开盘)": t.date,
      "动作": t.action,
      "调仓方向": `${t.from_symbol} -> ${t.to_symbol}`,
      "触发原因": t.reason,
      "卖出价": t.sell_price,
      "买入价": t.buy_price,
      "手续费": t.fee,
      "调仓后净值": t.equity_after,
    }))
  );

  if (artifacts) {
    const dl = $("download-report-btn");
    dl.href = `${artifacts.report_url}?t=${Date.now()}`;
    dl.download = "rotation_report.md";
    dl.classList.remove("hidden");
    $("rot-markdown-preview").textContent = artifacts.markdown_report;
  }
}

async function runRotationAnalysis() {
  showRotError("");
  const symbols = collectRotationSymbols();
  if (symbols.length < 2) {
    showRotError("请至少勾选或输入 2 只不同的 ETF 标的。");
    return;
  }
  const rawCash = $("rot_cash").value.trim();
  const cashNum = rawCash === "" ? NaN : Number(rawCash);
  if (Number.isNaN(cashNum) || cashNum < 1000) {
    showRotError("初始资金必须为不小于 1000 的数字。");
    return;
  }

  const slPct = Number($("rot_stop_loss_pct").value);
  const reqBody = {
    symbols,
    source: "auto",
    demo: $("rot_demo").checked,
    cash: cashNum,
    commission: Number($("rot_commission").value),
    top_k: Number($("rot_top_k").value) || 1,
    lookback: Number($("rot_lookback").value),
    rebalance_days: Number($("rot_rebalance_days").value),
    use_cash_filter: $("rot_use_cash_filter").checked,
    switch_buffer: Number($("rot_switch_buffer").value) / 100.0,
    stop_loss: slPct === 0 ? null : slPct / 100.0,
    stop_loss_action: $("rot_stop_loss_action").value,
    safe_haven_symbol: $("rot_safe_haven").value || null,
    weighting_method: $("rot_weighting_method").value,
    vol_window: Number($("rot_vol_window").value) || 20,
  };

  $("rot-loading-bar").classList.remove("hidden");
  $("run-rotation-btn").disabled = true;

  try {
    const res = await fetch("/api/rotation", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(reqBody),
    });
    const rawText = await res.text();
    let data = null;
    if (rawText) {
      try {
        data = JSON.parse(rawText);
      } catch {
        data = null;
      }
    }
    if (!res.ok) {
      const detail =
        data && data.detail
          ? typeof data.detail === "string"
            ? data.detail
            : JSON.stringify(data.detail)
          : rawText.slice(0, 200).trim();
      throw new Error(detail ? `请求失败 (${res.status}): ${detail}` : `请求失败 (${res.status})`);
    }
    if (!data) {
      throw new Error(`服务器返回了非 JSON 响应 (${res.status})`);
    }
    renderRotationAll(data);
  } catch (err) {
    showRotError(err.message);
    $("status-pill").textContent = "轮动执行失败 · 请检查数据源或勾选离线演示模式";
    $("status-pill").className = "pill pill-warn";
  } finally {
    $("rot-loading-bar").classList.add("hidden");
    $("run-rotation-btn").disabled = false;
  }
}

function showPaperError(msg) {
  const box = $("paper-error");
  if (!box) return;
  if (!msg) {
    box.classList.add("hidden");
    box.textContent = "";
  } else {
    box.textContent = msg;
    box.classList.remove("hidden");
  }
}

async function parseJsonResponse(res) {
  const rawText = await res.text();
  let data = null;
  if (rawText) {
    try {
      data = JSON.parse(rawText);
    } catch {
      data = null;
    }
  }
  if (!res.ok) {
    const detail =
      data && data.detail
        ? typeof data.detail === "string"
          ? data.detail
          : JSON.stringify(data.detail)
        : rawText.slice(0, 200).trim();
    throw new Error(detail ? `请求失败 (${res.status}): ${detail}` : `请求失败 (${res.status})`);
  }
  if (!data) {
    throw new Error(`服务器返回了非 JSON 响应 (${res.status})`);
  }
  return data;
}

function renderPaperDashboard(payload) {
  showPaperError("");
  const uninitCard = $("paper-uninit-card");
  const dash = $("paper-dashboard");

  if (!payload || !payload.initialized) {
    uninitCard.classList.remove("hidden");
    dash.classList.add("hidden");
    $("status-pill").textContent = "本地模拟盘 · 尚未初始化";
    $("status-pill").className = "pill pill-neutral";
    return;
  }

  uninitCard.classList.add("hidden");
  dash.classList.remove("hidden");

  const { summary, config, holdings, pending_orders, qdii_alerts, recent_trades, nav_history, daily_result, report_url } = payload;
  syncDemoNotice(Boolean(config && config.demo));

  const pill = $("status-pill");
  pill.textContent = `本地模拟盘 v1.0 · 估值日 ${summary.as_of_date} · Alpha ${summary.alpha_pct >= 0 ? "+" : ""}${formatNum(summary.alpha_pct, "%", 2)}`;
  pill.className = "pill pill-ok";

  if (report_url) {
    const dl = $("download-report-btn");
    dl.href = `${report_url}?t=${Date.now()}`;
    dl.download = "paper_status.md";
    dl.classList.remove("hidden");
  }

  const rebCycle = config ? Number(config.rebalance_days || 5) : 5;
  const daysSince = Number(summary.trading_days_since_rebalance || 0);
  const daysLeft = Math.max(0, rebCycle - daysSince);
  $("paper-sync-info").textContent = `上次完成收盘处理: ${summary.last_processed_date || summary.as_of_date} | 上次信号日: ${summary.last_signal_date || "尚未建仓"} | 距下次周期检查: ${daysLeft} 个交易日`;

  const syncMsgEl = $("paper-sync-msg");
  if (daily_result && daily_result.message) {
    syncMsgEl.textContent = daily_result.message;
    syncMsgEl.classList.remove("hidden");
  } else {
    syncMsgEl.classList.add("hidden");
  }

  $("paper-kpi-asset").textContent = formatNum(summary.total_asset, "", 2);
  $("paper-kpi-asset").className = "kpi-value";
  setMetricCard("paper-kpi-ret", summary.return_pct, "%", true);
  setMetricCard("paper-kpi-dd", summary.max_drawdown_pct, "%", true);
  setMetricCard("paper-kpi-bench", summary.benchmark_return_pct, "%", true);
  setMetricCard("paper-kpi-alpha", summary.alpha_pct, "%", true);

  if (Array.isArray(nav_history) && nav_history.length >= 2) {
    const dates = nav_history.map((r) => r.date);
    const portVals = nav_history.map((r) => Number(r.total_asset));
    const benchVals = nav_history.map((r) => Number(r.benchmark_asset));
    renderLineChart("paper-nav-chart-box", {
      dates,
      lines: [
        { values: portVals, color: "#38bdf8", width: 2.6 },
        { values: benchVals, color: "#f59e0b", width: 1.8 },
      ],
      formatTooltip: (i) => `
        <div><strong>${dates[i]}</strong></div>
        <div style="color:#38bdf8;">v1.0 模拟盘: ${formatNum(portVals[i], "", 2)} (${formatNum(nav_history[i].return_pct, "%", 2)})</div>
        <div style="color:#f59e0b;">1/N 影子基准: ${formatNum(benchVals[i], "", 2)} (${formatNum(nav_history[i].benchmark_return_pct, "%", 2)})</div>
      `,
    });
  } else {
    $("paper-nav-chart-box").innerHTML = `<p class="muted" style="padding:18px 8px;">已建立初始建仓基准快照（当前共 ${(nav_history || []).length} 个交易日）。当市场进入下一交易日后点击「立即同步至最新交易日」，即可绘制每日净值对比折线图。</p>`;
  }

  const orders = Array.isArray(pending_orders) ? pending_orders : [];
  $("paper-pending-badge").textContent = `${orders.length} 笔待执行`;
  const qdiiBox = $("paper-qdii-alert");
  if (Array.isArray(qdii_alerts) && qdii_alerts.length > 0) {
    qdiiBox.textContent = `跨境溢价提醒：待买入订单含 QDII 标的 (${qdii_alerts.join(", ")})，请在下一交易日开盘前核对券商实时 IOPV 溢价率；若溢价过高，可在 CLI 使用 paper_trader.py execute --skip ${qdii_alerts[0]} 跳过。`;
    qdiiBox.classList.remove("hidden");
  } else {
    qdiiBox.classList.add("hidden");
  }

  if (orders.length > 0) {
    renderTable(
      "paper-pending-table",
      orders.map((o) => ({
        "信号日": o.signal_date || summary.last_signal_date || "-",
        "方向": o.side === "SELL" ? "卖出" : "买入",
        "标的": o.symbol,
        "计划股数": o.shares,
        "参考收盘价": o.est_price,
        "估算金额": o.est_amount,
        "目标权重": `${((Number(o.target_weight) || 0) * 100).toFixed(1)}%`,
        "原因": o.reason,
      }))
    );
  } else {
    $("paper-pending-table").innerHTML = `<p class="muted">当前无待执行调仓订单（处于持仓观察期或已命中 5% 权重防抖带）。</p>`;
  }

  $("paper-cash-badge").textContent = `可用现金: ${formatNum(summary.cash, "", 2)} (${formatNum(summary.cash_pct, "%", 1)})`;
  if (Array.isArray(holdings) && holdings.length > 0) {
    renderTable("paper-holdings-table", holdings);
  } else {
    $("paper-holdings-table").innerHTML = `<p class="muted">当前为空仓状态（100% 现金）。</p>`;
  }

  const tradeList = Array.isArray(recent_trades) ? recent_trades : [];
  $("paper-trades-badge").textContent = `${summary.trade_count} 笔成交 · 累计佣金 ${formatNum(summary.total_commission, "", 2)}`;
  if (tradeList.length > 0) {
    renderTable(
      "paper-trades-table",
      tradeList.map((t) => ({
        "成交日": t.date,
        "标的": t.symbol,
        "方向": t.side,
        "股数": t.shares,
        "成交价": t.price,
        "成交额": t.amount,
        "佣金": t.commission,
        "备注": t.reason,
      }))
    );
  } else {
    $("paper-trades-table").innerHTML = `<p class="muted">暂无历史成交记录。</p>`;
  }
}

async function fetchPaperStatus() {
  showPaperError("");
  $("paper-loading-bar").classList.remove("hidden");
  try {
    const res = await fetch("/api/paper/status");
    const data = await parseJsonResponse(res);
    renderPaperDashboard(data);
  } catch (err) {
    showPaperError(err.message);
  } finally {
    $("paper-loading-bar").classList.add("hidden");
  }
}

async function initPaperFromUI() {
  showPaperError("");
  const cashVal = Number($("paper_init_cash").value);
  if (Number.isNaN(cashVal) || cashVal < 1000) {
    showPaperError("初始本金必须为不小于 1000 的数字。");
    return;
  }
  $("paper-loading-bar").classList.remove("hidden");
  $("paper-init-btn").disabled = true;
  try {
    const res = await fetch("/api/paper/init", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        cash: cashVal,
        commission: Number($("paper_init_commission").value),
        min_commission: Number($("paper_init_min_comm").value),
        demo: $("paper_init_demo").checked,
      }),
    });
    const data = await parseJsonResponse(res);
    renderPaperDashboard(data);
  } catch (err) {
    showPaperError(err.message);
  } finally {
    $("paper-loading-bar").classList.add("hidden");
    $("paper-init-btn").disabled = false;
  }
}

async function syncPaperDailyFromUI() {
  showPaperError("");
  $("paper-loading-bar").classList.remove("hidden");
  $("paper-daily-btn").disabled = true;
  try {
    const res = await fetch("/api/paper/daily", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
    });
    const data = await parseJsonResponse(res);
    renderPaperDashboard(data);
  } catch (err) {
    showPaperError(err.message);
  } finally {
    $("paper-loading-bar").classList.add("hidden");
    $("paper-daily-btn").disabled = false;
  }
}

document.addEventListener("DOMContentLoaded", initUI);
