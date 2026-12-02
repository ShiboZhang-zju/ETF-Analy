"""报告与交互式图表生成模块。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.experiments import ExperimentCResult


def _format_cell(value: object) -> str:
    """将表格单元格值格式化为可读字符串。"""
    if pd.isna(value):
        return "-"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return f"{value}"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def df_to_markdown(df: pd.DataFrame) -> str:
    """无第三方 tabulate 依赖的 DataFrame 转 Markdown 表格工具。"""
    headers = [str(col) for col in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        cells = [_format_cell(row[col]) for col in df.columns]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _interpret_baseline(stats: pd.Series) -> list[str]:
    """生成基准回测的自动解读要点。"""
    strat_ret = float(stats["Return [%]"])
    bh_ret = float(stats["Buy & Hold Return [%]"])
    max_dd = float(stats["Max. Drawdown [%]"])
    trades = int(stats["# Trades"])

    notes: list[str] = []
    if strat_ret > bh_ret:
        notes.append(
            f"- **跑赢买入持有**：基准策略总收益为 `{strat_ret:.2f}%`，高于同期买入持有收益 `{bh_ret:.2f}%`（超额 `{strat_ret - bh_ret:+.2f}%`）。"
        )
    else:
        notes.append(
            f"- **未跑赢买入持有**：基准策略总收益为 `{strat_ret:.2f}%`，低于同期买入持有收益 `{bh_ret:.2f}%`（差距 `{strat_ret - bh_ret:+.2f}%`），说明趋势跟踪在单边上涨或震荡市中存在踏空/摩擦损耗。"
        )
    notes.append(f"- **风险与交易频率**：回测期间共完成 `{trades}` 笔交易，最大回撤为 `{max_dd:.2f}%`。")
    return notes


def _interpret_exp_a(exp_a_df: pd.DataFrame) -> list[str]:
    """生成实验 A（止损敏感性）自动解读。"""
    no_sl = exp_a_df.iloc[0]
    best_ret_row = exp_a_df.loc[exp_a_df["Return [%]"].idxmax()]
    min_dd_row = exp_a_df.loc[exp_a_df["Max. Drawdown [%]"].idxmax()]  # 回撤为负数，值越大回撤越小

    return [
        f"- **最高收益配置**：止损阈值 `{best_ret_row['止损阈值']}` 获得最高收益 `{best_ret_row['Return [%]']:.2f}%`（最大回撤 `{best_ret_row['Max. Drawdown [%]']:.2f}%`，交易 `{int(best_ret_row['# Trades'])}` 次）。",
        f"- **最小回撤配置**：止损阈值 `{min_dd_row['止损阈值']}` 回撤控制最好（`{min_dd_row['Max. Drawdown [%]']:.2f}%`），对比关闭止损时的回撤 `{no_sl['Max. Drawdown [%]']:.2f}%` 与交易 `{int(no_sl['# Trades'])}` 次，可直观看到过紧止损会增加被震荡洗出的次数。",
    ]


def _interpret_exp_b(exp_b_df: pd.DataFrame) -> list[str]:
    """生成实验 B（手续费摩擦）自动解读。"""
    notes: list[str] = []
    if exp_b_df.empty or "策略类型" not in exp_b_df.columns:
        return notes

    labels = list(dict.fromkeys(exp_b_df["策略类型"].astype(str).tolist()))
    if len(labels) == 1:
        only_label = labels[0]
        subset = exp_b_df.sort_values("commission")
        low_fee = subset.iloc[0]
        high_fee = subset.iloc[-1]
        drop = float(low_fee["Return [%]"]) - float(high_fee["Return [%]"])
        notes.append(
            f"- **组合手续费摩擦评估**：`{only_label}` 共交易 `{int(low_fee['# Trades'])}` 次，单边费率从 `{low_fee['单边手续费']}` 升至 `{high_fee['单边手续费']}` 时，净收益变化 `{-drop:+.2f}%`（从 `{low_fee['Return [%]']:.2f}%` 降至 `{high_fee['Return [%]']:.2f}%`）。"
        )
    elif len(labels) >= 2:
        high_label, low_label = labels[0], labels[1]
        high_freq = exp_b_df[exp_b_df["策略类型"] == high_label]
        low_freq = exp_b_df[exp_b_df["策略类型"] == low_label]

        hf_low_fee = high_freq.sort_values("commission").iloc[0]
        hf_high_fee = high_freq.sort_values("commission").iloc[-1]
        lf_low_fee = low_freq.sort_values("commission").iloc[0]
        lf_high_fee = low_freq.sort_values("commission").iloc[-1]

        hf_drop = float(hf_low_fee["Return [%]"]) - float(hf_high_fee["Return [%]"])
        lf_drop = float(lf_low_fee["Return [%]"]) - float(lf_high_fee["Return [%]"])
        notes.append(
            f"- **高频摩擦侵蚀更显著**：`{high_label}` 共交易 `{int(hf_low_fee['# Trades'])}` 次，手续费从 `{hf_low_fee['单边手续费']}` 升至 `{hf_high_fee['单边手续费']}` 时，净收益变化 `{-hf_drop:+.2f}%`（从 `{hf_low_fee['Return [%]']:.2f}%` 降至 `{hf_high_fee['Return [%]']:.2f}%`）。"
        )
        notes.append(
            f"- **低频成本钝化**：`{low_label}` 仅交易 `{int(lf_low_fee['# Trades'])}` 次，同幅手续费上升仅带来 `{-lf_drop:+.2f}%` 的收益变化（从 `{lf_low_fee['Return [%]']:.2f}%` 到 `{lf_high_fee['Return [%]']:.2f}%`）。"
        )
    return notes


def _interpret_exp_c(exp_c: ExperimentCResult) -> list[str]:
    """生成实验 C（样本内外防过拟合）自动解读。"""
    notes: list[str] = []
    best_label = exp_c.best_param_label or f"{exp_c.best_fast}/{exp_c.best_slow}"
    default_label = exp_c.default_param_label or "20/60"
    decay = exp_c.oos_best_return - exp_c.in_sample_best_return
    if exp_c.oos_best_return < exp_c.in_sample_best_return:
        notes.append(
            f"- **样本外收益衰减**：训练集最优参数 `({best_label})` 在样本内收益达 `{exp_c.in_sample_best_return:.2f}%`，但锁死放到后 40% 测试集后收益为 `{exp_c.oos_best_return:.2f}%`（变化 `{decay:+.2f}%`），印证历史最优参数可能包含过拟合噪音。"
        )
    else:
        notes.append(
            f"- **样本外保持稳健**：训练集最优参数 `({best_label})` 在测试集收益为 `{exp_c.oos_best_return:.2f}%`（训练集 `{exp_c.in_sample_best_return:.2f}%`），未出现明显衰减。"
        )

    if exp_c.oos_best_return > exp_c.oos_buy_hold_return:
        notes.append(
            f"- **样本外 vs 躺平基准**：锁定最优参数在测试集跑赢了同期买入持有基准（`{exp_c.oos_best_return:.2f}%` vs `{exp_c.oos_buy_hold_return:.2f}%`）；同期默认 `{default_label}` 参数收益为 `{exp_c.oos_default_return:.2f}%`。"
        )
    else:
        notes.append(
            f"- **样本外 vs 躺平基准**：锁定最优参数在测试集收益（`{exp_c.oos_best_return:.2f}%`）未跑赢同期买入持有基准（`{exp_c.oos_buy_hold_return:.2f}%`）；同期默认 `{default_label}` 参数收益为 `{exp_c.oos_default_return:.2f}%`。"
        )
    return notes


def save_baseline_plot(bt, output_html_path: str | Path) -> Path:
    """保存交互式 HTML 回测图，强制禁用自动打开浏览器。"""
    path = Path(output_html_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bt.plot(filename=str(path), open_browser=False)
    return path


def generate_markdown_report(
    symbol: str,
    source: str,
    data: pd.DataFrame,
    cash: float,
    commission: float,
    baseline_stats: pd.Series | dict,
    exp_a_df: pd.DataFrame,
    exp_b_df: pd.DataFrame,
    exp_c: ExperimentCResult,
    output_md_path: str | Path,
    html_path: str | Path,
    is_demo: bool = False,
    strategy_type: str = "sma_cross",
    strategy_label: str = "",
    hybrid_comparison_df: pd.DataFrame | None = None,
) -> Path:
    """汇总基准回测与三组对照实验，写入 Markdown 总结报告。"""
    path = Path(output_md_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    sharpe_val = baseline_stats.get("Sharpe Ratio", float("nan"))
    win_rate_val = baseline_stats.get("Win Rate [%]", float("nan"))

    baseline_table = pd.DataFrame(
        [
            {
                "标的": symbol,
                "数据区间": f"{data.index.min().strftime('%Y-%m-%d')} ~ {data.index.max().strftime('%Y-%m-%d')}",
                "交易日数": len(data),
                "Return [%]": float(baseline_stats["Return [%]"]),
                "Buy & Hold Return [%]": float(baseline_stats["Buy & Hold Return [%]"]),
                "Max. Drawdown [%]": float(baseline_stats["Max. Drawdown [%]"]),
                "Sharpe Ratio": float(sharpe_val) if pd.notna(sharpe_val) else float("nan"),
                "# Trades": int(baseline_stats["# Trades"]),
                "Win Rate [%]": float(win_rate_val) if pd.notna(win_rate_val) else float("nan"),
            }
        ]
    )

    data_mode_note = "离线合成行情 (`--demo`)" if is_demo else f"`{source}`"
    is_bb = strategy_type == "bollinger_mr"
    is_hybrid = strategy_type == "hybrid_portfolio"
    baseline_title = strategy_label or (
        "多策略组合（双均线 + 布林带）"
        if is_hybrid
        else ("布林带均值回归（20 日 / 2.0σ + 5% 硬止损）" if is_bb else "SMA 20/60 + 5% 硬止损")
    )
    exp_a_scope = (
        "固定当前组合参数与权重"
        if is_hybrid
        else ("固定当前布林带参数" if is_bb else "固定当前均线参数")
    )
    if is_hybrid:
        best_param_desc = f"`{exp_c.best_param_label}`（固定权重与参数闭卷对比）"
    elif is_bb:
        best_param_desc = f"`bb_window={exp_c.best_bb_window}, bb_std={exp_c.best_bb_std}`"
    else:
        best_param_desc = f"`fast_window={exp_c.best_fast}, slow_window={exp_c.best_slow}`（约束 `fast < slow`）"

    baseline_section_md = (
        df_to_markdown(hybrid_comparison_df)
        if is_hybrid and hybrid_comparison_df is not None
        else df_to_markdown(baseline_table)
    )

    sections = [
        f"# {symbol} 单只宽基 ETF 分析与回测报告",
        "",
        f"- **数据源**: {data_mode_note}",
        f"- **策略流派**: `{strategy_type}` ({baseline_title})",
        f"- **回测区间**: `{data.index.min().strftime('%Y-%m-%d')}` 至 `{data.index.max().strftime('%Y-%m-%d')}`（共 `{len(data)}` 个交易日）",
        f"- **初始资金**: `{cash:,.0f}` | **单边手续费**: `{commission * 100:.2f}%` | **成交机制**: 收盘出信号、次日开盘成交 (`trade_on_close=False`)",
        f"- **交互式图表**: `{Path(html_path).as_posix()}`",
        "",
        f"## 1. 基准回测（{baseline_title}）",
        "",
        baseline_section_md,
        "",
        "**自动解读：**",
        *_interpret_baseline(baseline_stats),
        "",
        f"## 2. 实验 A：止损敏感性对照（{exp_a_scope}，单边手续费 {commission * 100:.2f}%）",
        "",
        df_to_markdown(exp_a_df),
        "",
        "**自动解读：**",
        *_interpret_exp_a(exp_a_df),
        "",
        "## 3. 实验 B：交易成本与信号频率摩擦对照",
        "",
        df_to_markdown(exp_b_df.drop(columns=["commission"], errors="ignore")),
        "",
        "**自动解读：**",
        *_interpret_exp_b(exp_b_df),
        "",
        "## 4. 实验 C：样本内外“闭卷考”防过拟合测试",
        "",
        f"- **训练集 (前 60%)**: `{exp_c.train_start}` ~ `{exp_c.train_end}`（`{exp_c.train_rows}` 条）",
        f"- **测试集 (后 40%)**: `{exp_c.test_start}` ~ `{exp_c.test_end}`（`{exp_c.test_rows}` 条）",
        f"- **参数方案**: {best_param_desc}",
        "",
        df_to_markdown(exp_c.summary_df),
        "",
        "**自动解读：**",
        *_interpret_exp_c(exp_c),
        "",
    ]

    path.write_text("\n".join(sections), encoding="utf-8")
    return path


def _interpret_rotation_exp1(exp1_df: pd.DataFrame) -> list[str]:
    """生成轮动实验 1（Top-1 vs Top-2 与止损机制对比）自动解读。"""
    if exp1_df.empty or len(exp1_df) < 4:
        return []
    if len(exp1_df) >= 7:
        t1_no_sl = exp1_df.iloc[0]
        t1_a = exp1_df.iloc[1]
        t1_b = exp1_df.iloc[2]
        t2_no_sl = exp1_df.iloc[3]
        t2_a = exp1_df.iloc[4]
        t2_b = exp1_df.iloc[5]
        ew = exp1_df.iloc[6]
        t1_best = max([t1_no_sl, t1_a, t1_b], key=lambda r: r["Return [%]"])
        t2_best = max([t2_no_sl, t2_a, t2_b], key=lambda r: r["Return [%]"])
        return [
            f"- **集中 vs 分散（Top-1 vs Top-2）**：`Top-1` 无止损收益 `{t1_no_sl['Return [%]']:.2f}%`（回撤 `{t1_no_sl['Max. Drawdown [%]']:.2f}%`）；`Top-2` 无止损收益 `{t2_no_sl['Return [%]']:.2f}%`（回撤 `{t2_no_sl['Max. Drawdown [%]']:.2f}%`）；同期 `1/N` 等权持有收益 `{ew['Return [%]']:.2f}%`（回撤 `{ew['Max. Drawdown [%]']:.2f}%`）。",
            f"- **Top-1 止损方案对比**：方案 A 收益 `{t1_a['Return [%]']:.2f}%`（回撤 `{t1_a['Max. Drawdown [%]']:.2f}%`，空仓 `{t1_a['空仓占比 [%]']:.1f}%`，止损 `{int(t1_a['止损触发次数'])}` 次）vs 方案 B 收益 `{t1_b['Return [%]']:.2f}%`（回撤 `{t1_b['Max. Drawdown [%]']:.2f}%`，空仓 `{t1_b['空仓占比 [%]']:.1f}%`，止损 `{int(t1_b['止损触发次数'])}` 次）。",
            f"- **Top-2 止损方案对比**：方案 A 收益 `{t2_a['Return [%]']:.2f}%`（回撤 `{t2_a['Max. Drawdown [%]']:.2f}%`，空仓 `{t2_a['空仓占比 [%]']:.1f}%`，止损 `{int(t2_a['止损触发次数'])}` 次）vs 方案 B 收益 `{t2_b['Return [%]']:.2f}%`（回撤 `{t2_b['Max. Drawdown [%]']:.2f}%`，空仓 `{t2_b['空仓占比 [%]']:.1f}%`，止损 `{int(t2_b['止损触发次数'])}` 次）。最优方案对比：`Top-1` 最优 `{t1_best['方案']}`（`{t1_best['Return [%]']:.2f}%`）vs `Top-2` 最优 `{t2_best['方案']}`（`{t2_best['Return [%]']:.2f}%`）。",
        ]

    no_sl = exp1_df.iloc[0]
    sch_a = exp1_df.iloc[1]
    sch_b = exp1_df.iloc[2]
    ew = exp1_df.iloc[3]

    return [
        f"- **轮动 vs 等权基准**：无止损纯轮动收益为 `{no_sl['Return [%]']:.2f}%`（回撤 `{no_sl['Max. Drawdown [%]']:.2f}%`），同期等权持有基准收益为 `{ew['Return [%]']:.2f}%`（回撤 `{ew['Max. Drawdown [%]']:.2f}%`）。",
        f"- **方案 A（原地冷静）vs 方案 B（立刻替补）**：方案 A 收益 `{sch_a['Return [%]']:.2f}%`、最大回撤 `{sch_a['Max. Drawdown [%]']:.2f}%`、空仓占比 `{sch_a['空仓占比 [%]']:.1f}%`（触发止损 `{int(sch_a['止损触发次数'])}` 次）；方案 B 收益 `{sch_b['Return [%]']:.2f}%`、最大回撤 `{sch_b['Max. Drawdown [%]']:.2f}%`、空仓占比 `{sch_b['空仓占比 [%]']:.1f}%`（触发止损 `{int(sch_b['止损触发次数'])}` 次）。",
    ]


def _interpret_rotation_exp2(exp2_df: pd.DataFrame) -> list[str]:
    """生成轮动实验 2（调仓周期与防抖敏感性）自动解读。"""
    if exp2_df.empty:
        return []
    best_row = exp2_df.loc[exp2_df["Return [%]"].idxmax()]
    min_fee_row = exp2_df.loc[exp2_df["累计手续费 [$]"].idxmin()]
    return [
        f"- **收益最优组合**：`{best_row['调仓周期']}` + 防抖 `{best_row['防抖阈值']}` 获得最高收益 `{best_row['Return [%]']:.2f}%`（换仓 `{int(best_row['# Trades'])}` 次，手续费 `{best_row['累计手续费 [$]']:.2f}`）。",
        f"- **最低交易摩擦**：`{min_fee_row['调仓周期']}` + 防抖 `{min_fee_row['防抖阈值']}` 累计手续费最低（`{min_fee_row['累计手续费 [$]']:.2f}`，换仓 `{int(min_fee_row['# Trades'])}` 次）。",
    ]


def _interpret_rotation_exp3(oos) -> list[str]:
    """生成轮动实验 3（样本内外闭卷考）自动解读。"""
    decay = oos.oos_best_return - oos.in_sample_best_return
    notes = []
    if oos.oos_best_return < oos.in_sample_best_return:
        notes.append(
            f"- **样本外表现变化**：训练集最优 `(lb={oos.best_lookback}, rb={oos.best_rebalance_days})` 在样本内收益 `{oos.in_sample_best_return:.2f}%`，样本外测试集收益 `{oos.oos_best_return:.2f}%`（变化 `{decay:+.2f}%`）。"
        )
    else:
        notes.append(
            f"- **样本外保持稳健**：训练集最优 `(lb={oos.best_lookback}, rb={oos.best_rebalance_days})` 在测试集收益达 `{oos.oos_best_return:.2f}%`（样本内 `{oos.in_sample_best_return:.2f}%`）。"
        )
    notes.append(
        f"- **样本外对比基准**：锁定最优参数收益 `{oos.oos_best_return:.2f}%` vs 默认 `(20, 20)` `{oos.oos_default_return:.2f}%` vs 等权持有基准 `{oos.oos_ew_return:.2f}%`。"
    )
    return notes


def _interpret_rotation_exp4(exp4_df: pd.DataFrame) -> list[str]:
    """生成轮动实验 4（国债避险与波动率倒数加权消融）自动解读。"""
    if exp4_df.empty or len(exp4_df) < 5:
        return []
    ew = exp4_df.iloc[0]
    eq_cash = exp4_df.iloc[1]
    eq_haven = exp4_df.iloc[2]
    iv_cash = exp4_df.iloc[3]
    iv_haven = exp4_df.iloc[4]
    return [
        f"- **国债避险单独贡献**：相比纯现金基线 `{eq_cash['Return [%]']:.2f}%`（回撤 `{eq_cash['Max. Drawdown [%]']:.2f}%`，夏普 `{eq_cash['Sharpe Ratio']:.2f}`），切入国债避险后收益变为 `{eq_haven['Return [%]']:.2f}%`（回撤 `{eq_haven['Max. Drawdown [%]']:.2f}%`，夏普 `{eq_haven['Sharpe Ratio']:.2f}`），样本外收益 `{eq_haven['OOS 收益 (后40%) [%]']:.2f}%` vs 基线 `{eq_cash['OOS 收益 (后40%) [%]']:.2f}%`。",
        f"- **波动率倒数加权单独贡献**：等权 -> 波动率倒数（现金避险）后收益 `{iv_cash['Return [%]']:.2f}%`、回撤 `{iv_cash['Max. Drawdown [%]']:.2f}%`、夏普 `{iv_cash['Sharpe Ratio']:.2f}`，样本外 `{iv_cash['OOS 收益 (后40%) [%]']:.2f}%`。",
        f"- **完整防守组合（国债避险 + 波动率倒数）**：全样本收益 `{iv_haven['Return [%]']:.2f}%`（回撤 `{iv_haven['Max. Drawdown [%]']:.2f}%`，夏普 `{iv_haven['Sharpe Ratio']:.2f}`），样本外收益 `{iv_haven['OOS 收益 (后40%) [%]']:.2f}%`（回撤 `{iv_haven['OOS 回撤 [%]']:.2f}%`），对比 `1/N` 等权基准（全样本 `{ew['Return [%]']:.2f}%` / 样本外 `{ew['OOS 收益 (后40%) [%]']:.2f}%`）。",
    ]


def generate_rotation_markdown_report(
    symbols: list[str],
    rotation_res: dict,
    exp1_df: pd.DataFrame,
    exp2_df: pd.DataFrame,
    exp3,
    cash: float,
    commission: float,
    lookback: int,
    rebalance_days: int,
    use_cash_filter: bool,
    switch_buffer: float,
    stop_loss: float | None,
    stop_loss_action: str,
    top_k: int = 1,
    safe_haven_symbol: str | None = None,
    weighting_method: str = "equal",
    vol_window: int = 20,
    exp4_df: pd.DataFrame | None = None,
    output_md_path: str | Path = "outputs/rotation_report.md",
    is_demo: bool = False,
) -> Path:
    """生成多 ETF 双重动量轮动 Markdown 报告。"""
    path = Path(output_md_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    dates = rotation_res["aligned_dates"]
    m = rotation_res["metrics"]
    sl_txt = "关闭" if stop_loss is None or stop_loss == 0 else f"{stop_loss * 100:.0f}%"
    action_txt = "方案 A（原地冷静持现金）" if stop_loss_action == "hold_cash" else "方案 B（次日立刻替补）"
    haven_txt = safe_haven_symbol if safe_haven_symbol else "CASH"
    weight_txt = "波动率倒数(inv_vol)" if weighting_method == "inv_vol" else "等权(equal)"

    summary_table = pd.DataFrame(
        [
            {
                "标的池": ", ".join(symbols),
                "持仓槽位": f"Top-{top_k}",
                "配权/避险": f"{weight_txt} / {haven_txt}",
                "对齐区间": f"{dates.min():%Y-%m-%d} ~ {dates.max():%Y-%m-%d}",
                "共同交易日": len(dates),
                "Return [%]": m["Return [%]"],
                "Buy & Hold (1/N) [%]": m["Buy & Hold (1/N) [%]"],
                "Max. Drawdown [%]": m["Max. Drawdown [%]"],
                "Sharpe Ratio": m["Sharpe Ratio"],
                "# Trades": m["# Trades"],
                "止损触发次数": m["止损触发次数"],
                "防守/避险占比 [%]": m.get("防守/避险占比 [%]", m["空仓占比 [%]"]),
            }
        ]
    )

    sections = [
        "# 多 ETF 双重动量轮动分析报告",
        "",
        f"- **标的池**: `{', '.join(symbols)}`（{'离线演示数据' if is_demo else '实盘/本地缓存行情'}）",
        f"- **对齐区间**: `{dates.min():%Y-%m-%d}` ~ `{dates.max():%Y-%m-%d}`（共 `{len(dates)}` 个共同交易日）",
        f"- **参数配置**: `top_k=Top-{top_k}` | `lookback={lookback}` | `rebalance_days={rebalance_days}` | `配权={weight_txt}(vol={vol_window})` | `避险={haven_txt}` | `绝对动量过滤={'开启' if use_cash_filter else '关闭'}` | `防抖={switch_buffer * 100:.1f}%` | `硬止损={sl_txt}` | `止损策略={action_txt}`",
        f"- **资金与成本**: 初始资金 `{cash:,.0f}` | 单边手续费 `{commission * 100:.2f}%` | 严格 T 日收盘决策、T+1 日开盘成交",
        "",
        "## 1. 当前轮动策略绩效总览",
        "",
        df_to_markdown(summary_table),
        "",
        "## 2. 实验 1：Top-1 vs Top-2（无止损 / 方案 A / 方案 B）vs 等权持有",
        "",
        df_to_markdown(exp1_df),
        "",
        "**自动解读：**",
        *_interpret_rotation_exp1(exp1_df),
        "",
        "## 3. 实验 2：调仓周期与防抖阈值敏感性",
        "",
        df_to_markdown(exp2_df),
        "",
        "**自动解读：**",
        *_interpret_rotation_exp2(exp2_df),
        "",
        "## 4. 实验 3：样本内外“闭卷考”防过拟合测试",
        "",
        f"- **训练集 (前 60%)**: `{exp3.train_start}` ~ `{exp3.train_end}`（`{exp3.train_rows}` 条）",
        f"- **测试集 (后 40%)**: `{exp3.test_start}` ~ `{exp3.test_end}`（`{exp3.test_rows}` 条）",
        f"- **训练集网格最优**: `lookback={exp3.best_lookback}, rebalance_days={exp3.best_rebalance_days}`",
        "",
        df_to_markdown(exp3.summary_df),
        "",
        "**自动解读：**",
        *_interpret_rotation_exp3(exp3),
        "",
    ]

    if exp4_df is not None and not exp4_df.empty:
        sections.extend(
            [
                "## 5. 实验 4：国债 ETF 避险与波动率倒数加权消融对比",
                "",
                df_to_markdown(exp4_df),
                "",
                "**自动解读：**",
                *_interpret_rotation_exp4(exp4_df),
                "",
            ]
        )

    path.write_text("\n".join(sections), encoding="utf-8")
    return path
