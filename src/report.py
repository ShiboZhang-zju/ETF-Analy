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
