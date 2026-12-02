"""单只宽基 ETF 分析与回测沙盒 CLI 入口。"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.data_loader import load_etf_data
from src.experiments import (
    DEFAULT_BB_STD,
    DEFAULT_BB_WINDOW,
    DEFAULT_CASH,
    DEFAULT_COMMISSION,
    DEFAULT_FAST,
    DEFAULT_SLOW,
    DEFAULT_SMA_WEIGHT,
    DEFAULT_STOP_LOSS,
    run_baseline,
    run_experiment_a_stop_loss,
    run_experiment_b_commission,
    run_experiment_c_oos,
    run_hybrid_baseline,
)
from src.report import generate_markdown_report, save_baseline_plot


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="单只宽基 ETF 分析与回测沙盒（双均线交叉 / 布林带均值回归 / 多策略组合 + 硬止损 + 3 组对照实验）"
    )
    parser.add_argument("--symbol", default="SPY", help="ETF 代码，例如 SPY 或 510300（默认: SPY）")
    parser.add_argument(
        "--source",
        choices=["yfinance", "akshare"],
        default="yfinance",
        help="免费数据源: yfinance 或 akshare（默认: yfinance）",
    )
    parser.add_argument(
        "--strategy",
        choices=["sma_cross", "bollinger_mr", "hybrid_portfolio"],
        default="sma_cross",
        help="策略类型: sma_cross / bollinger_mr / hybrid_portfolio（默认: sma_cross）",
    )
    parser.add_argument("--period", default="5y", help="yfinance 拉取周期，如 1y/3y/5y（默认: 5y）")
    parser.add_argument("--start", default=None, help="开始日期 YYYY-MM-DD（可选）")
    parser.add_argument("--end", default=None, help="结束日期 YYYY-MM-DD（可选）")
    parser.add_argument("--refresh", action="store_true", help="忽略本地缓存并强制重新拉取数据")
    parser.add_argument("--demo", action="store_true", help="使用离线确定性合成行情运行完整流程（不访问外网）")
    parser.add_argument("--cash", type=float, default=DEFAULT_CASH, help=f"初始资金（默认: {DEFAULT_CASH:.0f}）")
    parser.add_argument(
        "--commission",
        type=float,
        default=DEFAULT_COMMISSION,
        help=f"单边手续费率（默认: {DEFAULT_COMMISSION}）",
    )
    parser.add_argument("--fast-window", type=int, default=DEFAULT_FAST, help=f"双均线短期周期（默认: {DEFAULT_FAST}）")
    parser.add_argument("--slow-window", type=int, default=DEFAULT_SLOW, help=f"双均线长期周期（默认: {DEFAULT_SLOW}）")
    parser.add_argument("--bb-window", type=int, default=DEFAULT_BB_WINDOW, help=f"布林带中轨周期（默认: {DEFAULT_BB_WINDOW}）")
    parser.add_argument("--bb-std", type=float, default=DEFAULT_BB_STD, help=f"布林带标准差倍数（默认: {DEFAULT_BB_STD}）")
    parser.add_argument(
        "--sma-weight",
        type=float,
        default=DEFAULT_SMA_WEIGHT,
        help=f"多策略组合中双均线资金占比 0.0~1.0（默认: {DEFAULT_SMA_WEIGHT}）",
    )
    parser.add_argument("--stop-loss", type=float, default=DEFAULT_STOP_LOSS, help=f"硬止损比例，0 表示关闭（默认: {DEFAULT_STOP_LOSS}）")
    parser.add_argument("--data-dir", default="data", help="本地行情缓存目录（默认: data）")
    parser.add_argument("--output-dir", default="outputs", help="报告与图表输出目录（默认: outputs）")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI 主流程。"""
    args = parse_args(argv)
    stop_loss = None if args.stop_loss <= 0 else args.stop_loss

    df, cache_path, from_cache = load_etf_data(
        symbol=args.symbol,
        source=args.source,
        period=args.period,
        start=args.start,
        end=args.end,
        refresh=args.refresh,
        data_dir=args.data_dir,
        demo=args.demo,
    )

    if args.demo:
        print(f"[数据] 已生成离线合成行情（--demo），共 {len(df)} 条 ({df.index.min():%Y-%m-%d} ~ {df.index.max():%Y-%m-%d})")
    else:
        cache_status = "命中本地缓存" if from_cache else "已拉取并缓存"
        print(f"[数据] {args.symbol} ({args.source}) {cache_status}: {cache_path}，共 {len(df)} 条 ({df.index.min():%Y-%m-%d} ~ {df.index.max():%Y-%m-%d})")

    hybrid_comp_df = None
    if args.strategy == "hybrid_portfolio":
        hybrid_res, hybrid_comp_df = run_hybrid_baseline(
            data=df,
            cash=args.cash,
            commission=args.commission,
            sma_weight=args.sma_weight,
            fast_window=args.fast_window,
            slow_window=args.slow_window,
            bb_window=args.bb_window,
            bb_std=args.bb_std,
            stop_loss=stop_loss,
        )
        bt_baseline = hybrid_res["dominant_bt"]
        baseline_stats = {
            **hybrid_res["hybrid_metrics"],
            "Buy & Hold Return [%]": hybrid_res["bh_metrics"]["Return [%]"],
        }
    else:
        bt_baseline, baseline_stats = run_baseline(
            data=df,
            cash=args.cash,
            commission=args.commission,
            fast_window=args.fast_window,
            slow_window=args.slow_window,
            stop_loss=stop_loss,
            strategy_type=args.strategy,
            bb_window=args.bb_window,
            bb_std=args.bb_std,
        )

    exp_a_df = run_experiment_a_stop_loss(
        data=df,
        cash=args.cash,
        commission=args.commission,
        fast_window=args.fast_window,
        slow_window=args.slow_window,
        strategy_type=args.strategy,
        bb_window=args.bb_window,
        bb_std=args.bb_std,
        sma_weight=args.sma_weight,
    )
    exp_b_df = run_experiment_b_commission(
        data=df,
        cash=args.cash,
        stop_loss=stop_loss,
        strategy_type=args.strategy,
        fast_window=args.fast_window,
        slow_window=args.slow_window,
        bb_window=args.bb_window,
        bb_std=args.bb_std,
        sma_weight=args.sma_weight,
    )
    exp_c = run_experiment_c_oos(
        data=df,
        cash=args.cash,
        commission=args.commission,
        stop_loss=stop_loss,
        strategy_type=args.strategy,
        fast_window=args.fast_window,
        slow_window=args.slow_window,
        bb_window=args.bb_window,
        bb_std=args.bb_std,
        sma_weight=args.sma_weight,
    )

    sl_label = "关闭止损" if stop_loss is None else f"{stop_loss * 100:.0f}% 硬止损"
    if args.strategy == "hybrid_portfolio":
        sma_pct = round(args.sma_weight * 100)
        bb_pct = 100 - sma_pct
        strategy_label = (
            f"多策略组合 ({sma_pct}% SMA {args.fast_window}/{args.slow_window} + "
            f"{bb_pct}% BB {args.bb_window}/{args.bb_std:.1f}σ + {sl_label})"
        )
    elif args.strategy == "bollinger_mr":
        strategy_label = f"布林带均值回归 {args.bb_window}/{args.bb_std:.1f}σ + {sl_label}"
    else:
        strategy_label = f"SMA {args.fast_window}/{args.slow_window} + {sl_label}"

    output_dir = Path(args.output_dir)
    html_path = save_baseline_plot(bt_baseline, output_dir / f"{args.symbol}_baseline.html")
    md_path = generate_markdown_report(
        symbol=args.symbol,
        source=args.source,
        data=df,
        cash=args.cash,
        commission=args.commission,
        baseline_stats=baseline_stats,
        exp_a_df=exp_a_df,
        exp_b_df=exp_b_df,
        exp_c=exp_c,
        output_md_path=output_dir / f"{args.symbol}_report.md",
        html_path=html_path,
        is_demo=args.demo,
        strategy_type=args.strategy,
        strategy_label=strategy_label,
        hybrid_comparison_df=hybrid_comp_df,
    )

    win_rate = baseline_stats.get("Win Rate [%]")
    win_rate_txt = f"{win_rate:.2f}%" if win_rate == win_rate else "-"
    sharpe = baseline_stats.get("Sharpe Ratio")
    sharpe_txt = f"{sharpe:.2f}" if sharpe == sharpe else "-"
    print(
        f"[基准回测:{args.strategy}] Return={baseline_stats['Return [%]']:.2f}% | "
        f"Buy&Hold={baseline_stats['Buy & Hold Return [%]']:.2f}% | "
        f"MaxDD={baseline_stats['Max. Drawdown [%]']:.2f}% | "
        f"Sharpe={sharpe_txt} | "
        f"WinRate={win_rate_txt} | "
        f"Trades={int(baseline_stats['# Trades'])}"
    )
    if hybrid_comp_df is not None:
        for _, row in hybrid_comp_df.iterrows():
            s_val = row["Sharpe Ratio"]
            s_str = f"{s_val:.2f}" if s_val == s_val else "-"
            print(
                f"  - {row['策略方案']}: Return={row['Return [%]']:.2f}%, "
                f"MaxDD={row['Max. Drawdown [%]']:.2f}%, Sharpe={s_str}, Trades={int(row['# Trades'])}"
            )
    print(f"[实验 A] 止损敏感性测试完成（{len(exp_a_df)} 组）")
    print(f"[实验 B] 手续费摩擦测试完成（{len(exp_b_df)} 组）")
    print(
        f"[实验 C] 方案 ({exp_c.best_param_label}) "
        f"IS={exp_c.in_sample_best_return:.2f}% -> OOS={exp_c.oos_best_return:.2f}% "
        f"(OOS 对照{exp_c.default_param_label}={exp_c.oos_default_return:.2f}%, 躺平={exp_c.oos_buy_hold_return:.2f}%)"
    )
    print(f"[输出] Markdown 报告: {md_path}")
    print(f"[输出] 交互式图表: {html_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
