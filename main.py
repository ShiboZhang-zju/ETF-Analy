"""单只宽基 ETF 分析与多 ETF 动量轮动沙盒 CLI 入口。"""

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
from src.report import (
    generate_markdown_report,
    generate_rotation_markdown_report,
    save_baseline_plot,
)
from src.rotation import (
    DEFAULT_ROTATION_SYMBOLS,
    DEFAULT_SAFE_HAVEN_SYMBOL,
    load_rotation_universe,
    run_rotation_backtest,
    run_rotation_experiment_1,
    run_rotation_experiment_2,
    run_rotation_experiment_3_oos,
    run_rotation_experiment_4_defense,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="ETF-Analy 量化分析沙盒（单 ETF 策略回测 & 多 ETF 双重动量轮动）"
    )
    parser.add_argument(
        "--mode",
        choices=["single", "rotation"],
        default="single",
        help="运行模式: single (单 ETF 回测) 或 rotation (多 ETF 动量轮动)（默认: single）",
    )
    parser.add_argument("--symbol", default="SPY", help="单 ETF 代码，例如 SPY 或 510300（默认: SPY）")
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=DEFAULT_ROTATION_SYMBOLS,
        help="多 ETF 轮动标的池，支持空格或逗号分隔（默认: 510300 518880 513100）",
    )
    parser.add_argument(
        "--source",
        choices=["auto", "yfinance", "akshare"],
        default="yfinance",
        help="数据源: yfinance / akshare / auto（单标的默认: yfinance）",
    )
    parser.add_argument(
        "--strategy",
        choices=["sma_cross", "bollinger_mr", "hybrid_portfolio"],
        default="sma_cross",
        help="单 ETF 策略类型: sma_cross / bollinger_mr / hybrid_portfolio（默认: sma_cross）",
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

    # 轮动专用参数
    parser.add_argument("--top-k", type=int, default=1, help="轮动同时持仓标的槽位数（默认: 1，可选 1~标的池数量）")
    parser.add_argument("--lookback", type=int, default=20, help="轮动动量回看窗口（默认: 20）")
    parser.add_argument("--rebalance-days", type=int, default=20, help="轮动调仓周期（默认: 20）")
    parser.add_argument("--no-cash-filter", action="store_true", help="关闭绝对动量现金避险过滤")
    parser.add_argument("--switch-buffer", type=float, default=0.0, help="轮动换仓防抖阈值（默认: 0.0）")
    parser.add_argument(
        "--safe-haven",
        default=None,
        help="防守型避险资产代码（例如 511010，默认 None 即纯现金 CASH）",
    )
    parser.add_argument(
        "--weighting",
        choices=["equal", "inv_vol"],
        default="equal",
        help="多标的配权方式: equal (等权) 或 inv_vol (波动率倒数加权)（默认: equal）",
    )
    parser.add_argument("--vol-window", type=int, default=20, help="波动率计算窗口（默认: 20）")
    parser.add_argument(
        "--stop-loss-action",
        choices=["hold_cash", "substitute_next"],
        default="hold_cash",
        help="轮动止损后行为: hold_cash (原地冷静) 或 substitute_next (次日立刻替补)（默认: hold_cash）",
    )

    parser.add_argument("--data-dir", default="data", help="本地行情缓存目录（默认: data）")
    parser.add_argument("--output-dir", default="outputs", help="报告与图表输出目录（默认: outputs）")
    return parser.parse_args(argv)


def _run_rotation_cli(args: argparse.Namespace) -> int:
    """执行多 ETF 动量轮动 CLI 流程。"""
    stop_loss = None if args.stop_loss <= 0 else args.stop_loss
    symbols: list[str] = []
    for item in args.symbols:
        for part in item.split(","):
            sym = part.strip()
            if sym and sym not in symbols:
                symbols.append(sym)

    rot_source = "auto" if args.source == "yfinance" else args.source
    price_map, meta_map = load_rotation_universe(
        symbols=symbols,
        source=rot_source,
        period=args.period,
        start=args.start,
        end=args.end,
        refresh=args.refresh,
        data_dir=args.data_dir,
        demo=args.demo,
        safe_haven_symbol=args.safe_haven,
    )
    use_cash_filter = not args.no_cash_filter

    rot_res = run_rotation_backtest(
        price_map=price_map,
        symbols=symbols,
        lookback=args.lookback,
        rebalance_days=args.rebalance_days,
        use_cash_filter=use_cash_filter,
        switch_buffer=args.switch_buffer,
        stop_loss=stop_loss,
        stop_loss_action=args.stop_loss_action,
        commission=args.commission,
        cash=args.cash,
        top_k=args.top_k,
        safe_haven_symbol=args.safe_haven,
        weighting_method=args.weighting,
        vol_window=args.vol_window,
    )
    exp1 = run_rotation_experiment_1(
        price_map=price_map,
        symbols=symbols,
        lookback=args.lookback,
        rebalance_days=args.rebalance_days,
        use_cash_filter=use_cash_filter,
        switch_buffer=args.switch_buffer,
        stop_loss=stop_loss,
        commission=args.commission,
        cash=args.cash,
        safe_haven_symbol=args.safe_haven,
        weighting_method=args.weighting,
        vol_window=args.vol_window,
    )
    exp2_df = run_rotation_experiment_2(
        price_map=price_map,
        symbols=symbols,
        lookback=args.lookback,
        use_cash_filter=use_cash_filter,
        stop_loss=stop_loss,
        stop_loss_action=args.stop_loss_action,
        commission=args.commission,
        cash=args.cash,
        top_k=args.top_k,
        safe_haven_symbol=args.safe_haven,
        weighting_method=args.weighting,
        vol_window=args.vol_window,
    )
    exp3 = run_rotation_experiment_3_oos(
        price_map=price_map,
        symbols=symbols,
        use_cash_filter=use_cash_filter,
        switch_buffer=args.switch_buffer,
        stop_loss=stop_loss,
        stop_loss_action=args.stop_loss_action,
        commission=args.commission,
        cash=args.cash,
        top_k=args.top_k,
        safe_haven_symbol=args.safe_haven,
        weighting_method=args.weighting,
        vol_window=args.vol_window,
    )
    exp4 = run_rotation_experiment_4_defense(
        price_map=price_map,
        symbols=symbols,
        safe_haven_symbol=args.safe_haven or DEFAULT_SAFE_HAVEN_SYMBOL,
        lookback=args.lookback,
        rebalance_days=args.rebalance_days,
        vol_window=args.vol_window,
        top_k=2,
        use_cash_filter=use_cash_filter,
        switch_buffer=args.switch_buffer,
        stop_loss=stop_loss,
        stop_loss_action=args.stop_loss_action,
        commission=args.commission,
        cash=args.cash,
        data_dir=args.data_dir,
        demo=args.demo,
    )

    output_dir = Path(args.output_dir)
    md_path = generate_rotation_markdown_report(
        symbols=symbols,
        rotation_res=rot_res,
        exp1_df=exp1["df"],
        exp2_df=exp2_df,
        exp3=exp3,
        cash=args.cash,
        commission=args.commission,
        lookback=args.lookback,
        rebalance_days=args.rebalance_days,
        use_cash_filter=use_cash_filter,
        switch_buffer=args.switch_buffer,
        stop_loss=stop_loss,
        stop_loss_action=args.stop_loss_action,
        top_k=args.top_k,
        safe_haven_symbol=args.safe_haven,
        weighting_method=args.weighting,
        vol_window=args.vol_window,
        exp4_df=exp4["df"],
        output_md_path=output_dir / "rotation_report.md",
        is_demo=args.demo,
    )

    dates = rot_res["aligned_dates"]
    m = rot_res["metrics"]
    print(
        f"[轮动数据] 标的池={','.join(symbols)} | Top-{args.top_k} | 配权={args.weighting} | 避险={args.safe_haven or 'CASH'} | 对齐共同交易日={len(dates)} "
        f"({dates.min():%Y-%m-%d} ~ {dates.max():%Y-%m-%d})"
    )
    for sym, info in meta_map.items():
        print(f"  - {sym}: source={info['source']}, cache={info['from_cache']}, raw_rows={info['raw_rows']}")
    print(
        f"[当前轮动] Return={m['Return [%]']:.2f}% | EW(1/N)={m['Buy & Hold (1/N) [%]']:.2f}% | "
        f"MaxDD={m['Max. Drawdown [%]']:.2f}% | Sharpe={m['Sharpe Ratio']:.2f} | "
        f"Trades={m['# Trades']} | StopLoss={m['止损触发次数']} | Def={m['防守/避险占比 [%]']:.1f}%"
    )
    print("[实验 1] Top-1 vs Top-2 (无止损 / 方案 A / 方案 B) vs 等权持有:")
    for _, row in exp1["df"].iterrows():
        print(
            f"  - {row['方案']}: Return={row['Return [%]']:.2f}%, "
            f"MaxDD={row['Max. Drawdown [%]']:.2f}%, Sharpe={row['Sharpe Ratio']:.2f}, "
            f"Trades={int(row['# Trades'])}, StopLoss={int(row['止损触发次数'])}, Def={row['空仓占比 [%]']:.1f}%"
        )
    print(f"[实验 2] 调仓周期与防抖测试完成（{len(exp2_df)} 组）")
    print(
        f"[实验 3] 训练集最优 (lb={exp3.best_lookback}, rb={exp3.best_rebalance_days}) "
        f"IS={exp3.in_sample_best_return:.2f}% -> OOS={exp3.oos_best_return:.2f}% "
        f"(OOS 默认20/20={exp3.oos_default_return:.2f}%, EW={exp3.oos_ew_return:.2f}%)"
    )
    print(f"[实验 4] 防守与波动率加权消融对比 (rb={args.rebalance_days}, stop_loss={stop_loss}):")
    for _, row in exp4["df"].iterrows():
        print(
            f"  - {row['方案']}: Return={row['Return [%]']:.2f}%, "
            f"MaxDD={row['Max. Drawdown [%]']:.2f}%, Sharpe={row['Sharpe Ratio']:.2f}, "
            f"Trades={int(row['# Trades'])}, Def={row['防守/避险占比 [%]']:.1f}%, "
            f"OOS={row['OOS 收益 (后40%) [%]']:.2f}% (DD={row['OOS 回撤 [%]']:.2f}%)"
        )
    print(f"[输出] 轮动 Markdown 报告: {md_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI 主流程。"""
    args = parse_args(argv)
    if args.mode == "rotation":
        return _run_rotation_cli(args)

    single_source = "yfinance" if args.source == "auto" else args.source
    stop_loss = None if args.stop_loss <= 0 else args.stop_loss

    df, cache_path, from_cache = load_etf_data(
        symbol=args.symbol,
        source=single_source,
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
        print(f"[数据] {args.symbol} ({single_source}) {cache_status}: {cache_path}，共 {len(df)} 条 ({df.index.min():%Y-%m-%d} ~ {df.index.max():%Y-%m-%d})")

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
        source=single_source,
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
