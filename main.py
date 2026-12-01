"""单只宽基 ETF 分析与回测沙盒 CLI 入口。"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.data_loader import load_etf_data
from src.experiments import (
    DEFAULT_CASH,
    DEFAULT_COMMISSION,
    run_baseline,
    run_experiment_a_stop_loss,
    run_experiment_b_commission,
    run_experiment_c_oos,
)
from src.report import generate_markdown_report, save_baseline_plot


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="单只宽基 ETF 分析与回测沙盒（双均线交叉 + 硬止损 + 3 组对照实验）"
    )
    parser.add_argument("--symbol", default="SPY", help="ETF 代码，例如 SPY 或 510300（默认: SPY）")
    parser.add_argument(
        "--source",
        choices=["yfinance", "akshare"],
        default="yfinance",
        help="免费数据源: yfinance 或 akshare（默认: yfinance）",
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
    parser.add_argument("--data-dir", default="data", help="本地行情缓存目录（默认: data）")
    parser.add_argument("--output-dir", default="outputs", help="报告与图表输出目录（默认: outputs）")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI 主流程。"""
    args = parse_args(argv)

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

    bt_baseline, baseline_stats = run_baseline(
        data=df,
        cash=args.cash,
        commission=args.commission,
    )
    exp_a_df = run_experiment_a_stop_loss(data=df, cash=args.cash, commission=args.commission)
    exp_b_df = run_experiment_b_commission(data=df, cash=args.cash)
    exp_c = run_experiment_c_oos(data=df, cash=args.cash, commission=args.commission)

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
    )

    print(
        f"[基准回测] Return={baseline_stats['Return [%]']:.2f}% | "
        f"Buy&Hold={baseline_stats['Buy & Hold Return [%]']:.2f}% | "
        f"MaxDD={baseline_stats['Max. Drawdown [%]']:.2f}% | "
        f"Trades={int(baseline_stats['# Trades'])}"
    )
    print(f"[实验 A] 止损敏感性测试完成（{len(exp_a_df)} 组）")
    print(f"[实验 B] 手续费摩擦测试完成（{len(exp_b_df)} 组）")
    print(
        f"[实验 C] 训练集最优 ({exp_c.best_fast}/{exp_c.best_slow}) "
        f"IS={exp_c.in_sample_best_return:.2f}% -> OOS={exp_c.oos_best_return:.2f}% "
        f"(OOS 默认20/60={exp_c.oos_default_return:.2f}%, 躺平={exp_c.oos_buy_hold_return:.2f}%)"
    )
    print(f"[输出] Markdown 报告: {md_path}")
    print(f"[输出] 交互式图表: {html_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
