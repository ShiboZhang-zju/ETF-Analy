"""ETF-Analy 本地模拟盘与实盘信号 CLI（跟踪 v1.0 闲钱轮动策略）。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.paper_trading import (
    DEFAULT_PAPER_DIR,
    DEFAULT_STATUS_MD,
    execute_orders,
    generate_signal,
    get_paper_status,
    init_paper_account,
    run_daily_simulation,
)


def _parse_price_pairs(raw_items: list[str] | None) -> dict[str, float]:
    """解析类似 ['518880=6.12', '513100=1.65'] 的手工价格输入。"""
    parsed: dict[str, float] = {}
    if not raw_items:
        return parsed
    for item in raw_items:
        for part in item.split(","):
            piece = part.strip()
            if not piece:
                continue
            if "=" not in piece:
                raise ValueError(f"价格格式错误: '{piece}'，请使用 标的=价格（如 518880=6.12）。")
            sym, val_str = piece.split("=", 1)
            parsed[sym.strip()] = float(val_str.strip())
    return parsed


def _parse_skip_symbols(raw_items: list[str] | None) -> list[str]:
    """解析需要跳过的标的列表。"""
    skips: list[str] = []
    if not raw_items:
        return skips
    for item in raw_items:
        for part in item.split(","):
            sym = part.strip()
            if sym and sym not in skips:
                skips.append(sym)
    return skips


def build_parser() -> argparse.ArgumentParser:
    """构建模拟盘 CLI 解析器（公共参数支持置于子命令前或后）。"""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--account-dir",
        default=str(DEFAULT_PAPER_DIR),
        help=f"模拟盘账本目录（默认: {DEFAULT_PAPER_DIR}）",
    )
    common.add_argument("--data-dir", default="data", help="本地行情缓存目录（默认: data）")
    common.add_argument("--demo", action="store_true", help="使用离线合成行情（测试/演示用）")

    parser = argparse.ArgumentParser(
        description="ETF-Analy 本地模拟盘与周频实盘信号工具（v1.0: Top-2 + inv_vol + 5% 防抖带）",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1) init
    p_init = sub.add_parser("init", parents=[common], help="初始化模拟盘与 1/N 等权躺平影子账户")
    p_init.add_argument("--cash", type=float, default=10_000.0, help="初始本金（默认: 10000）")
    p_init.add_argument("--commission", type=float, default=0.0001, help="佣金费率（默认: 0.0001 即万1）")
    p_init.add_argument("--min-commission", type=float, default=0.0, help="单笔最低佣金（默认: 0.0 即免五）")
    p_init.add_argument("--symbols", nargs="+", default=["510300", "518880", "513100"], help="标的池代码")
    p_init.add_argument("--force", action="store_true", help="强制覆盖已有账本")
    p_init.add_argument("--refresh", action="store_true", help="初始化时强制联机刷新最新不复权行情")

    # 2) signal
    p_sig = sub.add_parser("signal", parents=[common], help="收盘后计算动量/波动率并生成下周一调仓计划")
    p_sig.add_argument("--no-refresh", action="store_true", help="直接使用本地缓存行情（跳过联机刷新）")

    # 3) execute
    p_exec = sub.add_parser("execute", parents=[common], help="下周一开盘按真实价格撮合记账")
    p_exec.add_argument("--price", nargs="+", help="手动成交价，如 --price 518880=6.12 513100=1.65")
    p_exec.add_argument("--skip", nargs="+", help="跳过买入的高溢价标的，如 --skip 513100")
    p_exec.add_argument("--exec-date", default=None, help="指定成交日期 (YYYY-MM-DD)")
    p_exec.add_argument("--no-refresh", action="store_true", help="使用本地缓存行情不联机刷新")

    # 4) status
    p_stat = sub.add_parser("status", parents=[common], help="盯市计算持仓收益与 1/N 影子基准对比")
    p_stat.add_argument("--no-refresh", action="store_true", help="使用本地缓存行情不联机刷新")
    p_stat.add_argument(
        "--status-md",
        default=str(DEFAULT_STATUS_MD),
        help=f"状态 Markdown 报告路径（默认: {DEFAULT_STATUS_MD}）",
    )

    # 5) daily
    p_daily = sub.add_parser("daily", parents=[common], help="每日收盘后幂等推进与断电自动补登")
    p_daily.add_argument("--no-refresh", action="store_true", help="使用本地缓存行情不联机刷新")
    p_daily.add_argument("--skip", nargs="+", help="补登撮合时跳过买入的高溢价标的")
    return parser


def _print_warnings(warnings: list[str]) -> None:
    for w in warnings:
        print(f"[警告] {w}")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "init":
            res = init_paper_account(
                cash=args.cash,
                commission=args.commission,
                min_commission=args.min_commission,
                symbols=args.symbols,
                account_dir=args.account_dir,
                data_dir=args.data_dir,
                demo=args.demo,
                refresh=args.refresh,
                force=args.force,
            )
            _print_warnings(res["warnings"])
            print(f"[初始化完成] 账本目录: {res['account_dir']} | 基准建仓日: {res['init_date']}")
            print(
                f"  - 初始资金: {res['cash']:,.2f} | 佣金费率: {res['commission']*10000:.2f} 万 | "
                f"最低佣金: {res['min_commission']:.2f} 元"
            )
            print("  - 同步建立 1/N 等权影子基准持仓（不复权真实价）:")
            for sym, b in res["benchmark_positions"].items():
                print(f"    * {sym}: {b['shares']:.4f} 份 @ {b['init_price']:.4f}")
            return 0

        if args.command == "signal":
            res = generate_signal(
                account_dir=args.account_dir,
                refresh=not args.no_refresh,
                data_dir=args.data_dir,
                demo=args.demo,
            )
            _print_warnings(res["warnings"])
            print(
                f"[实盘信号] 信号日(T日收盘): {res['signal_date']} | "
                f"总资产估值: {res['total_asset']:,.2f} | 可用现金: {res['cash']:,.2f}"
            )
            print("  标的排名与动量/波动率（后复权算分，不复权估值）：")
            print("  排名 | 代码   | 20日动量  | 20日波动率 | 真实收盘价 | 当前权重 | 目标权重")
            for r in res["rankings"]:
                print(
                    f"   {r['rank']:<2}  | {r['symbol']:<6} | {r['momentum_pct']:>+7.2f}% | "
                    f"{r['vol_pct']:>8.3f}% | {r['raw_close']:>10.4f} | "
                    f"{r['current_weight_pct']:>6.1f}% | {r['target_weight_pct']:>6.1f}%"
                )

            if res["deadband_triggered"]:
                print(
                    f"\n[防抖拦截] 本周无需操作（目标持仓与当前一致，最大权重偏差 "
                    f"{res['max_weight_diff_pct']:.2f}% < 防抖带 {res['weight_deadband_pct']:.1f}%）。"
                )
            elif not res["pending_orders"]:
                print("\n[调仓计划] 当前无需下单（资金不足一手或与当前目标完全一致）。")
            else:
                print(f"\n[待执行调仓计划] 共 {len(res['pending_orders'])} 笔（下周一开盘先卖后买，100 股整手）：")
                for idx, o in enumerate(res["pending_orders"], start=1):
                    side_cn = "卖出" if o["side"] == "SELL" else "买入"
                    print(
                        f"  {idx}. [{side_cn}] {o['symbol']} x {o['shares']} 股 "
                        f"| 参考价 {o['est_price']:.4f} | 约 {o['est_amount']:,.2f} 元 | {o['reason']}"
                    )

            if res["qdii_alerts"]:
                joined = ", ".join(res["qdii_alerts"])
                print("\n" + "!" * 68)
                print(f"[跨境溢价高亮提醒] 待买入列表包含 QDII 标的: {joined}")
                print("请在周一开盘下单前先核对券商实时 IOPV 溢价率！")
                print(f"若场内溢价 > 2%~3%，可执行跳过：`python paper_trader.py execute --skip {res['qdii_alerts'][0]}`")
                print("!" * 68)
            return 0

        if args.command == "execute":
            overrides = _parse_price_pairs(args.price)
            skips = _parse_skip_symbols(args.skip)
            res = execute_orders(
                account_dir=args.account_dir,
                price_overrides=overrides if overrides else None,
                skip_symbols=skips if skips else None,
                exec_date=args.exec_date,
                refresh=not args.no_refresh,
                data_dir=args.data_dir,
                demo=args.demo,
            )
            _print_warnings(res["warnings"])
            if not res["executed"]:
                print(f"[幂等退出] {res['message']}")
                return 0
            print(f"[撮合记账完成] 成交日: {res['exec_date']} | 剩余现金: {res['cash']:,.2f}")
            for t in res["filled_trades"]:
                side_cn = "卖出" if t["side"] == "SELL" else "买入"
                print(
                    f"  - [{side_cn}] {t['symbol']} x {t['shares']} 股 @ {t['price']:.4f} "
                    f"= {t['amount']:,.2f} 元 | 佣金 {t['commission']:.2f} | {t['reason']}"
                )
            for s in res["skipped_trades"]:
                print(f"  - [跳过] {s['symbol']} ({s['reason']})")
            snap = res["nav_snapshot"]
            print(
                f"  [盯市快照] 总资产={snap['total_asset']:,.2f} | 收益={snap['return_pct']:+.2f}% | "
                f"1/N影子基准={snap['benchmark_asset']:,.2f} ({snap['benchmark_return_pct']:+.2f}%)"
            )
            return 0

        if args.command == "status":
            res = get_paper_status(
                account_dir=args.account_dir,
                refresh=not args.no_refresh,
                data_dir=args.data_dir,
                demo=args.demo,
                output_md_path=args.status_md,
            )
            _print_warnings(res["warnings"])
            s = res["summary"]
            print(f"[模拟盘仪表盘] 估值日: {s['as_of_date']} | 待执行订单: {s['pending_orders_count']} 笔")
            print(
                f"  - v1.0 模拟盘: 总资产 {s['total_asset']:,.2f} | 累计收益 {s['return_pct']:+.2f}% | "
                f"最大回撤 {s['max_drawdown_pct']:.2f}% | 现金 {s['cash']:,.2f} ({s['cash_pct']:.1f}%) | "
                f"成交 {s['trade_count']} 笔 (累计佣金 {s['total_commission']:.2f})"
            )
            print(
                f"  - 1/N 影子基准: 总资产 {s['benchmark_asset']:,.2f} | 累计收益 {s['benchmark_return_pct']:+.2f}% | "
                f"最大回撤 {s['benchmark_max_drawdown_pct']:.2f}% | 超额收益(Alpha) {s['alpha_pct']:+.2f}%"
            )
            if res["holdings"]:
                print("  当前持仓明细：")
                print("  代码   | 股数  | 成本价  | 现价    | 市值      | 浮盈亏    | 盈亏%   | 占比%")
                for h in res["holdings"]:
                    print(
                        f"  {h['标的']:<6} | {h['持有股数']:>5} | {h['成本价']:>7.4f} | {h['现价']:>7.4f} | "
                        f"{h['市值']:>9,.2f} | {h['浮盈亏']:>+9.2f} | {h['浮盈亏 [%]']:>+6.2f}% | {h['仓位占比 [%]']:>5.1f}%"
                    )
            else:
                print("  当前为空仓状态（100% 现金）。")
            print(f"  [报告导出] {Path(res['report_path'])}")
            return 0

        if args.command == "daily":
            skips = _parse_skip_symbols(args.skip)
            res = run_daily_simulation(
                account_dir=args.account_dir,
                refresh=not args.no_refresh,
                data_dir=args.data_dir,
                demo=args.demo,
                skip_symbols=skips if skips else None,
            )
            _print_warnings(res["warnings"])
            snap = res["nav_snapshot"]
            if res["up_to_date"]:
                print(
                    f"[每日推进] {res['message']} | 最新净值={snap['total_asset']:,.2f} "
                    f"({snap['return_pct']:+.2f}%) | 1/N基准={snap['benchmark_asset']:,.2f} ({snap['benchmark_return_pct']:+.2f}%)"
                )
            else:
                print(f"[每日补登完成] {res['message']} | 累计成交 {len(res['trades_executed'])} 笔")
                for t in res["trades_executed"]:
                    side_cn = "卖出" if t["side"] == "SELL" else "买入"
                    print(
                        f"  - [{t['date']} {side_cn}] {t['symbol']} x {t['shares']} @ {t['price']:.4f} "
                        f"| 佣金 {t['commission']:.2f} | {t['reason']}"
                    )
                print(
                    f"  [最新盯市] 日期={snap['date']} | 总资产={snap['total_asset']:,.2f} ({snap['return_pct']:+.2f}%) "
                    f"| 1/N基准={snap['benchmark_asset']:,.2f} ({snap['benchmark_return_pct']:+.2f}%)"
                )
            if res["pending_orders"]:
                print(f"  [明日开盘待执行订单] 共 {len(res['pending_orders'])} 笔：")
                for o in res["pending_orders"]:
                    side_cn = "卖出" if o["side"] == "SELL" else "买入"
                    print(f"    * [{side_cn}] {o['symbol']} x {o['shares']} 股 | 参考价 {o['est_price']:.4f} | {o['reason']}")
            if res["qdii_alerts"]:
                print(f"  [QDII溢价提醒] 待买入 {', '.join(res['qdii_alerts'])}，请在开盘前核对 IOPV 溢价率。")
            return 0

    except Exception as exc:
        print(f"[错误] {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
