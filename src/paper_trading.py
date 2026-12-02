"""本地 ETF 模拟盘与实盘信号引擎（Paper Trading，跟踪 v1.0 闲钱轮动策略）。"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.data_loader import load_etf_data, load_unadjusted_etf_data
from src.rotation import (
    _select_rebalance_targets,
    align_multi_etf_data,
    infer_symbol_source,
)

DEFAULT_PAPER_DIR = Path("data/paper_account")
DEFAULT_STATUS_MD = Path("outputs/paper_status.md")

QDII_SYMBOLS = {"513100", "513500", "513050", "513300", "513000", "159941", "159509"}

TRADES_COLUMNS = [
    "date",
    "symbol",
    "side",
    "shares",
    "price",
    "amount",
    "commission",
    "reason",
]

NAV_COLUMNS = [
    "date",
    "total_asset",
    "return_pct",
    "max_drawdown_pct",
    "cash_pct",
    "benchmark_asset",
    "benchmark_return_pct",
]


@dataclass
class PaperStrategyConfig:
    """v1.0 闲钱轮动策略及模拟盘默认配置。"""

    symbols: tuple[str, ...] = ("510300", "518880", "513100")
    top_k: int = 2
    lookback: int = 20
    vol_window: int = 20
    weighting_method: str = "inv_vol"
    use_cash_filter: bool = True
    safe_haven_symbol: Optional[str] = None
    stop_loss: Optional[float] = None
    rebalance_days: int = 5
    weight_deadband: float = 0.05
    lot_size: int = 100
    commission: float = 0.0001
    min_commission: float = 0.0
    source: str = "auto"
    data_dir: str = "data"
    demo: bool = False


def is_qdii_symbol(symbol: str) -> bool:
    """判断标的是否属于跨境 QDII ETF（需关注实时 IOPV 溢价风险）。"""
    sym = symbol.strip().upper()
    return sym in QDII_SYMBOLS or sym.startswith("513")


def calc_trade_commission(amount: float, commission_rate: float, min_commission: float = 0.0) -> float:
    """计算真实交易佣金：max(成交额 * 费率, 最低佣金)。"""
    if amount <= 0:
        return 0.0
    raw_fee = float(amount) * float(commission_rate)
    return round(max(raw_fee, float(min_commission)), 4)


def _state_path(account_dir: str | Path) -> Path:
    return Path(account_dir) / "state.json"


def _trades_path(account_dir: str | Path) -> Path:
    return Path(account_dir) / "trades.csv"


def _nav_path(account_dir: str | Path) -> Path:
    return Path(account_dir) / "nav_history.csv"


def _daily_log_path(account_dir: str | Path) -> Path:
    return Path(account_dir) / "daily.log"


def is_paper_initialized(account_dir: str | Path = DEFAULT_PAPER_DIR) -> bool:
    """检查模拟盘账本是否已经初始化。"""
    return _state_path(account_dir).exists()


def load_paper_state(account_dir: str | Path = DEFAULT_PAPER_DIR) -> dict[str, Any]:
    """读取模拟盘 state.json，未初始化时抛出明确提示。"""
    p = _state_path(account_dir)
    if not p.exists():
        raise FileNotFoundError(
            f"模拟盘账本尚未初始化（未找到 {p}），请先运行 `python paper_trader.py init`。"
        )
    return json.loads(p.read_text(encoding="utf-8"))


def save_paper_state(state: dict[str, Any], account_dir: str | Path = DEFAULT_PAPER_DIR) -> Path:
    """保存模拟盘 state.json。"""
    acc_dir = Path(account_dir)
    acc_dir.mkdir(parents=True, exist_ok=True)
    p = _state_path(acc_dir)
    p.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def _load_symbol_pair(
    symbols: list[str],
    source: str = "auto",
    data_dir: str | Path = "data",
    demo: bool = False,
    refresh: bool = False,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], list[str]]:
    """同时加载后复权行情（算信号）与不复权行情（真实估值与撮合）。

    当 refresh=True 且网络刷新异常时，若存在本地缓存则自动降级读取缓存并记录警告。
    """
    hfq_map: dict[str, pd.DataFrame] = {}
    raw_map: dict[str, pd.DataFrame] = {}
    warnings: list[str] = []

    for idx, sym in enumerate(symbols):
        if demo:
            from src.data_loader import generate_demo_ohlcv

            df_demo = generate_demo_ohlcv(periods=250, seed=101 + idx * 37, start_date="2025-01-02")
            hfq_map[sym] = df_demo
            raw_map[sym] = df_demo
            continue

        sym_source = infer_symbol_source(sym, source=source)
        eff_sym = sym.upper() if sym_source == "yfinance" else sym

        try:
            df_hfq, _, _ = load_etf_data(
                symbol=eff_sym,
                source=sym_source,
                start="2021-01-01",
                refresh=refresh,
                data_dir=data_dir,
                demo=False,
            )
        except Exception as exc:
            if refresh:
                df_hfq, _, _ = load_etf_data(
                    symbol=eff_sym,
                    source=sym_source,
                    start="2021-01-01",
                    refresh=False,
                    data_dir=data_dir,
                    demo=False,
                )
                warnings.append(f"{sym} 后复权刷新失败（{exc}），已回退本地缓存。")
            else:
                raise

        try:
            df_raw, _, _ = load_unadjusted_etf_data(
                symbol=eff_sym,
                source=sym_source,
                start="2021-01-01",
                refresh=refresh,
                data_dir=data_dir,
                demo=False,
            )
        except Exception as exc:
            if refresh:
                df_raw, _, _ = load_unadjusted_etf_data(
                    symbol=eff_sym,
                    source=sym_source,
                    start="2021-01-01",
                    refresh=False,
                    data_dir=data_dir,
                    demo=False,
                )
                warnings.append(f"{sym} 不复权刷新失败（{exc}），已回退本地缓存。")
            else:
                raise

        hfq_map[sym] = df_hfq
        raw_map[sym] = df_raw

    return hfq_map, raw_map, warnings


def _align_hfq_and_raw(
    hfq_map: dict[str, pd.DataFrame],
    raw_map: dict[str, pd.DataFrame],
    symbols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """将后复权（hfq）与不复权（raw）多标的日线严格对齐至共同有效交易日交集。"""
    open_hfq, close_hfq = align_multi_etf_data(hfq_map, symbols=symbols)
    open_raw, close_raw = align_multi_etf_data(raw_map, symbols=symbols)
    common_dates = close_hfq.index.intersection(close_raw.index).sort_values()
    if common_dates.empty:
        raise ValueError("后复权与不复权行情在当前标的池下无共同有效交易日。")
    return (
        open_hfq.loc[common_dates],
        close_hfq.loc[common_dates],
        open_raw.loc[common_dates],
        close_raw.loc[common_dates],
    )


def _append_trades_csv(account_dir: Path, rows: list[dict[str, Any]]) -> None:
    p = _trades_path(account_dir)
    if p.exists():
        existing = pd.read_csv(p, dtype={"symbol": str})
    else:
        existing = pd.DataFrame(columns=TRADES_COLUMNS)
    if rows:
        new_df = pd.DataFrame(rows, columns=TRADES_COLUMNS)
        out = pd.concat([existing, new_df], ignore_index=True) if not existing.empty else new_df
    else:
        out = existing
    out.to_csv(p, index=False)


def _upsert_nav_csv(
    account_dir: Path,
    date_str: str,
    total_asset: float,
    initial_cash: float,
    cash: float,
    benchmark_asset: float,
    benchmark_initial_cash: float,
) -> dict[str, Any]:
    """追加或更新当日净值快照，按日期去重并重算历史最大回撤。"""
    p = _nav_path(account_dir)
    if p.exists():
        df = pd.read_csv(p)
    else:
        df = pd.DataFrame(columns=NAV_COLUMNS)

    ret_pct = (float(total_asset) / float(initial_cash) - 1.0) * 100.0 if initial_cash > 0 else 0.0
    cash_pct = (float(cash) / float(total_asset)) * 100.0 if total_asset > 0 else 100.0
    bench_ret = (
        (float(benchmark_asset) / float(benchmark_initial_cash) - 1.0) * 100.0
        if benchmark_initial_cash > 0
        else 0.0
    )

    new_row = {
        "date": date_str,
        "total_asset": round(float(total_asset), 2),
        "return_pct": round(ret_pct, 4),
        "max_drawdown_pct": 0.0,
        "cash_pct": round(cash_pct, 2),
        "benchmark_asset": round(float(benchmark_asset), 2),
        "benchmark_return_pct": round(bench_ret, 4),
    }

    if not df.empty and (df["date"].astype(str) == date_str).any():
        mask = df["date"].astype(str) == date_str
        for col, val in new_row.items():
            df.loc[mask, col] = val
    else:
        row_df = pd.DataFrame([new_row], columns=NAV_COLUMNS)
        df = pd.concat([df, row_df], ignore_index=True) if not df.empty else row_df

    df = df.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    assets = pd.to_numeric(df["total_asset"], errors="coerce").astype(float)
    peaks = assets.cummax()
    dds = (assets / peaks - 1.0) * 100.0
    df["max_drawdown_pct"] = dds.round(4)
    df.to_csv(p, index=False)

    latest = df.loc[df["date"].astype(str) == date_str].iloc[-1]
    return {
        "date": str(latest["date"]),
        "total_asset": float(latest["total_asset"]),
        "return_pct": float(latest["return_pct"]),
        "max_drawdown_pct": float(dds.min()),
        "cash_pct": float(latest["cash_pct"]),
        "benchmark_asset": float(latest["benchmark_asset"]),
        "benchmark_return_pct": float(latest["benchmark_return_pct"]),
    }


def _compute_portfolio_valuation(
    state: dict[str, Any],
    prices: dict[str, float],
) -> tuple[float, dict[str, dict[str, float]], float]:
    """按给定价格计算模拟盘持仓明细、总资产以及 1/N 影子基准总资产。"""
    cash = float(state["cash"])
    pos_details: dict[str, dict[str, float]] = {}
    equity_val = 0.0

    for sym, info in state.get("positions", {}).items():
        shares = float(info.get("shares", 0.0))
        if shares <= 1e-8:
            continue
        avg_cost = float(info.get("avg_cost", 0.0))
        px = float(prices[sym])
        mv = shares * px
        pnl = (px - avg_cost) * shares
        pnl_pct = ((px / avg_cost) - 1.0) * 100.0 if avg_cost > 0 else 0.0
        equity_val += mv
        pos_details[sym] = {
            "shares": shares,
            "avg_cost": avg_cost,
            "price": px,
            "market_value": mv,
            "pnl": pnl,
            "pnl_pct": pnl_pct,
        }

    total_asset = cash + equity_val
    for item in pos_details.values():
        item["weight_pct"] = (item["market_value"] / total_asset * 100.0) if total_asset > 0 else 0.0

    bench = state["benchmark"]
    bench_asset = float(bench.get("cash", 0.0))
    for sym, binfo in bench.get("positions", {}).items():
        bench_asset += float(binfo["shares"]) * float(prices[sym])

    return total_asset, pos_details, bench_asset


def _compute_signal_plan_at_slice(
    state: dict[str, Any],
    close_hfq_slice: pd.DataFrame,
    close_raw_slice: pd.DataFrame,
) -> dict[str, Any]:
    """严格仅基于截止收盘日切片计算动量/波动率目标权重、5%防抖与100股待执行清单。"""
    cfg = state["config"]
    symbols = list(cfg["symbols"])
    lookback = int(cfg["lookback"])
    vol_window = int(cfg["vol_window"])
    top_k = int(cfg["top_k"])
    use_cash_filter = bool(cfg["use_cash_filter"])
    weighting_method = str(cfg["weighting_method"])
    weight_deadband = float(cfg.get("weight_deadband", 0.05))
    lot_size = int(cfg.get("lot_size", 100))
    commission_rate = float(cfg.get("commission", 0.0001))
    min_commission = float(cfg.get("min_commission", 0.0))

    min_needed = max(lookback, vol_window) + 1
    if len(close_hfq_slice) < min_needed:
        raise ValueError(f"共同交易日数量 ({len(close_hfq_slice)}) 不足以计算 {min_needed} 日动量与波动率。")

    signal_ts = close_hfq_slice.index[-1]
    signal_date = signal_ts.strftime("%Y-%m-%d")

    scores: dict[str, float] = {}
    vols: dict[str, float] = {}
    est_prices: dict[str, float] = {}

    daily_ret_hfq = close_hfq_slice.pct_change()
    for sym in symbols:
        scores[sym] = float(close_hfq_slice[sym].iloc[-1] / close_hfq_slice[sym].iloc[-1 - lookback] - 1.0)
        raw_vol = float(daily_ret_hfq[sym].iloc[-vol_window:].std(ddof=1))
        vols[sym] = 1e-8 if (np.isnan(raw_vol) or raw_vol < 1e-8) else raw_vol
        est_prices[sym] = float(close_raw_slice[sym].iloc[-1])

    current_positions_raw = state.get("positions", {})
    cur_pos_objs = {
        sym: type("_P", (), {"shares": float(info.get("shares", 0.0))})()
        for sym, info in current_positions_raw.items()
        if float(info.get("shares", 0.0)) > 0
    }
    target_weights = _select_rebalance_targets(
        ordered_symbols=symbols,
        scores=scores,
        current_positions=cur_pos_objs,
        top_k=top_k,
        use_cash_filter=use_cash_filter,
        switch_buffer=0.0,
        weighting_method=weighting_method,
        vols=vols,
        safe_haven_symbol=None,
    )

    total_asset, pos_details, _ = _compute_portfolio_valuation(state, est_prices)
    current_weights = {
        sym: (pos_details[sym]["market_value"] / total_asset if (sym in pos_details and total_asset > 0) else 0.0)
        for sym in symbols
    }

    current_held_set = {sym for sym in symbols if sym in pos_details and pos_details[sym]["shares"] > 0}
    target_held_set = set(target_weights.keys())
    max_weight_diff = max(
        (abs(target_weights.get(s, 0.0) - current_weights.get(s, 0.0)) for s in symbols),
        default=0.0,
    )

    deadband_triggered = (current_held_set == target_held_set) and (max_weight_diff < weight_deadband)
    pending_orders: list[dict[str, Any]] = []

    if not deadband_triggered:
        cash = float(state["cash"])
        est_proceeds = 0.0
        remaining_shares: dict[str, int] = {
            sym: int(round(current_positions_raw.get(sym, {}).get("shares", 0)))
            for sym in symbols
        }

        # 1) 先卖出 / 减仓
        for sym in symbols:
            cur_shares = remaining_shares.get(sym, 0)
            if cur_shares <= 0:
                continue
            px = est_prices[sym]
            if sym not in target_weights:
                sell_shares = cur_shares
                amount = sell_shares * px
                fee = calc_trade_commission(amount, commission_rate, min_commission)
                est_proceeds += max(0.0, amount - fee)
                remaining_shares[sym] = 0
                pending_orders.append(
                    {
                        "symbol": sym,
                        "side": "SELL",
                        "shares": sell_shares,
                        "est_price": round(px, 4),
                        "est_amount": round(amount, 2),
                        "target_weight": 0.0,
                        "is_full_liquidation": True,
                        "signal_date": signal_date,
                        "reason": "绝对动量淘汰/调出" if scores[sym] <= 0 else "排名跌出Top-2",
                    }
                )
            else:
                tgt_val = target_weights[sym] * total_asset
                cur_val = cur_shares * px
                if cur_val - tgt_val > 0:
                    raw_reduce = (cur_val - tgt_val) / px
                    reduce_lots = int(raw_reduce // lot_size) * lot_size
                    sell_shares = min(cur_shares, reduce_lots)
                    if sell_shares > 0:
                        amount = sell_shares * px
                        fee = calc_trade_commission(amount, commission_rate, min_commission)
                        est_proceeds += max(0.0, amount - fee)
                        remaining_shares[sym] -= sell_shares
                        pending_orders.append(
                            {
                                "symbol": sym,
                                "side": "SELL",
                                "shares": sell_shares,
                                "est_price": round(px, 4),
                                "est_amount": round(amount, 2),
                                "target_weight": round(target_weights[sym], 4),
                                "is_full_liquidation": remaining_shares[sym] == 0,
                                "signal_date": signal_date,
                                "reason": "波动率权重下调",
                            }
                        )

        # 2) 再买入 / 增持（向下取整到 100 股整数倍）
        est_cash_pool = cash + est_proceeds
        buy_needs: dict[str, float] = {}
        for sym in symbols:
            if sym not in target_weights:
                continue
            px = est_prices[sym]
            cur_val_after = remaining_shares.get(sym, 0) * px
            need = max(0.0, target_weights[sym] * total_asset - cur_val_after)
            if need > 0:
                buy_needs[sym] = need

        total_need = sum(buy_needs.values())
        if total_need > 0 and est_cash_pool > 0:
            scale = min(1.0, (est_cash_pool * 0.999) / total_need) if total_need > est_cash_pool else 1.0
            cash_left = est_cash_pool
            for sym, need in buy_needs.items():
                px = est_prices[sym]
                alloc_budget = min(cash_left, need * scale)
                max_gross = (
                    min(alloc_budget - min_commission, alloc_budget / (1.0 + commission_rate))
                    if min_commission > 0
                    else alloc_budget / (1.0 + commission_rate)
                )
                if max_gross <= 0:
                    continue
                buy_shares = int((max_gross / px) // lot_size) * lot_size
                if buy_shares >= lot_size:
                    amount = buy_shares * px
                    fee = calc_trade_commission(amount, commission_rate, min_commission)
                    if amount + fee <= cash_left + 1e-6:
                        cash_left -= amount + fee
                        pending_orders.append(
                            {
                                "symbol": sym,
                                "side": "BUY",
                                "shares": buy_shares,
                                "est_price": round(px, 4),
                                "est_amount": round(amount, 2),
                                "target_weight": round(target_weights[sym], 4),
                                "is_full_liquidation": False,
                                "signal_date": signal_date,
                                "reason": "入选Top-2建仓" if remaining_shares.get(sym, 0) == 0 else "波动率权重增持",
                            }
                        )

    qdii_alerts = [
        o["symbol"]
        for o in pending_orders
        if o["side"] == "BUY" and is_qdii_symbol(o["symbol"])
    ]
    ranked = sorted(symbols, key=lambda s: scores[s], reverse=True)
    ranking_rows = [
        {
            "rank": idx + 1,
            "symbol": sym,
            "momentum_pct": round(scores[sym] * 100.0, 2),
            "vol_pct": round(vols[sym] * 100.0, 3),
            "raw_close": round(est_prices[sym], 4),
            "current_weight_pct": round(current_weights[sym] * 100.0, 2),
            "target_weight_pct": round(target_weights.get(sym, 0.0) * 100.0, 2),
        }
        for idx, sym in enumerate(ranked)
    ]

    return {
        "signal_date": signal_date,
        "total_asset": round(total_asset, 2),
        "cash": round(float(state["cash"]), 2),
        "deadband_triggered": deadband_triggered,
        "max_weight_diff_pct": round(max_weight_diff * 100.0, 2),
        "weight_deadband_pct": round(weight_deadband * 100.0, 2),
        "rankings": ranking_rows,
        "pending_orders": pending_orders,
        "qdii_alerts": qdii_alerts,
    }


def _apply_orders_on_prices(
    state: dict[str, Any],
    orders: list[dict[str, Any]],
    exec_prices: dict[str, float],
    exec_date: str,
    skip_set: set[str],
    acc_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """严格按先卖后买顺序撮合订单、扣手续费并写入 trades.csv（更新内存 state）。"""
    cfg = state["config"]
    commission_rate = float(cfg.get("commission", 0.0001))
    min_commission = float(cfg.get("min_commission", 0.0))
    lot_size = int(cfg.get("lot_size", 100))

    cash = float(state["cash"])
    positions: dict[str, dict[str, float]] = dict(state.get("positions", {}))
    trade_rows: list[dict[str, Any]] = []
    filled_trades: list[dict[str, Any]] = []
    skipped_trades: list[dict[str, Any]] = []

    sell_orders = [o for o in orders if o["side"] == "SELL"]
    buy_orders = [o for o in orders if o["side"] == "BUY"]

    # 1) 严格先卖
    for o in sell_orders:
        sym = o["symbol"]
        cur_info = positions.get(sym, {"shares": 0.0, "avg_cost": 0.0})
        cur_shares = int(round(float(cur_info["shares"])))
        if cur_shares <= 0:
            continue
        sell_shares = cur_shares if o.get("is_full_liquidation") else min(cur_shares, int(o["shares"]))
        if sell_shares <= 0:
            continue
        px = float(exec_prices[sym])
        amount = sell_shares * px
        fee = calc_trade_commission(amount, commission_rate, min_commission)
        cash += amount - fee

        remain = cur_shares - sell_shares
        if remain <= 0:
            positions.pop(sym, None)
        else:
            positions[sym] = {"shares": float(remain), "avg_cost": float(cur_info["avg_cost"])}

        row = {
            "date": exec_date,
            "symbol": sym,
            "side": "SELL",
            "shares": sell_shares,
            "price": round(px, 4),
            "amount": round(amount, 2),
            "commission": round(fee, 4),
            "reason": o.get("reason", "卖出调仓"),
        }
        trade_rows.append(row)
        filled_trades.append(row)

    # 2) 后买（校验现金不透支 + 支持 --skip）
    for o in buy_orders:
        sym = o["symbol"]
        if sym in skip_set:
            skip_row = {
                "date": exec_date,
                "symbol": sym,
                "side": "SKIP",
                "shares": 0,
                "price": float(exec_prices.get(sym, o.get("est_price", 0.0))),
                "amount": 0.0,
                "commission": 0.0,
                "reason": "skipped_by_user",
            }
            trade_rows.append(skip_row)
            skipped_trades.append(skip_row)
            continue

        px = float(exec_prices[sym])
        buy_shares = int(o["shares"])
        while buy_shares > 0:
            amount = buy_shares * px
            fee = calc_trade_commission(amount, commission_rate, min_commission)
            if amount + fee <= cash + 1e-8:
                break
            buy_shares -= lot_size

        if buy_shares <= 0:
            skip_row = {
                "date": exec_date,
                "symbol": sym,
                "side": "SKIP",
                "shares": 0,
                "price": round(px, 4),
                "amount": 0.0,
                "commission": 0.0,
                "reason": "insufficient_cash_for_lot",
            }
            trade_rows.append(skip_row)
            skipped_trades.append(skip_row)
            continue

        amount = buy_shares * px
        fee = calc_trade_commission(amount, commission_rate, min_commission)
        cash = max(0.0, cash - (amount + fee))

        old_info = positions.get(sym, {"shares": 0.0, "avg_cost": 0.0})
        old_shares = float(old_info["shares"])
        old_cost = float(old_info["avg_cost"])
        new_shares = old_shares + float(buy_shares)
        new_avg_cost = (old_shares * old_cost + amount) / new_shares
        positions[sym] = {
            "shares": new_shares,
            "avg_cost": round(new_avg_cost, 6),
        }

        row = {
            "date": exec_date,
            "symbol": sym,
            "side": "BUY",
            "shares": buy_shares,
            "price": round(px, 4),
            "amount": round(amount, 2),
            "commission": round(fee, 4),
            "reason": o.get("reason", "买入调仓"),
        }
        trade_rows.append(row)
        filled_trades.append(row)

    state["cash"] = round(cash, 4)
    state["positions"] = positions
    state["pending_orders"] = []
    if trade_rows:
        _append_trades_csv(acc_dir, trade_rows)
    return filled_trades, skipped_trades


def init_paper_account(
    cash: float = 10_000.0,
    commission: float = 0.0001,
    min_commission: float = 0.0,
    symbols: list[str] | None = None,
    account_dir: str | Path = DEFAULT_PAPER_DIR,
    data_dir: str | Path = "data",
    source: str = "auto",
    demo: bool = False,
    refresh: bool = False,
    force: bool = False,
    weight_deadband: float = 0.05,
    lot_size: int = 100,
) -> dict[str, Any]:
    """初始化模拟盘账本与同步 1/N 等权躺平影子账户。"""
    if cash <= 0:
        raise ValueError("初始本金 cash 必须大于 0。")
    if commission < 0:
        raise ValueError("佣金费率 commission 不能为负数。")
    if min_commission < 0:
        raise ValueError("最低佣金 min_commission 不能为负数。")

    acc_dir = Path(account_dir)
    if _state_path(acc_dir).exists() and not force:
        raise FileExistsError(
            f"模拟盘账本 {acc_dir} 已存在，为防止误覆盖已阻止初始化；如需重置请传入 --force。"
        )

    cfg = PaperStrategyConfig(
        symbols=tuple(symbols) if symbols else PaperStrategyConfig.symbols,
        commission=float(commission),
        min_commission=float(min_commission),
        source=source,
        data_dir=str(data_dir),
        demo=bool(demo),
        weight_deadband=float(weight_deadband),
        lot_size=int(lot_size),
    )
    target_syms = list(cfg.symbols)
    hfq_map, raw_map, warnings = _load_symbol_pair(
        target_syms,
        source=cfg.source,
        data_dir=cfg.data_dir,
        demo=cfg.demo,
        refresh=refresh,
    )
    _, _, _, close_raw = _align_hfq_and_raw(hfq_map, raw_map, target_syms)
    init_date = close_raw.index[-1].strftime("%Y-%m-%d")

    n_assets = len(target_syms)
    alloc_each = float(cash) / float(n_assets)
    bench_positions: dict[str, dict[str, float]] = {}
    for sym in target_syms:
        init_px = float(close_raw[sym].iloc[-1])
        bench_positions[sym] = {
            "shares": alloc_each / init_px,
            "init_price": init_px,
        }

    state: dict[str, Any] = {
        "strategy_version": "v1.0",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "initial_cash": float(cash),
        "cash": float(cash),
        "positions": {},
        "config": asdict(cfg),
        "pending_orders": [],
        "last_signal_date": None,
        "last_processed_date": init_date,
        "trading_days_since_rebalance": 0,
        "last_signal_summary": None,
        "benchmark": {
            "init_date": init_date,
            "initial_cash": float(cash),
            "cash": 0.0,
            "positions": bench_positions,
        },
    }
    save_paper_state(state, acc_dir)
    pd.DataFrame(columns=TRADES_COLUMNS).to_csv(_trades_path(acc_dir), index=False)
    if _nav_path(acc_dir).exists():
        _nav_path(acc_dir).unlink()
    _upsert_nav_csv(
        account_dir=acc_dir,
        date_str=init_date,
        total_asset=float(cash),
        initial_cash=float(cash),
        cash=float(cash),
        benchmark_asset=float(cash),
        benchmark_initial_cash=float(cash),
    )
    return {
        "account_dir": str(acc_dir),
        "init_date": init_date,
        "cash": float(cash),
        "commission": float(commission),
        "min_commission": float(min_commission),
        "benchmark_positions": bench_positions,
        "warnings": warnings,
    }


def generate_signal(
    account_dir: str | Path = DEFAULT_PAPER_DIR,
    refresh: bool = True,
    data_dir: Optional[str | Path] = None,
    demo: Optional[bool] = None,
) -> dict[str, Any]:
    """同步 hfq 与 raw 共同有效交易日，严格用后复权算分并用不复权价生成 100 股整数倍计划。"""
    acc_dir = Path(account_dir)
    state = load_paper_state(acc_dir)
    cfg = state["config"]
    symbols = list(cfg["symbols"])
    eff_data_dir = str(data_dir if data_dir is not None else cfg.get("data_dir", "data"))
    eff_demo = bool(cfg.get("demo", False) if demo is None else demo)
    eff_source = str(cfg.get("source", "auto"))

    hfq_map, raw_map, warnings = _load_symbol_pair(
        symbols,
        source=eff_source,
        data_dir=eff_data_dir,
        demo=eff_demo,
        refresh=refresh,
    )
    _, close_hfq, _, close_raw = _align_hfq_and_raw(hfq_map, raw_map, symbols)
    plan = _compute_signal_plan_at_slice(state, close_hfq, close_raw)

    state["pending_orders"] = plan["pending_orders"]
    state["last_signal_date"] = plan["signal_date"]
    state["trading_days_since_rebalance"] = 0
    state["last_signal_summary"] = {
        "signal_date": plan["signal_date"],
        "deadband_triggered": plan["deadband_triggered"],
        "max_weight_diff": round(plan["max_weight_diff_pct"] / 100.0, 4),
        "rankings": plan["rankings"],
        "qdii_alerts": plan["qdii_alerts"],
    }
    save_paper_state(state, acc_dir)
    plan["warnings"] = warnings
    return plan


def execute_orders(
    account_dir: str | Path = DEFAULT_PAPER_DIR,
    price_overrides: dict[str, float] | None = None,
    skip_symbols: list[str] | set[str] | None = None,
    exec_date: Optional[str] = None,
    refresh: bool = True,
    data_dir: Optional[str | Path] = None,
    demo: Optional[bool] = None,
) -> dict[str, Any]:
    """按严格顺序（先卖后买）撮合 pending_orders，杜绝同日偷跑并统一收盘盯市口径。"""
    acc_dir = Path(account_dir)
    state = load_paper_state(acc_dir)
    orders = list(state.get("pending_orders", []))

    if not orders:
        return {
            "executed": False,
            "message": "当前没有待执行订单（pending_orders 为空），无需重复执行。",
            "filled_trades": [],
            "skipped_trades": [],
            "cash": float(state["cash"]),
            "warnings": [],
        }

    cfg = state["config"]
    symbols = list(cfg["symbols"])
    eff_data_dir = str(data_dir if data_dir is not None else cfg.get("data_dir", "data"))
    eff_demo = bool(cfg.get("demo", False) if demo is None else demo)
    eff_source = str(cfg.get("source", "auto"))

    skip_set = {s.strip() for s in (skip_symbols or []) if s.strip()}
    overrides = {str(k).strip(): float(v) for k, v in (price_overrides or {}).items()}
    for k, v in overrides.items():
        if v <= 0:
            raise ValueError(f"手动成交价必须大于 0: {k}={v}")

    last_sig_date = state.get("last_signal_date")
    hfq_map, raw_map, warnings = _load_symbol_pair(
        symbols,
        source=eff_source,
        data_dir=eff_data_dir,
        demo=eff_demo,
        refresh=False if overrides and not refresh else refresh,
    )
    _, _, open_raw, close_raw = _align_hfq_and_raw(hfq_map, raw_map, symbols)

    needed_syms = {
        o["symbol"]
        for o in orders
        if not (o["side"] == "BUY" and o["symbol"] in skip_set)
    }

    exec_prices: dict[str, float] = {}
    used_exec_date = exec_date

    if overrides and needed_syms.issubset(overrides.keys()):
        exec_prices = dict(overrides)
        if used_exec_date is None:
            latest_raw_date = close_raw.index[-1].strftime("%Y-%m-%d")
            if last_sig_date and latest_raw_date > last_sig_date:
                used_exec_date = open_raw.index[open_raw.index > pd.Timestamp(last_sig_date)][0].strftime("%Y-%m-%d")
            else:
                today_str = datetime.now().strftime("%Y-%m-%d")
                if last_sig_date and today_str <= last_sig_date:
                    used_exec_date = (pd.Timestamp(last_sig_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
                else:
                    used_exec_date = today_str
        # 若收盘价尚未落地则暂用当前成交/最近收盘价，一旦已有当日收盘价则严格用当日不复权收盘价盯市
        exec_ts = pd.Timestamp(used_exec_date)
        if exec_ts in close_raw.index:
            mark_prices = {sym: float(close_raw.loc[exec_ts, sym]) for sym in symbols}
        else:
            mark_prices = {
                sym: float(overrides.get(sym, close_raw[sym].iloc[-1]))
                for sym in symbols
            }
    else:
        if not last_sig_date:
            raise RuntimeError("缺少上次信号日期 last_signal_date，无法确定下一交易日。")
        sig_ts = pd.Timestamp(last_sig_date)
        next_open = open_raw.loc[open_raw.index > sig_ts]
        if next_open.empty:
            latest_bar_str = close_raw.index[-1].strftime("%Y-%m-%d")
            raise RuntimeError(
                f"尚未到达信号日（{last_sig_date}）之后的下一交易日（当前最新行情仅到 {latest_bar_str}），"
                "拒绝使用信号日当日价格偷跑成交！请等待下一交易日开盘后自动撮合，或使用 `--price 标的=价格` 手动输入实盘挂单价。"
            )
        target_bar_ts = next_open.index[0]
        used_exec_date = used_exec_date or target_bar_ts.strftime("%Y-%m-%d")
        exec_prices = {
            sym: float(overrides.get(sym, next_open.loc[target_bar_ts, sym]))
            for sym in symbols
        }
        mark_prices = {sym: float(close_raw.loc[target_bar_ts, sym]) for sym in symbols}

    filled_trades, skipped_trades = _apply_orders_on_prices(
        state=state,
        orders=orders,
        exec_prices=exec_prices,
        exec_date=used_exec_date,
        skip_set=skip_set,
        acc_dir=acc_dir,
    )
    if pd.Timestamp(used_exec_date) in close_raw.index:
        prev_proc = state.get("last_processed_date")
        if prev_proc is None or used_exec_date > str(prev_proc):
            state["last_processed_date"] = used_exec_date
    save_paper_state(state, acc_dir)

    total_asset, _, bench_asset = _compute_portfolio_valuation(state, mark_prices)
    nav_snap = _upsert_nav_csv(
        account_dir=acc_dir,
        date_str=used_exec_date,
        total_asset=total_asset,
        initial_cash=float(state["initial_cash"]),
        cash=float(state["cash"]),
        benchmark_asset=bench_asset,
        benchmark_initial_cash=float(state["benchmark"]["initial_cash"]),
    )

    return {
        "executed": True,
        "exec_date": used_exec_date,
        "filled_trades": filled_trades,
        "skipped_trades": skipped_trades,
        "cash": round(float(state["cash"]), 2),
        "nav_snapshot": nav_snap,
        "warnings": warnings,
    }


def _append_daily_log(account_dir: Path, line: str) -> None:
    log_path = _daily_log_path(account_dir)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(line.rstrip() + "\n")


def run_daily_simulation(
    account_dir: str | Path = DEFAULT_PAPER_DIR,
    refresh: bool = True,
    data_dir: Optional[str | Path] = None,
    demo: Optional[bool] = None,
    skip_symbols: list[str] | set[str] | None = None,
) -> dict[str, Any]:
    """幂等逐日自动推进与断电补登引擎（严格逐日先撮合、再收盘盯市、后检查信号）。"""
    acc_dir = Path(account_dir)
    state = load_paper_state(acc_dir)
    cfg = state["config"]
    symbols = list(cfg["symbols"])
    eff_data_dir = str(data_dir if data_dir is not None else cfg.get("data_dir", "data"))
    eff_demo = bool(cfg.get("demo", False) if demo is None else demo)
    eff_source = str(cfg.get("source", "auto"))
    rebalance_days = int(cfg.get("rebalance_days", 5))
    skip_set = {s.strip() for s in (skip_symbols or []) if s.strip()}

    hfq_map, raw_map, warnings = _load_symbol_pair(
        symbols,
        source=eff_source,
        data_dir=eff_data_dir,
        demo=eff_demo,
        refresh=refresh,
    )
    _, close_hfq, open_raw, close_raw = _align_hfq_and_raw(hfq_map, raw_map, symbols)
    common_dates = close_raw.index

    last_processed = state.get("last_processed_date") or state["benchmark"]["init_date"]
    last_proc_ts = pd.Timestamp(last_processed)
    unprocessed = [d for d in common_dates if d > last_proc_ts]

    if not unprocessed:
        latest_date = common_dates[-1].strftime("%Y-%m-%d")
        latest_prices = {sym: float(close_raw[sym].iloc[-1]) for sym in symbols}
        total_asset, _, bench_asset = _compute_portfolio_valuation(state, latest_prices)
        nav_snap = _upsert_nav_csv(
            account_dir=acc_dir,
            date_str=latest_date,
            total_asset=total_asset,
            initial_cash=float(state["initial_cash"]),
            cash=float(state["cash"]),
            benchmark_asset=bench_asset,
            benchmark_initial_cash=float(state["benchmark"]["initial_cash"]),
        )
        ts_now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        _append_daily_log(
            acc_dir,
            f"[{ts_now}] processed=0 | status=up_to_date | last_date={latest_date} | nav={nav_snap['total_asset']:.2f} ({nav_snap['return_pct']:+.2f}%) | pending={len(state.get('pending_orders', []))}",
        )
        return {
            "up_to_date": True,
            "message": f"已是最新交易日（{latest_date}），无需操作。",
            "processed_dates": [],
            "trades_executed": [],
            "skipped_trades": [],
            "last_processed_date": latest_date,
            "nav_snapshot": nav_snap,
            "pending_orders": state.get("pending_orders", []),
            "qdii_alerts": state.get("last_signal_summary", {}).get("qdii_alerts", []) if state.get("last_signal_summary") else [],
            "warnings": warnings,
        }

    all_filled_trades: list[dict[str, Any]] = []
    all_skipped_trades: list[dict[str, Any]] = []
    processed_str_list: list[str] = []
    last_nav_snap: Optional[dict[str, Any]] = None
    last_qdii_alerts: list[str] = []

    for d_ts in unprocessed:
        d_str = d_ts.strftime("%Y-%m-%d")

        # 1) 先撮合：若存在 pending_orders 且 signal_date < d，按 d 日真实不复权 Open 自动撮合
        pending = list(state.get("pending_orders", []))
        if pending:
            order_sig_date = pending[0].get("signal_date") or state.get("last_signal_date")
            if order_sig_date and str(order_sig_date) < d_str:
                open_prices = {sym: float(open_raw.loc[d_ts, sym]) for sym in symbols}
                filled, skipped = _apply_orders_on_prices(
                    state=state,
                    orders=pending,
                    exec_prices=open_prices,
                    exec_date=d_str,
                    skip_set=skip_set,
                    acc_dir=acc_dir,
                )
                all_filled_trades.extend(filled)
                all_skipped_trades.extend(skipped)

        # 2) 再盯市：严格按 d 日真实不复权 Close 核算模拟盘与 1/N 影子基准净值
        close_prices = {sym: float(close_raw.loc[d_ts, sym]) for sym in symbols}
        total_asset, _, bench_asset = _compute_portfolio_valuation(state, close_prices)
        last_nav_snap = _upsert_nav_csv(
            account_dir=acc_dir,
            date_str=d_str,
            total_asset=total_asset,
            initial_cash=float(state["initial_cash"]),
            cash=float(state["cash"]),
            benchmark_asset=bench_asset,
            benchmark_initial_cash=float(state["benchmark"]["initial_cash"]),
        )

        # 3) 后检查调仓信号：严格仅用截至 d_ts 的历史切片计算信号（零未来函数）
        days_since = int(state.get("trading_days_since_rebalance", 0)) + 1
        state["trading_days_since_rebalance"] = days_since
        never_signaled = state.get("last_signal_date") is None
        need_rebalance = (never_signaled or days_since >= rebalance_days) and not state.get("pending_orders")

        if need_rebalance:
            plan = _compute_signal_plan_at_slice(
                state=state,
                close_hfq_slice=close_hfq.loc[:d_ts],
                close_raw_slice=close_raw.loc[:d_ts],
            )
            state["pending_orders"] = plan["pending_orders"]
            state["last_signal_date"] = d_str
            state["trading_days_since_rebalance"] = 0
            last_qdii_alerts = plan["qdii_alerts"]
            state["last_signal_summary"] = {
                "signal_date": d_str,
                "deadband_triggered": plan["deadband_triggered"],
                "max_weight_diff": round(plan["max_weight_diff_pct"] / 100.0, 4),
                "rankings": plan["rankings"],
                "qdii_alerts": plan["qdii_alerts"],
            }

        state["last_processed_date"] = d_str
        save_paper_state(state, acc_dir)
        processed_str_list.append(d_str)

    assert last_nav_snap is not None
    pending_after = state.get("pending_orders", [])
    pending_summary = (
        ", ".join(f"{o['side']}:{o['symbol']}x{o['shares']}" for o in pending_after)
        if pending_after
        else "none"
    )
    ts_now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    _append_daily_log(
        acc_dir,
        f"[{ts_now}] processed={len(processed_str_list)}d ({processed_str_list[0]}..{processed_str_list[-1]}) "
        f"| trades={len(all_filled_trades)} | nav={last_nav_snap['total_asset']:.2f} ({last_nav_snap['return_pct']:+.2f}%) "
        f"| bench={last_nav_snap['benchmark_asset']:.2f} ({last_nav_snap['benchmark_return_pct']:+.2f}%) "
        f"| next_pending=[{pending_summary}]",
    )

    return {
        "up_to_date": False,
        "message": f"已完成 {len(processed_str_list)} 个交易日补登推进（{processed_str_list[0]} ~ {processed_str_list[-1]}）。",
        "processed_dates": processed_str_list,
        "trades_executed": all_filled_trades,
        "skipped_trades": all_skipped_trades,
        "last_processed_date": processed_str_list[-1],
        "nav_snapshot": last_nav_snap,
        "pending_orders": pending_after,
        "qdii_alerts": last_qdii_alerts,
        "warnings": warnings,
    }


def get_paper_status(
    account_dir: str | Path = DEFAULT_PAPER_DIR,
    refresh: bool = True,
    data_dir: Optional[str | Path] = None,
    demo: Optional[bool] = None,
    output_md_path: str | Path = DEFAULT_STATUS_MD,
) -> dict[str, Any]:
    """盯市计算当前持仓市值、累计收益、最大回撤并与 1/N 等权影子账户对比。"""
    acc_dir = Path(account_dir)
    state = load_paper_state(acc_dir)
    cfg = state["config"]
    symbols = list(cfg["symbols"])
    eff_data_dir = str(data_dir if data_dir is not None else cfg.get("data_dir", "data"))
    eff_demo = bool(cfg.get("demo", False) if demo is None else demo)
    eff_source = str(cfg.get("source", "auto"))

    hfq_map, raw_map, warnings = _load_symbol_pair(
        symbols,
        source=eff_source,
        data_dir=eff_data_dir,
        demo=eff_demo,
        refresh=refresh,
    )
    _, _, _, close_raw = _align_hfq_and_raw(hfq_map, raw_map, symbols)
    latest_date = close_raw.index[-1].strftime("%Y-%m-%d")
    cur_prices = {sym: float(close_raw[sym].iloc[-1]) for sym in symbols}

    total_asset, pos_details, bench_asset = _compute_portfolio_valuation(state, cur_prices)
    cash = float(state["cash"])
    initial_cash = float(state["initial_cash"])

    nav_snap = _upsert_nav_csv(
        account_dir=acc_dir,
        date_str=latest_date,
        total_asset=total_asset,
        initial_cash=initial_cash,
        cash=cash,
        benchmark_asset=bench_asset,
        benchmark_initial_cash=float(state["benchmark"]["initial_cash"]),
    )

    trades_file = _trades_path(acc_dir)
    recent_trades: list[dict[str, Any]] = []
    if trades_file.exists():
        t_df = pd.read_csv(trades_file, dtype={"symbol": str})
        filled_df = t_df[pd.to_numeric(t_df["shares"], errors="coerce").fillna(0) > 0]
        trade_count = int(len(filled_df))
        total_commission = float(pd.to_numeric(filled_df["commission"], errors="coerce").fillna(0.0).sum())
        if not t_df.empty:
            recent_trades = t_df.iloc[::-1].head(30).fillna("").to_dict(orient="records")
    else:
        trade_count = 0
        total_commission = 0.0

    nav_df = pd.read_csv(_nav_path(acc_dir))
    bench_series = pd.to_numeric(nav_df["benchmark_asset"], errors="coerce").astype(float)
    bench_dd = float(((bench_series / bench_series.cummax()) - 1.0).min() * 100.0) if not bench_series.empty else 0.0
    nav_history = nav_df.to_dict(orient="records")

    alpha_pct = nav_snap["return_pct"] - nav_snap["benchmark_return_pct"]

    holding_rows = [
        {
            "标的": sym,
            "持有股数": int(round(d["shares"])),
            "成本价": round(d["avg_cost"], 4),
            "现价": round(d["price"], 4),
            "市值": round(d["market_value"], 2),
            "浮盈亏": round(d["pnl"], 2),
            "浮盈亏 [%]": round(d["pnl_pct"], 2),
            "仓位占比 [%]": round(d["weight_pct"], 2),
        }
        for sym, d in pos_details.items()
    ]

    pending_orders = list(state.get("pending_orders", []))
    qdii_alerts = [
        o["symbol"]
        for o in pending_orders
        if o.get("side") == "BUY" and is_qdii_symbol(o["symbol"])
    ]

    summary = {
        "as_of_date": latest_date,
        "last_processed_date": state.get("last_processed_date"),
        "last_signal_date": state.get("last_signal_date"),
        "trading_days_since_rebalance": int(state.get("trading_days_since_rebalance", 0)),
        "initial_cash": round(initial_cash, 2),
        "cash": round(cash, 2),
        "cash_pct": round(nav_snap["cash_pct"], 2),
        "total_asset": round(total_asset, 2),
        "return_pct": round(nav_snap["return_pct"], 2),
        "max_drawdown_pct": round(nav_snap["max_drawdown_pct"], 2),
        "trade_count": trade_count,
        "total_commission": round(total_commission, 2),
        "benchmark_asset": round(bench_asset, 2),
        "benchmark_return_pct": round(nav_snap["benchmark_return_pct"], 2),
        "benchmark_max_drawdown_pct": round(bench_dd, 2),
        "alpha_pct": round(alpha_pct, 2),
        "pending_orders_count": len(pending_orders),
    }

    md_path = Path(output_md_path)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_lines = [
        "# ETF-Analy 模拟盘盯市报告（v1.0 闲钱策略）",
        "",
        f"- **估值日期**: `{latest_date}` | **账户目录**: `{acc_dir}`",
        f"- **策略配置**: `top_k={cfg['top_k']}` | `inv_vol(20)` | `rb={cfg['rebalance_days']}日` | `deadband={cfg['weight_deadband']*100:.0f}%` | `佣金={cfg['commission']*10000:.1f}万` (最低 `{cfg['min_commission']}`)",
        "",
        "## 1. 组合绩效 vs 1/N 影子基准",
        "",
        "| 账户 | 初始本金 | 当前总资产 | 累计收益率 | 最大回撤 | 现金占比 | 累计成交 / 手续费 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| **v1.0 模拟盘** | {initial_cash:,.2f} | {total_asset:,.2f} | {summary['return_pct']:+.2f}% | {summary['max_drawdown_pct']:.2f}% | {summary['cash_pct']:.1f}% | {trade_count} 笔 / {total_commission:.2f} |",
        f"| **1/N 等权影子基准** | {state['benchmark']['initial_cash']:,.2f} | {bench_asset:,.2f} | {summary['benchmark_return_pct']:+.2f}% | {bench_dd:.2f}% | 0.0% | - |",
        "",
        f"- **超额收益 (Alpha)**: `{summary['alpha_pct']:+.2f}%`",
        "",
        "## 2. 当前持仓明细",
        "",
    ]
    if holding_rows:
        md_lines.extend(
            [
                "| 标的 | 持有股数 | 成本价 | 现价 | 市值 | 浮盈亏 | 浮盈亏 [%] | 占比 [%] |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in holding_rows:
            md_lines.append(
                f"| {r['标的']} | {r['持有股数']} | {r['成本价']:.4f} | {r['现价']:.4f} | {r['市值']:,.2f} | {r['浮盈亏']:+.2f} | {r['浮盈亏 [%]']:+.2f}% | {r['仓位占比 [%]']:.1f}% |"
            )
    else:
        md_lines.append("_当前为空仓（100% 现金）。_")

    md_lines.append("")
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    return {
        "initialized": True,
        "summary": summary,
        "config": cfg,
        "holdings": holding_rows,
        "pending_orders": pending_orders,
        "qdii_alerts": qdii_alerts,
        "recent_trades": recent_trades,
        "nav_history": nav_history,
        "report_path": str(md_path),
        "warnings": warnings,
    }
