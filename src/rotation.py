"""多 ETF 双重动量轮动引擎（支持多槽位 top_k、国债 ETF 避险、波动率倒数加权与分槽位硬止损）。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Literal, Optional

import numpy as np
import pandas as pd

from src.data_loader import generate_demo_ohlcv, load_etf_data, validate_ohlcv
from src.experiments import split_train_test
from src.strategies import compute_equity_metrics

StopLossAction = Literal["hold_cash", "substitute_next"]
WeightingMethod = Literal["equal", "inv_vol"]

DEFAULT_ROTATION_SYMBOLS = ["510300", "518880", "513100"]
DEFAULT_SAFE_HAVEN_SYMBOL = "511010"


@dataclass
class _PositionSlot:
    """单个持仓标的的份额与开仓均价记录。"""

    shares: float
    entry_price: float


def infer_symbol_source(symbol: str, source: str = "auto") -> str:
    """根据代码自动推断或校验数据源。"""
    clean = source.strip().lower()
    if clean in {"yfinance", "akshare"}:
        return clean
    sym = symbol.strip()
    return "akshare" if sym.isdigit() else "yfinance"


def _normalize_safe_haven(safe_haven_symbol: Optional[str]) -> Optional[str]:
    """标准化避险资产代码（None 或 'CASH' 均视为纯现金）。"""
    if safe_haven_symbol is None:
        return None
    cleaned = str(safe_haven_symbol).strip()
    if cleaned.upper() in {"", "NONE", "CASH"}:
        return None
    return cleaned


def _generate_demo_bond_ohlcv(
    periods: int = 1250,
    seed: int = 777,
    start_date: str = "2020-01-02",
) -> pd.DataFrame:
    """生成离线演示用的低波防守型国债 ETF 日线数据。"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start_date, periods=periods)
    # 年化约 3.2% 收益、约 1.5% 年化波动
    daily_drift = 0.032 / 252.0
    daily_vol = 0.015 / np.sqrt(252.0)
    log_returns = rng.normal(daily_drift, daily_vol, size=periods)
    close = 100.0 * np.exp(np.cumsum(log_returns))
    prev_close = np.concatenate([[100.0], close[:-1]])
    open_price = prev_close * (1.0 + rng.normal(0.0, daily_vol * 0.35, size=periods))
    high = np.maximum(open_price, close) * (1.0 + np.abs(rng.normal(0.0005, 0.0003, size=periods)))
    low = np.minimum(open_price, close) * (1.0 - np.abs(rng.normal(0.0005, 0.0003, size=periods)))
    low = np.maximum(low, 0.01)
    volume = rng.integers(300_000, 1_500_000, size=periods).astype(float)
    df = pd.DataFrame(
        {
            "Open": np.round(open_price, 4),
            "High": np.round(high, 4),
            "Low": np.round(low, 4),
            "Close": np.round(close, 4),
            "Volume": volume,
        },
        index=dates,
    )
    df.index.name = "Date"
    validate_ohlcv(df)
    return df


def load_rotation_universe(
    symbols: list[str] | None = None,
    source: str = "auto",
    period: str = "5y",
    start: Optional[str] = None,
    end: Optional[str] = None,
    refresh: bool = False,
    data_dir: str | Path = "data",
    demo: bool = False,
    safe_haven_symbol: Optional[str] = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, Any]]]:
    """加载多只 ETF（及可选避险国债 ETF）日线行情并返回 (OHLCV 字典, 加载元信息字典)。"""
    clean_symbols: list[str] = []
    for s in (symbols or DEFAULT_ROTATION_SYMBOLS):
        sym = s.strip()
        if sym and sym not in clean_symbols:
            clean_symbols.append(sym)
    if len(clean_symbols) < 2:
        raise ValueError("多标的轮动至少需要 2 只 ETF。")

    eff_safe = _normalize_safe_haven(safe_haven_symbol)
    all_to_load = list(clean_symbols)
    if eff_safe and eff_safe not in all_to_load:
        all_to_load.append(eff_safe)

    price_map: dict[str, pd.DataFrame] = {}
    meta_map: dict[str, dict[str, Any]] = {}

    for idx, sym in enumerate(all_to_load):
        if demo:
            if eff_safe and sym == eff_safe:
                df = _generate_demo_bond_ohlcv(periods=1250, seed=777, start_date="2020-01-02")
            else:
                df = generate_demo_ohlcv(periods=1250, seed=101 + idx * 37, start_date="2020-01-02")
            if start:
                df = df[df.index >= pd.Timestamp(start)]
            if end:
                df = df[df.index <= pd.Timestamp(end)]
            price_map[sym] = df
            meta_map[sym] = {"source": "demo", "from_cache": False, "raw_rows": len(df)}
        else:
            sym_source = infer_symbol_source(sym, source=source)
            eff_sym = sym.upper() if sym_source == "yfinance" else sym
            df, cache_path, from_cache = load_etf_data(
                symbol=eff_sym,
                source=sym_source,
                period=period,
                start=start,
                end=end,
                refresh=refresh,
                data_dir=data_dir,
                demo=False,
            )
            price_map[sym] = df
            meta_map[sym] = {
                "source": sym_source,
                "from_cache": from_cache,
                "cache_path": str(cache_path) if cache_path else None,
                "raw_rows": len(df),
            }

    return price_map, meta_map


def align_multi_etf_data(
    price_map: dict[str, pd.DataFrame],
    symbols: list[str] | None = None,
    safe_haven_symbol: Optional[str] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """对多只 ETF（含可选避险资产）取共同交易日交集（inner join），返回对齐后的 (open_df, close_df)。"""
    target_symbols = list(symbols or price_map.keys())
    if len(target_symbols) < 2:
        raise ValueError("多标的轮动至少需要 2 只 ETF。")

    eff_safe = _normalize_safe_haven(safe_haven_symbol)
    align_symbols = list(target_symbols)
    if eff_safe and eff_safe not in align_symbols:
        align_symbols.append(eff_safe)

    open_frames = {}
    close_frames = {}
    for sym in align_symbols:
        if sym not in price_map or price_map[sym].empty:
            raise ValueError(f"标的 {sym} 行情数据缺失或为空。")
        df = price_map[sym].sort_index(ascending=True)
        open_frames[sym] = df["Open"]
        close_frames[sym] = df["Close"]

    open_df = pd.DataFrame(open_frames).dropna(how="any").sort_index(ascending=True)
    close_df = pd.DataFrame(close_frames).dropna(how="any").sort_index(ascending=True)

    common_idx = open_df.index.intersection(close_df.index)
    open_df = open_df.loc[common_idx]
    close_df = close_df.loc[common_idx]

    if open_df.empty or close_df.empty:
        raise ValueError("多只 ETF 取交易日交集后数据为空，请检查时间范围是否重叠。")
    if open_df.isna().any().any() or close_df.isna().any().any():
        raise ValueError("对齐后的多标的开盘/收盘价存在缺失值。")

    return open_df, close_df


def build_holding_segments(
    dates: pd.DatetimeIndex,
    holdings: pd.Series,
    equity: pd.Series,
) -> list[dict[str, Any]]:
    """将每日持仓标签序列聚合为连续持仓色块区间（含区间收益）。"""
    if holdings.empty or len(dates) != len(holdings):
        return []

    segments: list[dict[str, Any]] = []
    start_idx = 0
    cur_label = str(holdings.iloc[0])

    for idx in range(1, len(holdings) + 1):
        is_end = idx == len(holdings) or str(holdings.iloc[idx]) != cur_label
        if is_end:
            end_idx = idx - 1
            base_eq = float(equity.iloc[start_idx - 1]) if start_idx > 0 else float(equity.iloc[start_idx])
            end_eq = float(equity.iloc[end_idx])
            seg_ret = ((end_eq / base_eq) - 1.0) * 100.0 if base_eq > 0 else 0.0
            segments.append(
                {
                    "symbol": cur_label,
                    "start_date": dates[start_idx].strftime("%Y-%m-%d"),
                    "end_date": dates[end_idx].strftime("%Y-%m-%d"),
                    "days": int(end_idx - start_idx + 1),
                    "return_pct": round(seg_ret, 2),
                }
            )
            if idx < len(holdings):
                start_idx = idx
                cur_label = str(holdings.iloc[idx])

    return segments


def _format_holding_label(
    positions: dict[str, _PositionSlot],
    ordered_symbols: list[str],
    top_k: int,
    safe_haven_symbol: Optional[str] = None,
) -> str:
    """格式化每日持仓标签（top_k=1 时保持纯代码/避险代码/CASH，top_k>1 时展示组合与避险槽位）。"""
    held_off = [sym for sym in ordered_symbols if sym in positions]
    has_safe = bool(safe_haven_symbol and safe_haven_symbol in positions)
    if not held_off:
        return safe_haven_symbol if has_safe else "CASH"
    if top_k == 1:
        return held_off[0]
    if len(held_off) < top_k:
        tail = safe_haven_symbol if has_safe else "CASH"
        return "+".join([*held_off, tail])
    return "+".join(held_off)


def _select_rebalance_targets(
    ordered_symbols: list[str],
    scores: dict[str, float],
    current_positions: dict[str, _PositionSlot],
    top_k: int,
    use_cash_filter: bool,
    switch_buffer: float,
    weighting_method: WeightingMethod = "equal",
    vols: Optional[dict[str, float]] = None,
    safe_haven_symbol: Optional[str] = None,
) -> dict[str, float]:
    """根据动量排序、绝对动量过滤、防抖阈值及配权方式计算目标权重。"""
    ranked = sorted(ordered_symbols, key=lambda s: scores[s], reverse=True)
    eligible = [s for s in ranked if (not use_cash_filter) or (scores[s] > 0.0)]
    selected = eligible[:top_k]

    held_offensive = {s: slot for s, slot in current_positions.items() if s in ordered_symbols}
    if switch_buffer > 0.0 and held_offensive and selected:
        held_eligible = [s for s in held_offensive if s in eligible]
        incumbents_to_drop = sorted(
            [s for s in held_eligible if s not in selected],
            key=lambda s: scores[s],
        )
        challengers = [s for s in selected if s not in held_offensive]
        for inc_sym, chal_sym in zip(incumbents_to_drop, challengers):
            if scores[chal_sym] <= scores[inc_sym] + float(switch_buffer):
                selected = [inc_sym if s == chal_sym else s for s in selected]

    m = len(selected)
    off_budget = float(m) / float(top_k)
    def_budget = max(0.0, 1.0 - off_budget)
    target_weights: dict[str, float] = {}

    if m >= 1:
        if weighting_method == "equal":
            slot_weight = 1.0 / float(top_k)
            for sym in selected:
                target_weights[sym] = slot_weight
        else:
            if vols is None:
                raise ValueError("weighting_method='inv_vol' 需要提供波动率字典。")
            inv_vols = {sym: 1.0 / max(float(vols[sym]), 1e-8) for sym in selected}
            total_inv_vol = sum(inv_vols.values())
            for sym in selected:
                target_weights[sym] = off_budget * (inv_vols[sym] / total_inv_vol)

    if safe_haven_symbol and def_budget > 1e-9:
        target_weights[safe_haven_symbol] = def_budget

    return target_weights


def run_rotation_backtest(
    price_map: dict[str, pd.DataFrame],
    symbols: list[str] | None = None,
    lookback: int = 20,
    rebalance_days: int = 20,
    top_k: int = 1,
    use_cash_filter: bool = True,
    switch_buffer: float = 0.0,
    stop_loss: Optional[float] = 0.05,
    stop_loss_action: StopLossAction = "hold_cash",
    commission: float = 0.001,
    cash: float = 100_000.0,
    safe_haven_symbol: Optional[str] = None,
    weighting_method: WeightingMethod = "equal",
    vol_window: int = 20,
) -> dict[str, Any]:
    """逐日推进运行多 ETF 双重动量轮动（严格 T 日收盘决策，T+1 日开盘净额成交）。"""
    if lookback <= 0:
        raise ValueError("动量回看窗口 lookback 必须为正整数。")
    if rebalance_days <= 0:
        raise ValueError("定期调仓周期 rebalance_days 必须为正整数。")
    if switch_buffer < 0:
        raise ValueError("换仓防抖阈值 switch_buffer 不能为负数。")
    if stop_loss is not None and stop_loss < 0:
        raise ValueError("止损比例 stop_loss 不能为负数。")
    if stop_loss_action not in {"hold_cash", "substitute_next"}:
        raise ValueError(f"不支持的止损后行为: {stop_loss_action}")
    if weighting_method not in {"equal", "inv_vol"}:
        raise ValueError(f"不支持的配权方式: {weighting_method}")
    if vol_window < 2:
        raise ValueError("波动率窗口 vol_window 必须 >= 2。")
    if commission < 0:
        raise ValueError("单边手续费 commission 不能为负数。")
    if cash <= 0:
        raise ValueError("初始资金 cash 必须大于 0。")

    eff_safe = _normalize_safe_haven(safe_haven_symbol)
    raw_attack_symbols = list(symbols or [s for s in price_map.keys() if s != eff_safe])
    if eff_safe and eff_safe in raw_attack_symbols:
        raise ValueError(f"避险资产代码 {eff_safe} 不能与进攻标的池 {raw_attack_symbols} 重复。")

    open_df, close_df = align_multi_etf_data(
        price_map,
        symbols=raw_attack_symbols,
        safe_haven_symbol=eff_safe,
    )
    attack_symbols = [s for s in close_df.columns if s != eff_safe]
    all_trade_symbols = [*attack_symbols, eff_safe] if eff_safe else list(attack_symbols)

    if not 1 <= int(top_k) <= len(attack_symbols):
        raise ValueError(f"同时持有数量 top_k ({top_k}) 必须在 [1, {len(attack_symbols)}] 之间。")

    top_k_int = int(top_k)
    n_bars = len(close_df)
    warmup = max(int(lookback), int(vol_window)) if weighting_method == "inv_vol" else int(lookback)
    if n_bars <= warmup + 2:
        raise ValueError(f"共同交易日数量 ({n_bars}) 不足以覆盖预热窗口 ({warmup})。")

    eff_stop_loss = None if stop_loss is None or stop_loss == 0 else float(stop_loss)
    dates = close_df.index

    # 预计算日频动量得分与历史波动率（严格只使用 <= t 日收盘价，绝无未来函数）
    momentum_df = close_df[attack_symbols] / close_df[attack_symbols].shift(lookback) - 1.0
    vol_df = close_df[attack_symbols].pct_change().rolling(window=int(vol_window)).std(ddof=1)

    positions: dict[str, _PositionSlot] = {}
    cash_balance = float(cash)
    stopped_out_set: set[str] = set()

    pending_action: Optional[tuple[Any, ...]] = None
    stop_loss_count = 0
    total_commission = 0.0

    equity_values: list[float] = []
    holding_values: list[str] = []
    cash_fraction_values: list[float] = []
    defensive_fraction_values: list[float] = []
    trade_logs: list[dict[str, Any]] = []

    open_arr = {sym: open_df[sym].to_numpy(dtype=float) for sym in all_trade_symbols}
    close_arr = {sym: close_df[sym].to_numpy(dtype=float) for sym in all_trade_symbols}
    mom_arr = {sym: momentum_df[sym].to_numpy(dtype=float) for sym in attack_symbols}
    vol_arr = {sym: vol_df[sym].to_numpy(dtype=float) for sym in attack_symbols}

    for t in range(warmup, n_bars):
        exec_date = dates[t].strftime("%Y-%m-%d")

        # 1) T 日开盘执行前一日（T-1 收盘）发出的调仓或止损指令
        if pending_action is not None:
            kind = pending_action[0]
            if kind == "rebalance":
                _, target_weights, reason, signal_date = pending_action
                pending_action = None

                old_label = _format_holding_label(positions, attack_symbols, top_k_int, eff_safe)
                old_held_set = set(positions.keys())
                new_held_set = set(target_weights.keys())

                total_open_eq = cash_balance + sum(
                    slot.shares * open_arr[sym][t] for sym, slot in positions.items()
                )
                all_syms = [s for s in all_trade_symbols if s in old_held_set or s in new_held_set]

                deltas: dict[str, float] = {}
                for sym in all_syms:
                    cur_val = positions[sym].shares * open_arr[sym][t] if sym in positions else 0.0
                    tgt_val = target_weights.get(sym, 0.0) * total_open_eq
                    deltas[sym] = tgt_val - cur_val

                fee_paid = 0.0
                sold_syms: list[str] = []
                bought_syms: list[str] = []
                sell_prices: dict[str, float] = {}
                buy_prices: dict[str, float] = {}

                # 先执行净卖出（delta < 0）
                for sym in all_syms:
                    dv = deltas[sym]
                    if dv < -1e-8 and sym in positions:
                        px = open_arr[sym][t]
                        cur_val = positions[sym].shares * px
                        sell_gross = min(cur_val, -dv)
                        sell_fee = sell_gross * commission
                        cash_balance += sell_gross - sell_fee
                        fee_paid += sell_fee
                        sold_syms.append(sym)
                        sell_prices[sym] = round(float(px), 4)

                        if sym not in target_weights or cur_val - sell_gross <= 1e-8:
                            del positions[sym]
                        else:
                            positions[sym].shares -= sell_gross / px

                # 再执行净买入（delta > 0），按实际可用现金等比例买入
                buy_deltas = {sym: dv for sym, dv in deltas.items() if dv > 1e-8}
                sum_buy_delta = sum(buy_deltas.values())
                if sum_buy_delta > 1e-8 and cash_balance > 1e-8:
                    max_affordable_gross = cash_balance / (1.0 + commission)
                    scale = min(1.0, max_affordable_gross / sum_buy_delta)
                    for sym, dv in buy_deltas.items():
                        px = open_arr[sym][t]
                        buy_gross = dv * scale
                        buy_fee = buy_gross * commission
                        added_shares = buy_gross / px
                        cash_balance -= buy_gross + buy_fee
                        fee_paid += buy_fee
                        bought_syms.append(sym)
                        buy_prices[sym] = round(float(px), 4)

                        if sym in positions:
                            positions[sym].shares += added_shares
                        else:
                            positions[sym] = _PositionSlot(shares=added_shares, entry_price=px)

                    if cash_balance < 1e-6 and len(target_weights) >= 1 and sum(target_weights.values()) >= 1.0 - 1e-6:
                        cash_balance = max(0.0, cash_balance)

                if sold_syms or bought_syms:
                    total_commission += fee_paid
                    new_label = _format_holding_label(positions, attack_symbols, top_k_int, eff_safe)
                    eq_after_exec = cash_balance + sum(
                        slot.shares * open_arr[sym][t] for sym, slot in positions.items()
                    )
                    if old_label == "CASH" and new_label != "CASH":
                        action = "买入建仓"
                    elif old_label != "CASH" and new_label == "CASH":
                        action = "清仓避险"
                    elif old_held_set == new_held_set:
                        action = "权重再平衡"
                    else:
                        action = "轮动换仓"

                    trade_logs.append(
                        {
                            "signal_date": signal_date,
                            "date": exec_date,
                            "action": action,
                            "from_symbol": old_label,
                            "to_symbol": new_label,
                            "reason": reason,
                            "sell_price": (
                                sell_prices[sold_syms[0]]
                                if len(sold_syms) == 1
                                else (sell_prices if sell_prices else None)
                            ),
                            "buy_price": (
                                buy_prices[bought_syms[0]]
                                if len(bought_syms) == 1
                                else (buy_prices if buy_prices else None)
                            ),
                            "fee": round(float(fee_paid), 2),
                            "equity_after": round(float(eq_after_exec), 2),
                        }
                    )

            elif kind == "stop_loss":
                _, sl_orders, signal_date = pending_action
                pending_action = None

                for sell_sym, sub_sym, reason in sl_orders:
                    if sell_sym not in positions:
                        continue
                    sell_px = open_arr[sell_sym][t]
                    sell_gross = positions[sell_sym].shares * sell_px
                    sell_fee = sell_gross * commission
                    proceeds = sell_gross - sell_fee
                    del positions[sell_sym]

                    fee_paid = sell_fee
                    buy_px = None

                    if sub_sym is not None and (sub_sym not in positions or sub_sym == eff_safe):
                        buy_px = open_arr[sub_sym][t]
                        buy_gross = proceeds / (1.0 + commission)
                        buy_fee = proceeds - buy_gross
                        added_shares = buy_gross / buy_px
                        if sub_sym in positions:
                            positions[sub_sym].shares += added_shares
                        else:
                            positions[sub_sym] = _PositionSlot(
                                shares=added_shares,
                                entry_price=buy_px,
                            )
                        fee_paid += buy_fee
                        action = "止损避险" if sub_sym == eff_safe else "止损替补"
                    else:
                        cash_balance += proceeds
                        action = "止损平仓"

                    total_commission += fee_paid
                    new_label = _format_holding_label(positions, attack_symbols, top_k_int, eff_safe)
                    eq_after_exec = cash_balance + sum(
                        slot.shares * open_arr[sym][t] for sym, slot in positions.items()
                    )
                    trade_logs.append(
                        {
                            "signal_date": signal_date,
                            "date": exec_date,
                            "action": action,
                            "from_symbol": sell_sym if top_k_int == 1 else f"{sell_sym} (槽位)",
                            "to_symbol": sub_sym if sub_sym is not None else ("CASH" if top_k_int == 1 else "CASH (槽位)"),
                            "reason": reason,
                            "sell_price": round(float(sell_px), 4),
                            "buy_price": round(float(buy_px), 4) if buy_px is not None else None,
                            "fee": round(float(fee_paid), 2),
                            "equity_after": round(float(eq_after_exec), 2),
                            "holding_after": new_label,
                        }
                    )

        # 2) T 日收盘估值
        day_equity = cash_balance + sum(
            slot.shares * close_arr[sym][t] for sym, slot in positions.items()
        )
        safe_val = (
            positions[eff_safe].shares * close_arr[eff_safe][t]
            if (eff_safe and eff_safe in positions)
            else 0.0
        )
        equity_values.append(day_equity)
        holding_values.append(_format_holding_label(positions, attack_symbols, top_k_int, eff_safe))
        cash_fraction_values.append(cash_balance / day_equity if day_equity > 0 else 1.0)
        defensive_fraction_values.append((cash_balance + safe_val) / day_equity if day_equity > 0 else 1.0)

        if t >= n_bars - 1:
            break

        # 3) T 日收盘后决策（仅使用 <= t 的收盘数据，在 t+1 开盘成交）
        signal_date = exec_date
        is_rebalance_day = (t - warmup) % rebalance_days == 0
        scores = {sym: float(mom_arr[sym][t]) for sym in attack_symbols}
        vols = {
            sym: (1e-8 if (pd.isna(vol_arr[sym][t]) or float(vol_arr[sym][t]) < 1e-8) else float(vol_arr[sym][t]))
            for sym in attack_symbols
        }

        if is_rebalance_day:
            stopped_out_set.clear()
            target_weights = _select_rebalance_targets(
                ordered_symbols=attack_symbols,
                scores=scores,
                current_positions=positions,
                top_k=top_k_int,
                use_cash_filter=use_cash_filter,
                switch_buffer=switch_buffer,
                weighting_method=weighting_method,
                vols=vols,
                safe_haven_symbol=eff_safe,
            )
            keys_changed = set(target_weights.keys()) != set(positions.keys())
            should_rebalance = keys_changed or (
                weighting_method == "inv_vol" and bool(target_weights or positions)
            )
            if should_rebalance:
                if not any(s in target_weights for s in attack_symbols) and any(s in positions for s in attack_symbols):
                    reason = f"绝对动量切入{eff_safe}" if eff_safe else "绝对动量避险"
                elif not keys_changed and weighting_method == "inv_vol":
                    reason = "波动率倒数权重再平衡"
                else:
                    reason = "定期调仓"
                pending_action = ("rebalance", target_weights, reason, signal_date)
        else:
            # 非定期调仓日：仅检查进攻标的的内层硬止损（避险国债 ETF 永不触发进攻止损）
            if eff_stop_loss is not None:
                triggered_syms: list[str] = []
                for sym in [s for s in attack_symbols if s in positions]:
                    unrealized_pl = close_arr[sym][t] / positions[sym].entry_price - 1.0
                    if unrealized_pl <= -eff_stop_loss:
                        triggered_syms.append(sym)
                        stop_loss_count += 1
                        stopped_out_set.add(sym)

                if triggered_syms:
                    sl_orders: list[tuple[str, Optional[str], str]] = []
                    reserved_subs = {s for s in positions if s in attack_symbols} | stopped_out_set
                    for sell_sym in triggered_syms:
                        if stop_loss_action == "hold_cash":
                            if eff_safe is not None:
                                sl_orders.append((sell_sym, eff_safe, f"触发硬止损-切入{eff_safe}"))
                            else:
                                sl_orders.append((sell_sym, None, "触发硬止损-原地冷静"))
                        else:
                            remaining = [s for s in attack_symbols if s not in reserved_subs]
                            if remaining:
                                sub_sym = max(remaining, key=lambda s: scores[s])
                                if (not use_cash_filter) or (scores[sub_sym] > 0.0):
                                    reserved_subs.add(sub_sym)
                                    sl_orders.append((sell_sym, sub_sym, "触发硬止损-替补切换"))
                                elif eff_safe is not None:
                                    sl_orders.append((sell_sym, eff_safe, f"触发硬止损-无合格替补切入{eff_safe}"))
                                else:
                                    sl_orders.append((sell_sym, None, "触发硬止损-替补切换(转现金)"))
                            elif eff_safe is not None:
                                sl_orders.append((sell_sym, eff_safe, f"触发硬止损-无候选切入{eff_safe}"))
                            else:
                                sl_orders.append((sell_sym, None, "触发硬止损-替补切换(无候选转现金)"))
                    pending_action = ("stop_loss", sl_orders, signal_date)

    aligned_dates = dates[warmup:]
    equity_series = pd.Series(equity_values, index=aligned_dates, name="Rotation")
    holdings_series = pd.Series(holding_values, index=aligned_dates, name="Holding")

    aligned_close = close_df.iloc[warmup:]
    single_equities: dict[str, pd.Series] = {}
    for sym in attack_symbols:
        start_px = float(aligned_close[sym].iloc[0])
        single_equities[sym] = (aligned_close[sym] / start_px) * float(cash)

    equal_weight_equity = sum(single_equities.values()) / float(len(attack_symbols))
    equal_weight_equity.name = "EqualWeight"

    rot_metrics = compute_equity_metrics(equity_series, trades=len(trade_logs))
    ew_metrics = compute_equity_metrics(equal_weight_equity, trades=len(attack_symbols))

    cash_ratio_pct = float(pd.Series(cash_fraction_values).mean() * 100.0)
    defensive_ratio_pct = float(pd.Series(defensive_fraction_values).mean() * 100.0)
    segments = build_holding_segments(aligned_dates, holdings_series, equity_series)

    return {
        "symbols": attack_symbols,
        "safe_haven_symbol": eff_safe,
        "weighting_method": weighting_method,
        "vol_window": int(vol_window),
        "top_k": top_k_int,
        "warmup": warmup,
        "aligned_dates": aligned_dates,
        "equity": equity_series,
        "equal_weight_equity": equal_weight_equity,
        "single_equities": single_equities,
        "holdings": holdings_series,
        "holding_segments": segments,
        "trades": trade_logs,
        "metrics": {
            "Return [%]": rot_metrics["Return [%]"],
            "Buy & Hold (1/N) [%]": ew_metrics["Return [%]"],
            "Max. Drawdown [%]": rot_metrics["Max. Drawdown [%]"],
            "Sharpe Ratio": rot_metrics["Sharpe Ratio"],
            "# Trades": len(trade_logs),
            "止损触发次数": stop_loss_count,
            "空仓占比 [%]": cash_ratio_pct,
            "防守/避险占比 [%]": defensive_ratio_pct,
            "累计手续费 [$]": round(total_commission, 2),
            "Equity Final [$]": rot_metrics["Equity Final [$]"],
        },
        "equal_weight_metrics": ew_metrics,
        "open_df": open_df,
        "close_df": close_df,
    }


def run_rotation_experiment_1(
    price_map: dict[str, pd.DataFrame],
    symbols: list[str] | None = None,
    lookback: int = 20,
    rebalance_days: int = 20,
    use_cash_filter: bool = True,
    switch_buffer: float = 0.0,
    stop_loss: Optional[float] = 0.05,
    commission: float = 0.001,
    cash: float = 100_000.0,
    safe_haven_symbol: Optional[str] = None,
    weighting_method: WeightingMethod = "equal",
    vol_window: int = 20,
) -> dict[str, Any]:
    """实验 1：Top-1 vs Top-2（无止损 / 方案 A / 方案 B）vs 等权持有同台对比。"""
    sl_val = 0.05 if (stop_loss is None or stop_loss <= 0) else float(stop_loss)
    sl_pct_str = f"{sl_val * 100:.0f}%"

    eff_safe = _normalize_safe_haven(safe_haven_symbol)
    raw_attack = list(symbols or [s for s in price_map.keys() if s != eff_safe])
    k_configs: list[tuple[int, str]] = [(1, "Top-1")]
    _, close_df = align_multi_etf_data(price_map, symbols=raw_attack, safe_haven_symbol=eff_safe)
    attack_cols = [s for s in close_df.columns if s != eff_safe]
    if len(attack_cols) >= 2:
        k_configs.append((2, "Top-2"))

    rows: list[dict[str, object]] = []
    curves: dict[str, pd.Series] = {}

    for k_val, k_tag in k_configs:
        res_no_sl = run_rotation_backtest(
            price_map=price_map,
            symbols=attack_cols,
            lookback=lookback,
            rebalance_days=rebalance_days,
            top_k=k_val,
            use_cash_filter=use_cash_filter,
            switch_buffer=switch_buffer,
            stop_loss=None,
            stop_loss_action="hold_cash",
            commission=commission,
            cash=cash,
            safe_haven_symbol=eff_safe,
            weighting_method=weighting_method,
            vol_window=vol_window,
        )
        res_a = run_rotation_backtest(
            price_map=price_map,
            symbols=attack_cols,
            lookback=lookback,
            rebalance_days=rebalance_days,
            top_k=k_val,
            use_cash_filter=use_cash_filter,
            switch_buffer=switch_buffer,
            stop_loss=sl_val,
            stop_loss_action="hold_cash",
            commission=commission,
            cash=cash,
            safe_haven_symbol=eff_safe,
            weighting_method=weighting_method,
            vol_window=vol_window,
        )
        res_b = run_rotation_backtest(
            price_map=price_map,
            symbols=attack_cols,
            lookback=lookback,
            rebalance_days=rebalance_days,
            top_k=k_val,
            use_cash_filter=use_cash_filter,
            switch_buffer=switch_buffer,
            stop_loss=sl_val,
            stop_loss_action="substitute_next",
            commission=commission,
            cash=cash,
            safe_haven_symbol=eff_safe,
            weighting_method=weighting_method,
            vol_window=vol_window,
        )

        curves[f"{k_tag}_no_sl"] = res_no_sl["equity"]
        curves[f"{k_tag}_a"] = res_a["equity"]
        curves[f"{k_tag}_b"] = res_b["equity"]

        for label, r in [
            (f"{k_tag} 轮动（无硬止损）", res_no_sl),
            (f"{k_tag} + {sl_pct_str} 止损（方案 A 原地冷静）", res_a),
            (f"{k_tag} + {sl_pct_str} 止损（方案 B 立刻替补）", res_b),
        ]:
            rows.append(
                {
                    "方案": label,
                    "Return [%]": r["metrics"]["Return [%]"],
                    "Max. Drawdown [%]": r["metrics"]["Max. Drawdown [%]"],
                    "Sharpe Ratio": r["metrics"]["Sharpe Ratio"],
                    "# Trades": r["metrics"]["# Trades"],
                    "止损触发次数": r["metrics"]["止损触发次数"],
                    "空仓占比 [%]": r["metrics"]["防守/避险占比 [%]"],
                }
            )

    ew_m = res_a["equal_weight_metrics"]
    rows.append(
        {
            "方案": "等权持有基准（1/N 躺平）",
            "Return [%]": ew_m["Return [%]"],
            "Max. Drawdown [%]": ew_m["Max. Drawdown [%]"],
            "Sharpe Ratio": ew_m["Sharpe Ratio"],
            "# Trades": len(attack_cols),
            "止损触发次数": 0,
            "空仓占比 [%]": 0.0,
        }
    )

    return {
        "df": pd.DataFrame(rows),
        "no_sl_equity": curves.get("Top-1_no_sl"),
        "scheme_a_equity": curves.get("Top-1_a"),
        "scheme_b_equity": curves.get("Top-1_b"),
        "top2_no_sl_equity": curves.get("Top-2_no_sl"),
        "top2_scheme_a_equity": curves.get("Top-2_a"),
        "top2_scheme_b_equity": curves.get("Top-2_b"),
    }


def run_rotation_experiment_2(
    price_map: dict[str, pd.DataFrame],
    symbols: list[str] | None = None,
    lookback: int = 20,
    top_k: int = 1,
    use_cash_filter: bool = True,
    stop_loss: Optional[float] = 0.05,
    stop_loss_action: StopLossAction = "hold_cash",
    commission: float = 0.001,
    cash: float = 100_000.0,
    rebalance_choices: Iterable[int] = (5, 20),
    buffer_choices: Iterable[float] = (0.0, 0.02),
    safe_haven_symbol: Optional[str] = None,
    weighting_method: WeightingMethod = "equal",
    vol_window: int = 20,
) -> pd.DataFrame:
    """实验 2：调仓周期（5日周频 vs 20日月频）与防抖阈值（0% vs 2%）敏感性。"""
    rows: list[dict[str, object]] = []
    for reb_days in rebalance_choices:
        for buf in buffer_choices:
            res = run_rotation_backtest(
                price_map=price_map,
                symbols=symbols,
                lookback=lookback,
                rebalance_days=reb_days,
                top_k=top_k,
                use_cash_filter=use_cash_filter,
                switch_buffer=buf,
                stop_loss=stop_loss,
                stop_loss_action=stop_loss_action,
                commission=commission,
                cash=cash,
                safe_haven_symbol=safe_haven_symbol,
                weighting_method=weighting_method,
                vol_window=vol_window,
            )
            m = res["metrics"]
            rows.append(
                {
                    "调仓周期": f"{reb_days} 日",
                    "防抖阈值": f"{buf * 100:.1f}%",
                    "Return [%]": m["Return [%]"],
                    "Max. Drawdown [%]": m["Max. Drawdown [%]"],
                    "Sharpe Ratio": m["Sharpe Ratio"],
                    "# Trades": m["# Trades"],
                    "累计手续费 [$]": m["累计手续费 [$]"],
                }
            )
    return pd.DataFrame(rows)


@dataclass
class RotationOOSResult:
    """轮动实验 3 样本内外闭卷考结果。"""

    train_start: str
    train_end: str
    test_start: str
    test_end: str
    train_rows: int
    test_rows: int
    best_lookback: int
    best_rebalance_days: int
    in_sample_best_return: float
    oos_best_return: float
    oos_default_return: float
    oos_ew_return: float
    summary_df: pd.DataFrame
    grid_results_df: pd.DataFrame


def run_rotation_experiment_3_oos(
    price_map: dict[str, pd.DataFrame],
    symbols: list[str] | None = None,
    top_k: int = 1,
    use_cash_filter: bool = True,
    switch_buffer: float = 0.0,
    stop_loss: Optional[float] = 0.05,
    stop_loss_action: StopLossAction = "hold_cash",
    commission: float = 0.001,
    cash: float = 100_000.0,
    train_ratio: float = 0.6,
    lookback_grid: Iterable[int] = (10, 20, 30, 60),
    rebalance_grid: Iterable[int] = (5, 10, 20),
    safe_haven_symbol: Optional[str] = None,
    weighting_method: WeightingMethod = "equal",
    vol_window: int = 20,
) -> RotationOOSResult:
    """实验 3：前 60% 训练集寻优 + 后 40% 测试集闭卷检验。"""
    eff_safe = _normalize_safe_haven(safe_haven_symbol)
    raw_attack = list(symbols or [s for s in price_map.keys() if s != eff_safe])
    open_df, close_df = align_multi_etf_data(price_map, symbols=raw_attack, safe_haven_symbol=eff_safe)
    attack_symbols = [s for s in close_df.columns if s != eff_safe]
    all_cols = list(close_df.columns)

    train_close, test_close = split_train_test(close_df, train_ratio=train_ratio)
    train_open = open_df.loc[train_close.index]
    test_open = open_df.loc[test_close.index]

    def _slice_price_map(o_df: pd.DataFrame, c_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
        return {
            sym: pd.DataFrame({"Open": o_df[sym], "Close": c_df[sym]}, index=c_df.index)
            for sym in all_cols
        }

    train_map = _slice_price_map(train_open, train_close)
    test_map = _slice_price_map(test_open, test_close)

    min_req = int(vol_window) if weighting_method == "inv_vol" else 0
    candidates = [
        (lb, rb)
        for lb in lookback_grid
        for rb in rebalance_grid
        if max(lb, min_req) + 3 < len(train_close)
    ]
    if not candidates:
        raise ValueError("训练集长度不足以覆盖轮动网格参数组合。")

    grid_rows: list[dict[str, object]] = []
    best_pair: Optional[tuple[int, int]] = None
    best_res: Optional[dict[str, Any]] = None
    best_ret = float("-inf")

    for lb, rb in candidates:
        res = run_rotation_backtest(
            price_map=train_map,
            symbols=attack_symbols,
            lookback=lb,
            rebalance_days=rb,
            top_k=top_k,
            use_cash_filter=use_cash_filter,
            switch_buffer=switch_buffer,
            stop_loss=stop_loss,
            stop_loss_action=stop_loss_action,
            commission=commission,
            cash=cash,
            safe_haven_symbol=eff_safe,
            weighting_method=weighting_method,
            vol_window=vol_window,
        )
        ret = float(res["metrics"]["Return [%]"])
        grid_rows.append(
            {
                "lookback": lb,
                "rebalance_days": rb,
                "Return [%]": ret,
                "Max. Drawdown [%]": res["metrics"]["Max. Drawdown [%]"],
                "Sharpe Ratio": res["metrics"]["Sharpe Ratio"],
                "# Trades": res["metrics"]["# Trades"],
            }
        )
        if ret > best_ret:
            best_ret = ret
            best_pair = (lb, rb)
            best_res = res

    assert best_pair is not None and best_res is not None
    best_lb, best_rb = best_pair
    grid_df = pd.DataFrame(grid_rows).sort_values("Return [%]", ascending=False).reset_index(drop=True)

    oos_best_res = run_rotation_backtest(
        price_map=test_map,
        symbols=attack_symbols,
        lookback=best_lb,
        rebalance_days=best_rb,
        top_k=top_k,
        use_cash_filter=use_cash_filter,
        switch_buffer=switch_buffer,
        stop_loss=stop_loss,
        stop_loss_action=stop_loss_action,
        commission=commission,
        cash=cash,
        safe_haven_symbol=eff_safe,
        weighting_method=weighting_method,
        vol_window=vol_window,
    )
    oos_default_res = run_rotation_backtest(
        price_map=test_map,
        symbols=attack_symbols,
        lookback=20,
        rebalance_days=20,
        top_k=top_k,
        use_cash_filter=use_cash_filter,
        switch_buffer=switch_buffer,
        stop_loss=stop_loss,
        stop_loss_action=stop_loss_action,
        commission=commission,
        cash=cash,
        safe_haven_symbol=eff_safe,
        weighting_method=weighting_method,
        vol_window=vol_window,
    )

    ew_oos = oos_best_res["equal_weight_metrics"]
    summary_rows = [
        {
            "样本区间": "训练集 (前60% In-Sample)",
            "参数方案": f"网格最优 (lb={best_lb}, rb={best_rb}, top_k={top_k})",
            "Return [%]": best_res["metrics"]["Return [%]"],
            "Max. Drawdown [%]": best_res["metrics"]["Max. Drawdown [%]"],
            "Sharpe Ratio": best_res["metrics"]["Sharpe Ratio"],
            "# Trades": best_res["metrics"]["# Trades"],
        },
        {
            "样本区间": "测试集 (后40% Out-of-Sample)",
            "参数方案": f"锁定训练集最优 (lb={best_lb}, rb={best_rb}, top_k={top_k})",
            "Return [%]": oos_best_res["metrics"]["Return [%]"],
            "Max. Drawdown [%]": oos_best_res["metrics"]["Max. Drawdown [%]"],
            "Sharpe Ratio": oos_best_res["metrics"]["Sharpe Ratio"],
            "# Trades": oos_best_res["metrics"]["# Trades"],
        },
        {
            "样本区间": "测试集 (后40% Out-of-Sample)",
            "参数方案": f"默认参数 (lb=20, rb=20, top_k={top_k})",
            "Return [%]": oos_default_res["metrics"]["Return [%]"],
            "Max. Drawdown [%]": oos_default_res["metrics"]["Max. Drawdown [%]"],
            "Sharpe Ratio": oos_default_res["metrics"]["Sharpe Ratio"],
            "# Trades": oos_default_res["metrics"]["# Trades"],
        },
        {
            "样本区间": "测试集 (后40% Out-of-Sample)",
            "参数方案": "等权持有基准 (1/N 躺平)",
            "Return [%]": ew_oos["Return [%]"],
            "Max. Drawdown [%]": ew_oos["Max. Drawdown [%]"],
            "Sharpe Ratio": ew_oos["Sharpe Ratio"],
            "# Trades": len(attack_symbols),
        },
    ]

    return RotationOOSResult(
        train_start=train_close.index.min().strftime("%Y-%m-%d"),
        train_end=train_close.index.max().strftime("%Y-%m-%d"),
        test_start=test_close.index.min().strftime("%Y-%m-%d"),
        test_end=test_close.index.max().strftime("%Y-%m-%d"),
        train_rows=len(train_close),
        test_rows=len(test_close),
        best_lookback=best_lb,
        best_rebalance_days=best_rb,
        in_sample_best_return=float(best_res["metrics"]["Return [%]"]),
        oos_best_return=float(oos_best_res["metrics"]["Return [%]"]),
        oos_default_return=float(oos_default_res["metrics"]["Return [%]"]),
        oos_ew_return=float(ew_oos["Return [%]"]),
        summary_df=pd.DataFrame(summary_rows),
        grid_results_df=grid_df,
    )


def run_rotation_experiment_4_defense(
    price_map: dict[str, pd.DataFrame],
    symbols: list[str] | None = None,
    safe_haven_symbol: Optional[str] = DEFAULT_SAFE_HAVEN_SYMBOL,
    lookback: int = 20,
    rebalance_days: int = 20,
    vol_window: int = 20,
    top_k: int = 2,
    use_cash_filter: bool = True,
    switch_buffer: float = 0.0,
    stop_loss: Optional[float] = 0.05,
    stop_loss_action: StopLossAction = "hold_cash",
    commission: float = 0.001,
    cash: float = 100_000.0,
    train_ratio: float = 0.6,
    data_dir: str | Path = "data",
    demo: bool = False,
) -> dict[str, Any]:
    """实验 4：防守型国债 ETF 避险与波动率倒数加权（inv_vol）消融对照实验。"""
    haven_sym = _normalize_safe_haven(safe_haven_symbol) or DEFAULT_SAFE_HAVEN_SYMBOL
    base_symbols = [s for s in (symbols or DEFAULT_ROTATION_SYMBOLS) if s != haven_sym]
    if len(base_symbols) < 2:
        base_symbols = list(DEFAULT_ROTATION_SYMBOLS)
    eff_top_k = min(int(top_k), len(base_symbols))

    exp_price_map = dict(price_map)
    if haven_sym not in exp_price_map:
        if demo:
            exp_price_map[haven_sym] = _generate_demo_bond_ohlcv(periods=1250, seed=777, start_date="2020-01-02")
        else:
            haven_df, _, _ = load_etf_data(
                symbol=haven_sym,
                source=infer_symbol_source(haven_sym),
                data_dir=data_dir,
                demo=False,
            )
            exp_price_map[haven_sym] = haven_df

    # 全部 5 组消融实验使用严格对齐后的同一交集日期与统一起跑点（max(lookback, vol_window)）
    open_df, close_df = align_multi_etf_data(
        exp_price_map,
        symbols=base_symbols,
        safe_haven_symbol=haven_sym,
    )
    all_cols = list(close_df.columns)
    target_warmup = max(int(lookback), int(vol_window))
    eq_trim = max(0, target_warmup - int(lookback))

    def _build_aligned_map(o_df: pd.DataFrame, c_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
        return {
            sym: pd.DataFrame({"Open": o_df[sym], "Close": c_df[sym]}, index=c_df.index)
            for sym in all_cols
        }

    full_map_iv = _build_aligned_map(open_df, close_df)
    full_map_eq = _build_aligned_map(open_df.iloc[eq_trim:], close_df.iloc[eq_trim:])

    _, test_close = split_train_test(close_df, train_ratio=train_ratio)
    test_open = open_df.loc[test_close.index]
    test_map_iv = _build_aligned_map(test_open, test_close)
    test_map_eq = _build_aligned_map(test_open.iloc[eq_trim:], test_close.iloc[eq_trim:])

    variants: list[tuple[str, str, Optional[str], WeightingMethod]] = [
        ("eq_cash", f"Top-{eff_top_k} + 等权 + 现金避险", None, "equal"),
        ("eq_haven", f"Top-{eff_top_k} + 等权 + {haven_sym} 国债避险", haven_sym, "equal"),
        ("iv_cash", f"Top-{eff_top_k} + 波动率倒数 + 现金避险", None, "inv_vol"),
        ("iv_haven", f"Top-{eff_top_k} + 波动率倒数 + {haven_sym} 国债避险", haven_sym, "inv_vol"),
    ]

    full_results: dict[str, dict[str, Any]] = {}
    oos_results: dict[str, dict[str, Any]] = {}
    for key, _, sh_sym, w_method in variants:
        f_map = full_map_iv if w_method == "inv_vol" else full_map_eq
        t_map = test_map_iv if w_method == "inv_vol" else test_map_eq
        full_results[key] = run_rotation_backtest(
            price_map=f_map,
            symbols=base_symbols,
            lookback=lookback,
            rebalance_days=rebalance_days,
            top_k=eff_top_k,
            use_cash_filter=use_cash_filter,
            switch_buffer=switch_buffer,
            stop_loss=stop_loss,
            stop_loss_action=stop_loss_action,
            commission=commission,
            cash=cash,
            safe_haven_symbol=sh_sym,
            weighting_method=w_method,
            vol_window=vol_window,
        )
        oos_results[key] = run_rotation_backtest(
            price_map=t_map,
            symbols=base_symbols,
            lookback=lookback,
            rebalance_days=rebalance_days,
            top_k=eff_top_k,
            use_cash_filter=use_cash_filter,
            switch_buffer=switch_buffer,
            stop_loss=stop_loss,
            stop_loss_action=stop_loss_action,
            commission=commission,
            cash=cash,
            safe_haven_symbol=sh_sym,
            weighting_method=w_method,
            vol_window=vol_window,
        )

    ew_full = full_results["eq_cash"]["equal_weight_metrics"]
    ew_oos = oos_results["eq_cash"]["equal_weight_metrics"]

    rows: list[dict[str, object]] = [
        {
            "方案": "等权持有基准（1/N 躺平）",
            "Return [%]": ew_full["Return [%]"],
            "Max. Drawdown [%]": ew_full["Max. Drawdown [%]"],
            "Sharpe Ratio": ew_full["Sharpe Ratio"],
            "# Trades": len(base_symbols),
            "防守/避险占比 [%]": 0.0,
            "OOS 收益 (后40%) [%]": ew_oos["Return [%]"],
            "OOS 回撤 [%]": ew_oos["Max. Drawdown [%]"],
            "OOS 夏普": ew_oos["Sharpe Ratio"],
        }
    ]
    for key, label, _, _ in variants:
        fm = full_results[key]["metrics"]
        om = oos_results[key]["metrics"]
        rows.append(
            {
                "方案": label,
                "Return [%]": fm["Return [%]"],
                "Max. Drawdown [%]": fm["Max. Drawdown [%]"],
                "Sharpe Ratio": fm["Sharpe Ratio"],
                "# Trades": fm["# Trades"],
                "防守/避险占比 [%]": round(float(fm["防守/避险占比 [%]"]), 2),
                "OOS 收益 (后40%) [%]": om["Return [%]"],
                "OOS 回撤 [%]": om["Max. Drawdown [%]"],
                "OOS 夏普": om["Sharpe Ratio"],
            }
        )

    ref_res = full_results["iv_haven"]
    return {
        "df": pd.DataFrame(rows),
        "safe_haven_symbol": haven_sym,
        "dates": ref_res["aligned_dates"],
        "ew_equity": ref_res["equal_weight_equity"],
        "eq_cash_equity": full_results["eq_cash"]["equity"],
        "eq_haven_equity": full_results["eq_haven"]["equity"],
        "iv_cash_equity": full_results["iv_cash"]["equity"],
        "iv_haven_equity": full_results["iv_haven"]["equity"],
        "oos_start": oos_results["iv_haven"]["aligned_dates"].min().strftime("%Y-%m-%d"),
        "oos_end": oos_results["iv_haven"]["aligned_dates"].max().strftime("%Y-%m-%d"),
    }
