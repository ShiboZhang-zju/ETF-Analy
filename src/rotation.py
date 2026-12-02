"""多 ETF 双重动量轮动引擎（支持内层硬止损与止损后原地冷静 / 立刻替补对比）。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Literal, Optional

import numpy as np
import pandas as pd

from src.data_loader import generate_demo_ohlcv, load_etf_data
from src.experiments import split_train_test
from src.strategies import compute_equity_metrics

StopLossAction = Literal["hold_cash", "substitute_next"]

DEFAULT_ROTATION_SYMBOLS = ["510300", "518880", "513100"]


def infer_symbol_source(symbol: str, source: str = "auto") -> str:
    """根据代码自动推断或校验数据源。"""
    clean = source.strip().lower()
    if clean in {"yfinance", "akshare"}:
        return clean
    sym = symbol.strip()
    return "akshare" if sym.isdigit() else "yfinance"


def load_rotation_universe(
    symbols: list[str] | None = None,
    source: str = "auto",
    period: str = "5y",
    start: Optional[str] = None,
    end: Optional[str] = None,
    refresh: bool = False,
    data_dir: str | Path = "data",
    demo: bool = False,
) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, Any]]]:
    """加载多只 ETF 日线行情并返回 (OHLCV 字典, 加载元信息字典)。"""
    clean_symbols = []
    for s in (symbols or DEFAULT_ROTATION_SYMBOLS):
        sym = s.strip()
        if sym and sym not in clean_symbols:
            clean_symbols.append(sym)
    if len(clean_symbols) < 2:
        raise ValueError("多标的轮动至少需要 2 只 ETF。")

    price_map: dict[str, pd.DataFrame] = {}
    meta_map: dict[str, dict[str, Any]] = {}

    for idx, sym in enumerate(clean_symbols):
        if demo:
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
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """对多只 ETF 取共同交易日交集（inner join），返回对齐后的 (open_df, close_df)。"""
    target_symbols = list(symbols or price_map.keys())
    if len(target_symbols) < 2:
        raise ValueError("多标的轮动至少需要 2 只 ETF。")

    open_frames = {}
    close_frames = {}
    for sym in target_symbols:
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
    """将每日持仓序列聚合为连续持仓色块区间（含区间收益）。"""
    if holdings.empty or len(dates) != len(holdings):
        return []

    segments: list[dict[str, Any]] = []
    start_idx = 0
    cur_sym = str(holdings.iloc[0])

    for idx in range(1, len(holdings) + 1):
        is_end = idx == len(holdings) or str(holdings.iloc[idx]) != cur_sym
        if is_end:
            end_idx = idx - 1
            base_eq = float(equity.iloc[start_idx - 1]) if start_idx > 0 else float(equity.iloc[start_idx])
            end_eq = float(equity.iloc[end_idx])
            seg_ret = ((end_eq / base_eq) - 1.0) * 100.0 if base_eq > 0 else 0.0
            segments.append(
                {
                    "symbol": cur_sym,
                    "start_date": dates[start_idx].strftime("%Y-%m-%d"),
                    "end_date": dates[end_idx].strftime("%Y-%m-%d"),
                    "days": int(end_idx - start_idx + 1),
                    "return_pct": round(seg_ret, 2),
                }
            )
            if idx < len(holdings):
                start_idx = idx
                cur_sym = str(holdings.iloc[idx])

    return segments


def run_rotation_backtest(
    price_map: dict[str, pd.DataFrame],
    symbols: list[str] | None = None,
    lookback: int = 20,
    rebalance_days: int = 20,
    use_cash_filter: bool = True,
    switch_buffer: float = 0.0,
    stop_loss: Optional[float] = 0.05,
    stop_loss_action: StopLossAction = "hold_cash",
    commission: float = 0.001,
    cash: float = 100_000.0,
) -> dict[str, Any]:
    """逐日推进运行多 ETF 双重动量轮动（严格 T 日收盘决策，T+1 日开盘成交）。"""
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
    if commission < 0:
        raise ValueError("单边手续费 commission 不能为负数。")
    if cash <= 0:
        raise ValueError("初始资金 cash 必须大于 0。")

    open_df, close_df = align_multi_etf_data(price_map, symbols=symbols)
    target_symbols = list(close_df.columns)
    n_bars = len(close_df)
    warmup = int(lookback)
    if n_bars <= warmup + 2:
        raise ValueError(f"共同交易日数量 ({n_bars}) 不足以覆盖动量窗口 lookback ({warmup})。")

    eff_stop_loss = None if stop_loss is None or stop_loss == 0 else float(stop_loss)
    dates = close_df.index

    # 预计算全部日频动量得分（严格只用到 t 和 t - lookback 收盘价）
    momentum_df = close_df / close_df.shift(lookback) - 1.0

    current_holding = "CASH"
    cash_balance = float(cash)
    shares = 0.0
    entry_price = 0.0
    stopped_out_set: set[str] = set()

    pending_order: Optional[tuple[str, str, str]] = None  # (target_symbol, reason, signal_date)
    stop_loss_count = 0
    total_commission = 0.0

    equity_values: list[float] = []
    holding_values: list[str] = []
    trade_logs: list[dict[str, Any]] = []

    open_arr = {sym: open_df[sym].to_numpy(dtype=float) for sym in target_symbols}
    close_arr = {sym: close_df[sym].to_numpy(dtype=float) for sym in target_symbols}
    mom_arr = {sym: momentum_df[sym].to_numpy(dtype=float) for sym in target_symbols}

    for t in range(warmup, n_bars):
        exec_date = dates[t].strftime("%Y-%m-%d")

        # 1) T 日开盘执行前一日（T-1 收盘）发出的调仓指令
        if pending_order is not None:
            target_sym, reason, signal_date = pending_order
            pending_order = None

            if target_sym != current_holding:
                old_sym = current_holding
                fee_paid = 0.0
                sell_price = None
                buy_price = None

                if old_sym != "CASH":
                    sell_price = open_arr[old_sym][t]
                    sell_gross = shares * sell_price
                    sell_fee = sell_gross * commission
                    cash_balance += sell_gross - sell_fee
                    fee_paid += sell_fee
                    shares = 0.0
                    entry_price = 0.0
                    current_holding = "CASH"

                if target_sym != "CASH":
                    buy_price = open_arr[target_sym][t]
                    buy_gross = cash_balance / (1.0 + commission)
                    buy_fee = cash_balance - buy_gross
                    shares = buy_gross / buy_price
                    cash_balance = 0.0
                    entry_price = buy_price
                    fee_paid += buy_fee
                    current_holding = target_sym

                total_commission += fee_paid
                # 记录执行后的开盘估值净值
                eq_after_exec = (
                    cash_balance
                    if current_holding == "CASH"
                    else shares * open_arr[current_holding][t]
                )
                if old_sym == "CASH" and target_sym != "CASH":
                    action = "买入建仓"
                elif old_sym != "CASH" and target_sym == "CASH":
                    action = "清仓避险" if "止损" not in reason else "止损平仓"
                else:
                    action = "止损替补" if "止损" in reason else "轮动换仓"

                trade_logs.append(
                    {
                        "signal_date": signal_date,
                        "date": exec_date,
                        "action": action,
                        "from_symbol": old_sym,
                        "to_symbol": current_holding,
                        "reason": reason,
                        "sell_price": round(float(sell_price), 4) if sell_price is not None else None,
                        "buy_price": round(float(buy_price), 4) if buy_price is not None else None,
                        "fee": round(float(fee_paid), 2),
                        "equity_after": round(float(eq_after_exec), 2),
                    }
                )

        # 2) T 日收盘估值
        day_equity = (
            cash_balance
            if current_holding == "CASH"
            else shares * close_arr[current_holding][t]
        )
        equity_values.append(day_equity)
        holding_values.append(current_holding)

        if t >= n_bars - 1:
            break

        # 3) T 日收盘后决策（仅使用 <= t 的收盘数据，在 t+1 开盘成交）
        signal_date = exec_date
        is_rebalance_day = (t - warmup) % rebalance_days == 0
        scores = {sym: float(mom_arr[sym][t]) for sym in target_symbols}

        if is_rebalance_day:
            # 到达定期调仓日，解除上一周期的止损冷却限制并重新排座次
            stopped_out_set.clear()
            best_sym = max(target_symbols, key=lambda s: scores[s])
            best_score = scores[best_sym]

            if use_cash_filter and best_score <= 0.0:
                if current_holding != "CASH":
                    pending_order = ("CASH", "绝对动量避险", signal_date)
            else:
                if current_holding == "CASH":
                    pending_order = (best_sym, "定期调仓", signal_date)
                elif best_sym != current_holding:
                    cur_score = scores[current_holding]
                    if best_score > cur_score + float(switch_buffer):
                        pending_order = (best_sym, "定期调仓", signal_date)
        else:
            # 非定期调仓日：检查内层硬止损
            if current_holding != "CASH" and eff_stop_loss is not None:
                unrealized_pl = close_arr[current_holding][t] / entry_price - 1.0
                if unrealized_pl <= -eff_stop_loss:
                    stop_loss_count += 1
                    stopped_out_set.add(current_holding)

                    if stop_loss_action == "hold_cash":
                        pending_order = ("CASH", "触发硬止损-原地冷静", signal_date)
                    else:
                        remaining = [s for s in target_symbols if s not in stopped_out_set]
                        if remaining:
                            sub_sym = max(remaining, key=lambda s: scores[s])
                            sub_score = scores[sub_sym]
                            if (not use_cash_filter) or (sub_score > 0.0):
                                pending_order = (sub_sym, "触发硬止损-替补切换", signal_date)
                            else:
                                pending_order = ("CASH", "触发硬止损-替补切换(转现金)", signal_date)
                        else:
                            pending_order = ("CASH", "触发硬止损-替补切换(无候选转现金)", signal_date)

    aligned_dates = dates[warmup:]
    equity_series = pd.Series(equity_values, index=aligned_dates, name="Rotation")
    holdings_series = pd.Series(holding_values, index=aligned_dates, name="Holding")

    # 构造对齐起点的单只 ETF 归一化曲线与 1/N 等权买入持有基准
    aligned_close = close_df.iloc[warmup:]
    single_equities: dict[str, pd.Series] = {}
    for sym in target_symbols:
        start_px = float(aligned_close[sym].iloc[0])
        single_equities[sym] = (aligned_close[sym] / start_px) * float(cash)

    equal_weight_equity = sum(single_equities.values()) / float(len(target_symbols))
    equal_weight_equity.name = "EqualWeight"

    rot_metrics = compute_equity_metrics(equity_series, trades=len(trade_logs))
    ew_metrics = compute_equity_metrics(equal_weight_equity, trades=len(target_symbols))

    cash_ratio_pct = float((holdings_series == "CASH").mean() * 100.0)
    segments = build_holding_segments(aligned_dates, holdings_series, equity_series)

    return {
        "symbols": target_symbols,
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
) -> dict[str, Any]:
    """实验 1：无硬止损 vs 方案 A（原地冷静）vs 方案 B（立刻替补）vs 等权持有对比。"""
    sl_val = 0.05 if (stop_loss is None or stop_loss <= 0) else float(stop_loss)
    sl_pct_str = f"{sl_val * 100:.0f}%"

    res_no_sl = run_rotation_backtest(
        price_map=price_map,
        symbols=symbols,
        lookback=lookback,
        rebalance_days=rebalance_days,
        use_cash_filter=use_cash_filter,
        switch_buffer=switch_buffer,
        stop_loss=None,
        stop_loss_action="hold_cash",
        commission=commission,
        cash=cash,
    )
    res_a = run_rotation_backtest(
        price_map=price_map,
        symbols=symbols,
        lookback=lookback,
        rebalance_days=rebalance_days,
        use_cash_filter=use_cash_filter,
        switch_buffer=switch_buffer,
        stop_loss=sl_val,
        stop_loss_action="hold_cash",
        commission=commission,
        cash=cash,
    )
    res_b = run_rotation_backtest(
        price_map=price_map,
        symbols=symbols,
        lookback=lookback,
        rebalance_days=rebalance_days,
        use_cash_filter=use_cash_filter,
        switch_buffer=switch_buffer,
        stop_loss=sl_val,
        stop_loss_action="substitute_next",
        commission=commission,
        cash=cash,
    )

    ew_m = res_a["equal_weight_metrics"]
    rows = [
        {
            "方案": "纯轮动（无硬止损）",
            "Return [%]": res_no_sl["metrics"]["Return [%]"],
            "Max. Drawdown [%]": res_no_sl["metrics"]["Max. Drawdown [%]"],
            "Sharpe Ratio": res_no_sl["metrics"]["Sharpe Ratio"],
            "# Trades": res_no_sl["metrics"]["# Trades"],
            "止损触发次数": res_no_sl["metrics"]["止损触发次数"],
            "空仓占比 [%]": res_no_sl["metrics"]["空仓占比 [%]"],
        },
        {
            "方案": f"轮动 + {sl_pct_str} 止损 + 方案 A（原地冷静）",
            "Return [%]": res_a["metrics"]["Return [%]"],
            "Max. Drawdown [%]": res_a["metrics"]["Max. Drawdown [%]"],
            "Sharpe Ratio": res_a["metrics"]["Sharpe Ratio"],
            "# Trades": res_a["metrics"]["# Trades"],
            "止损触发次数": res_a["metrics"]["止损触发次数"],
            "空仓占比 [%]": res_a["metrics"]["空仓占比 [%]"],
        },
        {
            "方案": f"轮动 + {sl_pct_str} 止损 + 方案 B（立刻替补）",
            "Return [%]": res_b["metrics"]["Return [%]"],
            "Max. Drawdown [%]": res_b["metrics"]["Max. Drawdown [%]"],
            "Sharpe Ratio": res_b["metrics"]["Sharpe Ratio"],
            "# Trades": res_b["metrics"]["# Trades"],
            "止损触发次数": res_b["metrics"]["止损触发次数"],
            "空仓占比 [%]": res_b["metrics"]["空仓占比 [%]"],
        },
        {
            "方案": "等权持有基准（1/N 躺平）",
            "Return [%]": ew_m["Return [%]"],
            "Max. Drawdown [%]": ew_m["Max. Drawdown [%]"],
            "Sharpe Ratio": ew_m["Sharpe Ratio"],
            "# Trades": len(res_a["symbols"]),
            "止损触发次数": 0,
            "空仓占比 [%]": 0.0,
        },
    ]

    return {
        "df": pd.DataFrame(rows),
        "no_sl_equity": res_no_sl["equity"],
        "scheme_a_equity": res_a["equity"],
        "scheme_b_equity": res_b["equity"],
    }


def run_rotation_experiment_2(
    price_map: dict[str, pd.DataFrame],
    symbols: list[str] | None = None,
    lookback: int = 20,
    use_cash_filter: bool = True,
    stop_loss: Optional[float] = 0.05,
    stop_loss_action: StopLossAction = "hold_cash",
    commission: float = 0.001,
    cash: float = 100_000.0,
    rebalance_choices: Iterable[int] = (5, 20),
    buffer_choices: Iterable[float] = (0.0, 0.02),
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
                use_cash_filter=use_cash_filter,
                switch_buffer=buf,
                stop_loss=stop_loss,
                stop_loss_action=stop_loss_action,
                commission=commission,
                cash=cash,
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
    use_cash_filter: bool = True,
    switch_buffer: float = 0.0,
    stop_loss: Optional[float] = 0.05,
    stop_loss_action: StopLossAction = "hold_cash",
    commission: float = 0.001,
    cash: float = 100_000.0,
    train_ratio: float = 0.6,
    lookback_grid: Iterable[int] = (10, 20, 30, 60),
    rebalance_grid: Iterable[int] = (5, 10, 20),
) -> RotationOOSResult:
    """实验 3：前 60% 训练集寻优 + 后 40% 测试集闭卷检验。"""
    open_df, close_df = align_multi_etf_data(price_map, symbols=symbols)
    target_symbols = list(close_df.columns)

    train_close, test_close = split_train_test(close_df, train_ratio=train_ratio)
    train_open = open_df.loc[train_close.index]
    test_open = open_df.loc[test_close.index]

    def _slice_price_map(o_df: pd.DataFrame, c_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
        return {
            sym: pd.DataFrame({"Open": o_df[sym], "Close": c_df[sym]}, index=c_df.index)
            for sym in target_symbols
        }

    train_map = _slice_price_map(train_open, train_close)
    test_map = _slice_price_map(test_open, test_close)

    candidates = [
        (lb, rb)
        for lb in lookback_grid
        for rb in rebalance_grid
        if lb + 3 < len(train_close)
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
            symbols=target_symbols,
            lookback=lb,
            rebalance_days=rb,
            use_cash_filter=use_cash_filter,
            switch_buffer=switch_buffer,
            stop_loss=stop_loss,
            stop_loss_action=stop_loss_action,
            commission=commission,
            cash=cash,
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
        symbols=target_symbols,
        lookback=best_lb,
        rebalance_days=best_rb,
        use_cash_filter=use_cash_filter,
        switch_buffer=switch_buffer,
        stop_loss=stop_loss,
        stop_loss_action=stop_loss_action,
        commission=commission,
        cash=cash,
    )
    oos_default_res = run_rotation_backtest(
        price_map=test_map,
        symbols=target_symbols,
        lookback=20,
        rebalance_days=20,
        use_cash_filter=use_cash_filter,
        switch_buffer=switch_buffer,
        stop_loss=stop_loss,
        stop_loss_action=stop_loss_action,
        commission=commission,
        cash=cash,
    )

    ew_oos = oos_best_res["equal_weight_metrics"]
    summary_rows = [
        {
            "样本区间": "训练集 (前60% In-Sample)",
            "参数方案": f"网格最优 (lb={best_lb}, rb={best_rb})",
            "Return [%]": best_res["metrics"]["Return [%]"],
            "Max. Drawdown [%]": best_res["metrics"]["Max. Drawdown [%]"],
            "Sharpe Ratio": best_res["metrics"]["Sharpe Ratio"],
            "# Trades": best_res["metrics"]["# Trades"],
        },
        {
            "样本区间": "测试集 (后40% Out-of-Sample)",
            "参数方案": f"锁定训练集最优 (lb={best_lb}, rb={best_rb})",
            "Return [%]": oos_best_res["metrics"]["Return [%]"],
            "Max. Drawdown [%]": oos_best_res["metrics"]["Max. Drawdown [%]"],
            "Sharpe Ratio": oos_best_res["metrics"]["Sharpe Ratio"],
            "# Trades": oos_best_res["metrics"]["# Trades"],
        },
        {
            "样本区间": "测试集 (后40% Out-of-Sample)",
            "参数方案": "默认参数 (lb=20, rb=20)",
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
            "# Trades": len(target_symbols),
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
