"""策略定义（双均线交叉、布林带均值回归、多策略组合 + 可选硬止损）与回测执行封装。"""

from __future__ import annotations

from typing import Any, Literal, Optional

import numpy as np
import pandas as pd
from backtesting import Backtest, Strategy
from backtesting.lib import crossover

StrategyType = Literal["sma_cross", "bollinger_mr", "hybrid_portfolio"]


def compute_sma(values, window: int) -> pd.Series:
    """计算简单移动平均线（仅使用当前及历史 K 线，无未来函数）。"""
    return pd.Series(values).rolling(int(window)).mean()


def compute_bollinger_bands(
    values,
    window: int = 20,
    num_std: float = 2.0,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """计算布林带上、中、下三条轨道（仅使用当前及历史 K 线）。"""
    series = pd.Series(values)
    mid = series.rolling(int(window)).mean()
    std = series.rolling(int(window)).std(ddof=0)
    upper = mid + float(num_std) * std
    lower = mid - float(num_std) * std
    return upper, mid, lower


def _bb_upper(values, window: int, num_std: float) -> pd.Series:
    upper, _, _ = compute_bollinger_bands(values, window=window, num_std=num_std)
    return upper


def _bb_lower(values, window: int, num_std: float) -> pd.Series:
    _, _, lower = compute_bollinger_bands(values, window=window, num_std=num_std)
    return lower


class SmaCrossStrategy(Strategy):
    """双均线交叉 + 可选硬止损策略。

    参数:
        fast_window: 短期均线周期，默认 20。
        slow_window: 长期均线周期，默认 60。
        stop_loss: 硬止损比例（例如 0.05 表示浮亏达到 5% 时触发平仓）；
                   设为 0 或 None 时关闭硬止损。
    """

    fast_window: int = 20
    slow_window: int = 60
    stop_loss: Optional[float] = 0.05

    def init(self) -> None:
        if self.fast_window <= 0 or self.slow_window <= 0:
            raise ValueError("均线周期 fast_window 与 slow_window 必须为正整数。")
        if self.fast_window >= self.slow_window:
            raise ValueError(
                f"短期均线周期 ({self.fast_window}) 必须严格小于长期均线周期 ({self.slow_window})。"
            )
        if self.stop_loss is not None and self.stop_loss < 0:
            raise ValueError("止损比例 stop_loss 不能为负数。")

        self.fast_sma = self.I(
            compute_sma, self.data.Close, self.fast_window, name=f"SMA({self.fast_window})"
        )
        self.slow_sma = self.I(
            compute_sma, self.data.Close, self.slow_window, name=f"SMA({self.slow_window})"
        )

    def next(self) -> None:
        # 严格只读取当前及历史索引，backtesting.py 默认次日开盘成交（trade_on_close=False）
        if self.position:
            if (
                self.stop_loss is not None
                and self.stop_loss > 0
                and self.position.pl_pct <= -float(self.stop_loss) * 100.0
            ):
                self.position.close()
                return

            if crossover(self.slow_sma, self.fast_sma):
                self.position.close()
        elif crossover(self.fast_sma, self.slow_sma):
            self.buy()


class BollingerMeanReversionStrategy(Strategy):
    """布林带均值回归 + 可选硬止损策略。

    参数:
        bb_window: 布林带中轨移动平均周期，默认 20。
        bb_std: 标准差倍数，默认 2.0。
        stop_loss: 硬止损比例（0 或 None 时关闭硬止损）。
    """

    bb_window: int = 20
    bb_std: float = 2.0
    stop_loss: Optional[float] = 0.05

    def init(self) -> None:
        if self.bb_window <= 1:
            raise ValueError("布林带周期 bb_window 必须大于 1。")
        if self.bb_std <= 0:
            raise ValueError("布林带标准差倍数 bb_std 必须大于 0。")
        if self.stop_loss is not None and self.stop_loss < 0:
            raise ValueError("止损比例 stop_loss 不能为负数。")

        self.mid = self.I(
            compute_sma,
            self.data.Close,
            self.bb_window,
            overlay=True,
            name=f"BB_Mid({self.bb_window})",
        )
        self.upper = self.I(
            _bb_upper,
            self.data.Close,
            self.bb_window,
            self.bb_std,
            overlay=True,
            name=f"BB_Upper({self.bb_window},{self.bb_std})",
        )
        self.lower = self.I(
            _bb_lower,
            self.data.Close,
            self.bb_window,
            self.bb_std,
            overlay=True,
            name=f"BB_Lower({self.bb_window},{self.bb_std})",
        )

    def next(self) -> None:
        if self.position:
            if (
                self.stop_loss is not None
                and self.stop_loss > 0
                and self.position.pl_pct <= -float(self.stop_loss) * 100.0
            ):
                self.position.close()
                return

            if pd.notna(self.mid[-1]) and self.data.Close[-1] >= self.mid[-1]:
                self.position.close()
        elif pd.notna(self.lower[-1]) and self.data.Close[-1] < self.lower[-1]:
            self.buy()


STRATEGY_REGISTRY: dict[str, type[Strategy]] = {
    "sma_cross": SmaCrossStrategy,
    "bollinger_mr": BollingerMeanReversionStrategy,
}


def build_backtest(
    data: pd.DataFrame,
    cash: float = 100_000.0,
    commission: float = 0.001,
    strategy_type: StrategyType = "sma_cross",
) -> Backtest:
    """构建符合防未来函数规范的 Backtest 实例。"""
    if strategy_type not in STRATEGY_REGISTRY:
        raise ValueError(f"不支持的策略类型: {strategy_type}，可选: {list(STRATEGY_REGISTRY)}")
    strategy_cls = STRATEGY_REGISTRY[strategy_type]
    return Backtest(
        data,
        strategy_cls,
        cash=cash,
        commission=commission,
        trade_on_close=False,
        exclusive_orders=True,
        finalize_trades=True,
    )


def run_strategy_backtest(
    data: pd.DataFrame,
    fast_window: int = 20,
    slow_window: int = 60,
    stop_loss: Optional[float] = 0.05,
    cash: float = 100_000.0,
    commission: float = 0.001,
    strategy_type: StrategyType = "sma_cross",
    bb_window: int = 20,
    bb_std: float = 2.0,
) -> tuple[Backtest, pd.Series]:
    """运行单次回测并返回 (Backtest 实例, 绩效统计 Series)。"""
    bt = build_backtest(
        data=data,
        cash=cash,
        commission=commission,
        strategy_type=strategy_type,
    )
    if strategy_type == "bollinger_mr":
        stats = bt.run(
            bb_window=bb_window,
            bb_std=bb_std,
            stop_loss=stop_loss,
        )
    else:
        stats = bt.run(
            fast_window=fast_window,
            slow_window=slow_window,
            stop_loss=stop_loss,
        )
    return bt, stats


def _normalize_aligned_equity(equity: pd.Series, target_cash: float) -> pd.Series:
    """将截取对齐后的净值或价格序列按起跑日归一化到目标初始资金。"""
    if target_cash <= 0:
        return pd.Series(0.0, index=equity.index)
    start_val = float(equity.iloc[0])
    if start_val <= 0:
        raise ValueError("对齐起点的净值必须大于 0，无法执行归一化。")
    return (equity / start_val) * float(target_cash)


def compute_equity_metrics(
    equity: pd.Series,
    trades: int,
    win_rate_pct: float = float("nan"),
) -> dict[str, float | int]:
    """基于对齐后的净值曲线计算总收益、最大回撤与年化夏普比率（无风险利率=0）。"""
    if equity.empty or float(equity.iloc[0]) <= 0:
        raise ValueError("净值曲线为空或初始资金非正。")

    ret_pct = (float(equity.iloc[-1]) - float(equity.iloc[0])) / float(equity.iloc[0]) * 100.0
    drawdown = (equity / equity.cummax() - 1.0) * 100.0
    max_dd_pct = float(drawdown.min())

    daily_ret = equity.pct_change().dropna()
    if len(daily_ret) > 1 and float(daily_ret.std()) > 0:
        sharpe = float((daily_ret.mean() / daily_ret.std()) * np.sqrt(252.0))
    else:
        sharpe = float("nan")

    return {
        "Return [%]": ret_pct,
        "Max. Drawdown [%]": max_dd_pct,
        "Sharpe Ratio": sharpe,
        "# Trades": int(trades),
        "Win Rate [%]": float(win_rate_pct) if pd.notna(win_rate_pct) else float("nan"),
        "Equity Final [$]": float(equity.iloc[-1]),
    }


def run_hybrid_portfolio_backtest(
    data: pd.DataFrame,
    sma_weight: float = 0.5,
    fast_window: int = 20,
    slow_window: int = 60,
    bb_window: int = 20,
    bb_std: float = 2.0,
    stop_loss: Optional[float] = 0.05,
    cash: float = 100_000.0,
    commission: float = 0.001,
) -> dict[str, Any]:
    """分仓子账户多策略组合回测（双均线趋势 + 布林带均值回归）。

    严格以 warmup = max(slow_window, bb_window) 对齐各条净值曲线起点，
    并返回组合策略、100% 双均线、100% 布林带、买入持有的对齐净值与核心指标。
    """
    if not 0.0 <= float(sma_weight) <= 1.0:
        raise ValueError("双均线资金占比 sma_weight 必须在 [0.0, 1.0] 之间。")
    if len(data) <= max(slow_window, bb_window) + 2:
        raise ValueError("样本长度不足以覆盖最大预热窗口。")

    sma_w = float(sma_weight)
    bb_w = 1.0 - sma_w
    warmup = max(int(slow_window), int(bb_window))

    # 100% 参考单策略（用于同台对比；若权重为 1.0 或 0.0 直接复用，避免重复回测）
    bt_sma_100, stats_sma_100 = run_strategy_backtest(
        data=data,
        fast_window=fast_window,
        slow_window=slow_window,
        stop_loss=stop_loss,
        cash=cash,
        commission=commission,
        strategy_type="sma_cross",
    )
    bt_bb_100, stats_bb_100 = run_strategy_backtest(
        data=data,
        stop_loss=stop_loss,
        cash=cash,
        commission=commission,
        strategy_type="bollinger_mr",
        bb_window=bb_window,
        bb_std=bb_std,
    )

    sma_trades_df = pd.DataFrame()
    bb_trades_df = pd.DataFrame()

    if sma_w == 1.0:
        sma_sub_eq = stats_sma_100["_equity_curve"]["Equity"]
        bb_sub_eq = pd.Series(0.0, index=data.index)
        sma_trades_df = stats_sma_100["_trades"].copy()
    elif sma_w == 0.0:
        sma_sub_eq = pd.Series(0.0, index=data.index)
        bb_sub_eq = stats_bb_100["_equity_curve"]["Equity"]
        bb_trades_df = stats_bb_100["_trades"].copy()
    else:
        _, stats_sma_sub = run_strategy_backtest(
            data=data,
            fast_window=fast_window,
            slow_window=slow_window,
            stop_loss=stop_loss,
            cash=cash * sma_w,
            commission=commission,
            strategy_type="sma_cross",
        )
        _, stats_bb_sub = run_strategy_backtest(
            data=data,
            stop_loss=stop_loss,
            cash=cash * bb_w,
            commission=commission,
            strategy_type="bollinger_mr",
            bb_window=bb_window,
            bb_std=bb_std,
        )
        sma_sub_eq = stats_sma_sub["_equity_curve"]["Equity"]
        bb_sub_eq = stats_bb_sub["_equity_curve"]["Equity"]
        sma_trades_df = stats_sma_sub["_trades"].copy()
        bb_trades_df = stats_bb_sub["_trades"].copy()

    # 对齐预热起点并按目标权重重新归一化，消除预热期提前交易导致的起跑权重偏移
    aligned_data = data.iloc[warmup:]
    sma_sub_raw = sma_sub_eq.iloc[warmup:]
    bb_sub_raw = bb_sub_eq.iloc[warmup:]

    sma_sub_aligned = (
        _normalize_aligned_equity(sma_sub_raw, cash * sma_w)
        if sma_w > 0
        else pd.Series(0.0, index=aligned_data.index)
    )
    bb_sub_aligned = (
        _normalize_aligned_equity(bb_sub_raw, cash * bb_w)
        if bb_w > 0
        else pd.Series(0.0, index=aligned_data.index)
    )
    combined_aligned = sma_sub_aligned + bb_sub_aligned

    sma_100_aligned = _normalize_aligned_equity(
        stats_sma_100["_equity_curve"]["Equity"].iloc[warmup:], cash
    )
    bb_100_aligned = _normalize_aligned_equity(
        stats_bb_100["_equity_curve"]["Equity"].iloc[warmup:], cash
    )
    bh_aligned = _normalize_aligned_equity(aligned_data["Close"], cash)

    # 合并子账户交易明细
    combined_trades_parts: list[pd.DataFrame] = []
    if not sma_trades_df.empty:
        sma_trades_df["Strategy"] = "双均线"
        combined_trades_parts.append(sma_trades_df)
    if not bb_trades_df.empty:
        bb_trades_df["Strategy"] = "布林带"
        combined_trades_parts.append(bb_trades_df)

    if combined_trades_parts:
        combined_trades_df = (
            pd.concat(combined_trades_parts, ignore_index=True)
            .sort_values("EntryTime")
            .reset_index(drop=True)
        )
        combined_win_rate = float((combined_trades_df["PnL"] > 0).mean() * 100.0)
        total_trades = len(combined_trades_df)
    else:
        combined_trades_df = pd.DataFrame()
        combined_win_rate = float("nan")
        total_trades = 0

    hybrid_metrics = compute_equity_metrics(
        combined_aligned, trades=total_trades, win_rate_pct=combined_win_rate
    )
    sma_100_metrics = compute_equity_metrics(
        sma_100_aligned,
        trades=int(stats_sma_100["# Trades"]),
        win_rate_pct=float(stats_sma_100.get("Win Rate [%]", float("nan"))),
    )
    bb_100_metrics = compute_equity_metrics(
        bb_100_aligned,
        trades=int(stats_bb_100["# Trades"]),
        win_rate_pct=float(stats_bb_100.get("Win Rate [%]", float("nan"))),
    )
    bh_metrics = compute_equity_metrics(bh_aligned, trades=1, win_rate_pct=float("nan"))

    return {
        "warmup": warmup,
        "sma_weight": sma_w,
        "bb_weight": bb_w,
        "aligned_data": aligned_data,
        "combined_equity": combined_aligned,
        "sma_sub_equity": sma_sub_aligned,
        "bb_sub_equity": bb_sub_aligned,
        "sma_100_equity": sma_100_aligned,
        "bb_100_equity": bb_100_aligned,
        "bh_equity": bh_aligned,
        "hybrid_metrics": hybrid_metrics,
        "sma_100_metrics": sma_100_metrics,
        "bb_100_metrics": bb_100_metrics,
        "bh_metrics": bh_metrics,
        "trades_df": combined_trades_df,
        "dominant_bt": bt_sma_100 if sma_w >= 0.5 else bt_bb_100,
    }
