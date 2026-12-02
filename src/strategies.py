"""策略定义（双均线交叉、布林带均值回归 + 可选硬止损）与回测执行封装。"""

from __future__ import annotations

from typing import Literal, Optional

import pandas as pd
from backtesting import Backtest, Strategy
from backtesting.lib import crossover

StrategyType = Literal["sma_cross", "bollinger_mr"]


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
