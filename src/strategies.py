"""双均线交叉 + 可选硬止损策略定义与回测执行封装。"""

from __future__ import annotations

from typing import Optional

import pandas as pd
from backtesting import Backtest, Strategy
from backtesting.lib import crossover


def compute_sma(values, window: int) -> pd.Series:
    """计算简单移动平均线（仅使用当前及历史 K 线，无未来函数）。"""
    return pd.Series(values).rolling(int(window)).mean()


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

        self.fast_sma = self.I(compute_sma, self.data.Close, self.fast_window, name=f"SMA({self.fast_window})")
        self.slow_sma = self.I(compute_sma, self.data.Close, self.slow_window, name=f"SMA({self.slow_window})")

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


def build_backtest(
    data: pd.DataFrame,
    cash: float = 100_000.0,
    commission: float = 0.001,
) -> Backtest:
    """构建符合防未来函数规范的 Backtest 实例。"""
    return Backtest(
        data,
        SmaCrossStrategy,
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
) -> tuple[Backtest, pd.Series]:
    """运行单次回测并返回 (Backtest 实例, 绩效统计 Series)。"""
    bt = build_backtest(data=data, cash=cash, commission=commission)
    stats = bt.run(
        fast_window=fast_window,
        slow_window=slow_window,
        stop_loss=stop_loss,
    )
    return bt, stats
