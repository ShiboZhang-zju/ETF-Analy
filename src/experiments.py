"""三大核心对照实验（止损敏感性、手续费摩擦、样本内外防过拟合）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import pandas as pd

from src.strategies import (
    StrategyType,
    run_hybrid_portfolio_backtest,
    run_strategy_backtest,
)

DEFAULT_CASH = 100_000.0
DEFAULT_COMMISSION = 0.001
DEFAULT_FAST = 20
DEFAULT_SLOW = 60
DEFAULT_BB_WINDOW = 20
DEFAULT_BB_STD = 2.0
DEFAULT_SMA_WEIGHT = 0.5
DEFAULT_STOP_LOSS = 0.05


def _extract_metrics(stats: pd.Series) -> dict[str, float | int]:
    """从 backtesting 统计结果中提取核心指标。"""
    sharpe = stats.get("Sharpe Ratio", float("nan"))
    win_rate = stats.get("Win Rate [%]", float("nan"))
    return {
        "Return [%]": float(stats["Return [%]"]),
        "Buy & Hold Return [%]": float(stats["Buy & Hold Return [%]"]),
        "Max. Drawdown [%]": float(stats["Max. Drawdown [%]"]),
        "Sharpe Ratio": float(sharpe) if pd.notna(sharpe) else float("nan"),
        "# Trades": int(stats["# Trades"]),
        "Win Rate [%]": float(win_rate) if pd.notna(win_rate) else float("nan"),
    }


def run_baseline(
    data: pd.DataFrame,
    cash: float = DEFAULT_CASH,
    commission: float = DEFAULT_COMMISSION,
    fast_window: int = DEFAULT_FAST,
    slow_window: int = DEFAULT_SLOW,
    stop_loss: Optional[float] = DEFAULT_STOP_LOSS,
    strategy_type: StrategyType = "sma_cross",
    bb_window: int = DEFAULT_BB_WINDOW,
    bb_std: float = DEFAULT_BB_STD,
):
    """运行单策略基准回测，返回 (Backtest, stats)。"""
    return run_strategy_backtest(
        data=data,
        fast_window=fast_window,
        slow_window=slow_window,
        stop_loss=stop_loss,
        cash=cash,
        commission=commission,
        strategy_type=strategy_type,
        bb_window=bb_window,
        bb_std=bb_std,
    )


def build_hybrid_comparison_df(
    hybrid_res: dict,
    fast_window: int = DEFAULT_FAST,
    slow_window: int = DEFAULT_SLOW,
    bb_window: int = DEFAULT_BB_WINDOW,
    bb_std: float = DEFAULT_BB_STD,
) -> pd.DataFrame:
    """构建组合策略与纯双均线、纯布林带、买入持有的横向对比表。"""
    sma_pct = round(float(hybrid_res["sma_weight"]) * 100)
    bb_pct = 100 - sma_pct
    rows = [
        {
            "策略方案": f"组合策略 ({sma_pct}% SMA + {bb_pct}% BB)",
            **{
                k: hybrid_res["hybrid_metrics"][k]
                for k in ["Return [%]", "Max. Drawdown [%]", "Sharpe Ratio", "# Trades", "Win Rate [%]"]
            },
        },
        {
            "策略方案": f"100% 双均线 ({fast_window}/{slow_window})",
            **{
                k: hybrid_res["sma_100_metrics"][k]
                for k in ["Return [%]", "Max. Drawdown [%]", "Sharpe Ratio", "# Trades", "Win Rate [%]"]
            },
        },
        {
            "策略方案": f"100% 布林带 ({bb_window}/{bb_std:.1f}σ)",
            **{
                k: hybrid_res["bb_100_metrics"][k]
                for k in ["Return [%]", "Max. Drawdown [%]", "Sharpe Ratio", "# Trades", "Win Rate [%]"]
            },
        },
        {
            "策略方案": "买入持有 (Buy & Hold)",
            **{
                k: hybrid_res["bh_metrics"][k]
                for k in ["Return [%]", "Max. Drawdown [%]", "Sharpe Ratio", "# Trades", "Win Rate [%]"]
            },
        },
    ]
    return pd.DataFrame(rows)


def run_hybrid_baseline(
    data: pd.DataFrame,
    cash: float = DEFAULT_CASH,
    commission: float = DEFAULT_COMMISSION,
    sma_weight: float = DEFAULT_SMA_WEIGHT,
    fast_window: int = DEFAULT_FAST,
    slow_window: int = DEFAULT_SLOW,
    bb_window: int = DEFAULT_BB_WINDOW,
    bb_std: float = DEFAULT_BB_STD,
    stop_loss: Optional[float] = DEFAULT_STOP_LOSS,
) -> tuple[dict, pd.DataFrame]:
    """运行多策略组合基准回测并返回 (组合详情字典, 四方对比表 DataFrame)。"""
    res = run_hybrid_portfolio_backtest(
        data=data,
        sma_weight=sma_weight,
        fast_window=fast_window,
        slow_window=slow_window,
        bb_window=bb_window,
        bb_std=bb_std,
        stop_loss=stop_loss,
        cash=cash,
        commission=commission,
    )
    comp_df = build_hybrid_comparison_df(
        res,
        fast_window=fast_window,
        slow_window=slow_window,
        bb_window=bb_window,
        bb_std=bb_std,
    )
    return res, comp_df


def run_experiment_a_stop_loss(
    data: pd.DataFrame,
    cash: float = DEFAULT_CASH,
    commission: float = DEFAULT_COMMISSION,
    fast_window: int = DEFAULT_FAST,
    slow_window: int = DEFAULT_SLOW,
    stop_losses: Iterable[Optional[float]] = (None, 0.03, 0.05, 0.10),
    strategy_type: StrategyType = "sma_cross",
    bb_window: int = DEFAULT_BB_WINDOW,
    bb_std: float = DEFAULT_BB_STD,
    sma_weight: float = DEFAULT_SMA_WEIGHT,
) -> pd.DataFrame:
    """实验 A：止损敏感性对照实验。"""
    rows: list[dict[str, object]] = []
    if strategy_type == "hybrid_portfolio":
        sma_pct = round(float(sma_weight) * 100)
        bb_pct = 100 - sma_pct
        param_col = "组合配置"
        param_val = f"{sma_pct}% SMA({fast_window}/{slow_window}) + {bb_pct}% BB({bb_window}/{bb_std:.1f}σ)"
    elif strategy_type == "bollinger_mr":
        param_col = "布林参数"
        param_val = f"{bb_window}/{bb_std:.1f}σ"
    else:
        param_col = "fast/slow"
        param_val = f"{fast_window}/{slow_window}"

    for sl in stop_losses:
        if strategy_type == "hybrid_portfolio":
            res = run_hybrid_portfolio_backtest(
                data=data,
                sma_weight=sma_weight,
                fast_window=fast_window,
                slow_window=slow_window,
                bb_window=bb_window,
                bb_std=bb_std,
                stop_loss=sl,
                cash=cash,
                commission=commission,
            )
            metrics = res["hybrid_metrics"]
        else:
            _, stats = run_strategy_backtest(
                data=data,
                fast_window=fast_window,
                slow_window=slow_window,
                stop_loss=sl,
                cash=cash,
                commission=commission,
                strategy_type=strategy_type,
                bb_window=bb_window,
                bb_std=bb_std,
            )
            metrics = _extract_metrics(stats)

        label = "关闭 (None)" if sl is None or sl == 0 else f"{sl * 100:.0f}%"
        rows.append(
            {
                "止损阈值": label,
                param_col: param_val,
                "Return [%]": metrics["Return [%]"],
                "Max. Drawdown [%]": metrics["Max. Drawdown [%]"],
                "Sharpe Ratio": metrics["Sharpe Ratio"],
                "# Trades": metrics["# Trades"],
                "Win Rate [%]": metrics["Win Rate [%]"],
            }
        )
    return pd.DataFrame(rows)


def run_experiment_b_commission(
    data: pd.DataFrame,
    cash: float = DEFAULT_CASH,
    stop_loss: Optional[float] = DEFAULT_STOP_LOSS,
    window_pairs: Iterable[tuple[str, int, int]] = (
        ("高频短均线 (5/10)", 5, 10),
        ("低频长均线 (20/60)", 20, 60),
    ),
    commissions: Iterable[float] = (0.0005, 0.001, 0.005),
    strategy_type: StrategyType = "sma_cross",
    bb_pairs: Iterable[tuple[str, int, float]] = (
        ("紧轨道高频 (10/1.5σ)", 10, 1.5),
        ("宽轨道低频 (20/2.0σ)", 20, 2.0),
    ),
    fast_window: int = DEFAULT_FAST,
    slow_window: int = DEFAULT_SLOW,
    bb_window: int = DEFAULT_BB_WINDOW,
    bb_std: float = DEFAULT_BB_STD,
    sma_weight: float = DEFAULT_SMA_WEIGHT,
) -> pd.DataFrame:
    """实验 B：交易成本与信号频率摩擦对照实验。"""
    rows: list[dict[str, object]] = []
    sma_pct = round(float(sma_weight) * 100)
    bb_pct = 100 - sma_pct

    for comm in commissions:
        if strategy_type == "hybrid_portfolio":
            res = run_hybrid_portfolio_backtest(
                data=data,
                sma_weight=sma_weight,
                fast_window=fast_window,
                slow_window=slow_window,
                bb_window=bb_window,
                bb_std=bb_std,
                stop_loss=stop_loss,
                cash=cash,
                commission=comm,
            )
            metrics = res["hybrid_metrics"]
            rows.append(
                {
                    "策略类型": f"组合策略 ({sma_pct}% SMA + {bb_pct}% BB)",
                    "单边手续费": f"{comm * 100:.2f}%",
                    "commission": comm,
                    "Return [%]": metrics["Return [%]"],
                    "Max. Drawdown [%]": metrics["Max. Drawdown [%]"],
                    "Sharpe Ratio": metrics["Sharpe Ratio"],
                    "# Trades": metrics["# Trades"],
                }
            )
        elif strategy_type == "bollinger_mr":
            for label, bb_w, bb_s in bb_pairs:
                _, stats = run_strategy_backtest(
                    data=data,
                    stop_loss=stop_loss,
                    cash=cash,
                    commission=comm,
                    strategy_type="bollinger_mr",
                    bb_window=bb_w,
                    bb_std=bb_s,
                )
                metrics = _extract_metrics(stats)
                rows.append(
                    {
                        "策略类型": label,
                        "单边手续费": f"{comm * 100:.2f}%",
                        "commission": comm,
                        "Return [%]": metrics["Return [%]"],
                        "Max. Drawdown [%]": metrics["Max. Drawdown [%]"],
                        "Sharpe Ratio": metrics["Sharpe Ratio"],
                        "# Trades": metrics["# Trades"],
                    }
                )
        else:
            for label, fast_w, slow_w in window_pairs:
                _, stats = run_strategy_backtest(
                    data=data,
                    fast_window=fast_w,
                    slow_window=slow_w,
                    stop_loss=stop_loss,
                    cash=cash,
                    commission=comm,
                    strategy_type="sma_cross",
                )
                metrics = _extract_metrics(stats)
                rows.append(
                    {
                        "策略类型": label,
                        "单边手续费": f"{comm * 100:.2f}%",
                        "commission": comm,
                        "Return [%]": metrics["Return [%]"],
                        "Max. Drawdown [%]": metrics["Max. Drawdown [%]"],
                        "Sharpe Ratio": metrics["Sharpe Ratio"],
                        "# Trades": metrics["# Trades"],
                    }
                )
    return pd.DataFrame(rows)


def split_train_test(
    data: pd.DataFrame,
    train_ratio: float = 0.6,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """严格按时间顺序切分前 60% 训练集与后 40% 测试集，确保日期绝不重叠。"""
    if not 0.1 <= train_ratio <= 0.9:
        raise ValueError("train_ratio 必须在 [0.1, 0.9] 之间。")
    if len(data) < 20:
        raise ValueError(f"样本数量不足（{len(data)} 条），无法切分训练集与测试集。")

    ordered = data.sort_index(ascending=True)
    split_idx = int(len(ordered) * train_ratio)
    split_idx = max(1, min(split_idx, len(ordered) - 1))

    train_df = ordered.iloc[:split_idx].copy()
    test_df = ordered.iloc[split_idx:].copy()

    if train_df.empty or test_df.empty:
        raise ValueError("切分后的训练集或测试集为空。")
    if not (train_df.index.max() < test_df.index.min()):
        raise ValueError("训练集与测试集时间边界存在重叠或未严格递增。")

    return train_df, test_df


@dataclass
class ExperimentCResult:
    """实验 C 样本内外防过拟合实验结果。"""

    train_start: str
    train_end: str
    test_start: str
    test_end: str
    train_rows: int
    test_rows: int
    best_fast: int
    best_slow: int
    in_sample_best_return: float
    oos_best_return: float
    oos_default_return: float
    oos_buy_hold_return: float
    summary_df: pd.DataFrame
    grid_results_df: pd.DataFrame
    strategy_type: StrategyType = "sma_cross"
    best_bb_window: Optional[int] = None
    best_bb_std: Optional[float] = None
    best_param_label: str = ""
    default_param_label: str = ""


def run_experiment_c_oos(
    data: pd.DataFrame,
    cash: float = DEFAULT_CASH,
    commission: float = DEFAULT_COMMISSION,
    stop_loss: Optional[float] = DEFAULT_STOP_LOSS,
    train_ratio: float = 0.6,
    fast_grid: Iterable[int] = (5, 10, 15, 20, 30),
    slow_grid: Iterable[int] = (20, 30, 40, 60, 90, 120),
    strategy_type: StrategyType = "sma_cross",
    bb_window_grid: Iterable[int] = (10, 15, 20, 30),
    bb_std_grid: Iterable[float] = (1.5, 2.0, 2.5),
    fast_window: int = DEFAULT_FAST,
    slow_window: int = DEFAULT_SLOW,
    bb_window: int = DEFAULT_BB_WINDOW,
    bb_std: float = DEFAULT_BB_STD,
    sma_weight: float = DEFAULT_SMA_WEIGHT,
) -> ExperimentCResult:
    """实验 C：前 60% 训练集与后 40% 测试集闭卷验证。"""
    train_df, test_df = split_train_test(data, train_ratio=train_ratio)

    if strategy_type == "hybrid_portfolio":
        sma_pct = round(float(sma_weight) * 100)
        bb_pct = 100 - sma_pct
        param_label = f"{sma_pct}% SMA({fast_window}/{slow_window}) + {bb_pct}% BB({bb_window}/{bb_std:.1f}σ)"
        is_res = run_hybrid_portfolio_backtest(
            data=train_df,
            sma_weight=sma_weight,
            fast_window=fast_window,
            slow_window=slow_window,
            bb_window=bb_window,
            bb_std=bb_std,
            stop_loss=stop_loss,
            cash=cash,
            commission=commission,
        )
        oos_res = run_hybrid_portfolio_backtest(
            data=test_df,
            sma_weight=sma_weight,
            fast_window=fast_window,
            slow_window=slow_window,
            bb_window=bb_window,
            bb_std=bb_std,
            stop_loss=stop_loss,
            cash=cash,
            commission=commission,
        )
        summary_rows = [
            {
                "样本区间": "训练集 (前60% In-Sample)",
                "参数方案": f"组合策略 ({param_label})",
                "Return [%]": is_res["hybrid_metrics"]["Return [%]"],
                "Max. Drawdown [%]": is_res["hybrid_metrics"]["Max. Drawdown [%]"],
                "Sharpe Ratio": is_res["hybrid_metrics"]["Sharpe Ratio"],
                "# Trades": is_res["hybrid_metrics"]["# Trades"],
            },
            {
                "样本区间": "测试集 (后40% Out-of-Sample)",
                "参数方案": f"组合策略 ({param_label})",
                "Return [%]": oos_res["hybrid_metrics"]["Return [%]"],
                "Max. Drawdown [%]": oos_res["hybrid_metrics"]["Max. Drawdown [%]"],
                "Sharpe Ratio": oos_res["hybrid_metrics"]["Sharpe Ratio"],
                "# Trades": oos_res["hybrid_metrics"]["# Trades"],
            },
            {
                "样本区间": "测试集 (后40% Out-of-Sample)",
                "参数方案": f"100% 双均线 ({fast_window}/{slow_window})",
                "Return [%]": oos_res["sma_100_metrics"]["Return [%]"],
                "Max. Drawdown [%]": oos_res["sma_100_metrics"]["Max. Drawdown [%]"],
                "Sharpe Ratio": oos_res["sma_100_metrics"]["Sharpe Ratio"],
                "# Trades": oos_res["sma_100_metrics"]["# Trades"],
            },
            {
                "样本区间": "测试集 (后40% Out-of-Sample)",
                "参数方案": f"100% 布林带 ({bb_window}/{bb_std:.1f}σ)",
                "Return [%]": oos_res["bb_100_metrics"]["Return [%]"],
                "Max. Drawdown [%]": oos_res["bb_100_metrics"]["Max. Drawdown [%]"],
                "Sharpe Ratio": oos_res["bb_100_metrics"]["Sharpe Ratio"],
                "# Trades": oos_res["bb_100_metrics"]["# Trades"],
            },
            {
                "样本区间": "测试集 (后40% Out-of-Sample)",
                "参数方案": "Buy & Hold (买完躺平基准)",
                "Return [%]": oos_res["bh_metrics"]["Return [%]"],
                "Max. Drawdown [%]": oos_res["bh_metrics"]["Max. Drawdown [%]"],
                "Sharpe Ratio": oos_res["bh_metrics"]["Sharpe Ratio"],
                "# Trades": 1,
            },
        ]
        return ExperimentCResult(
            train_start=train_df.index.min().strftime("%Y-%m-%d"),
            train_end=train_df.index.max().strftime("%Y-%m-%d"),
            test_start=test_df.index.min().strftime("%Y-%m-%d"),
            test_end=test_df.index.max().strftime("%Y-%m-%d"),
            train_rows=len(train_df),
            test_rows=len(test_df),
            best_fast=fast_window,
            best_slow=slow_window,
            in_sample_best_return=float(is_res["hybrid_metrics"]["Return [%]"]),
            oos_best_return=float(oos_res["hybrid_metrics"]["Return [%]"]),
            oos_default_return=float(oos_res["sma_100_metrics"]["Return [%]"]),
            oos_buy_hold_return=float(oos_res["bh_metrics"]["Return [%]"]),
            summary_df=pd.DataFrame(summary_rows),
            grid_results_df=pd.DataFrame(),
            strategy_type="hybrid_portfolio",
            best_bb_window=bb_window,
            best_bb_std=bb_std,
            best_param_label=param_label,
            default_param_label=f"100% 双均线 {fast_window}/{slow_window}",
        )

    grid_rows: list[dict[str, object]] = []
    best_stats: Optional[pd.Series] = None
    best_return = float("-inf")

    if strategy_type == "bollinger_mr":
        bb_candidates = [
            (w, float(s))
            for w in bb_window_grid
            for s in bb_std_grid
            if 1 < w < len(train_df)
        ]
        if not bb_candidates:
            raise ValueError("当前训练集长度不足以覆盖任何 (bb_window, bb_std) 网格组合。")

        best_bb_pair: Optional[tuple[int, float]] = None
        for bb_w, bb_s in bb_candidates:
            _, stats = run_strategy_backtest(
                data=train_df,
                stop_loss=stop_loss,
                cash=cash,
                commission=commission,
                strategy_type="bollinger_mr",
                bb_window=bb_w,
                bb_std=bb_s,
            )
            ret = float(stats["Return [%]"])
            grid_rows.append(
                {
                    "bb_window": bb_w,
                    "bb_std": bb_s,
                    "Return [%]": ret,
                    "Max. Drawdown [%]": float(stats["Max. Drawdown [%]"]),
                    "# Trades": int(stats["# Trades"]),
                }
            )
            if ret > best_return:
                best_return = ret
                best_bb_pair = (bb_w, bb_s)
                best_stats = stats

        assert best_bb_pair is not None and best_stats is not None
        best_bb_w, best_bb_s = best_bb_pair
        best_fast, best_slow = 0, 0
        best_label = f"{best_bb_w}/{best_bb_s:.1f}σ"
        default_label = f"{DEFAULT_BB_WINDOW}/{DEFAULT_BB_STD:.1f}σ"

        _, oos_best_stats = run_strategy_backtest(
            data=test_df,
            stop_loss=stop_loss,
            cash=cash,
            commission=commission,
            strategy_type="bollinger_mr",
            bb_window=best_bb_w,
            bb_std=best_bb_s,
        )
        _, oos_default_stats = run_strategy_backtest(
            data=test_df,
            stop_loss=stop_loss,
            cash=cash,
            commission=commission,
            strategy_type="bollinger_mr",
            bb_window=DEFAULT_BB_WINDOW,
            bb_std=DEFAULT_BB_STD,
        )
    else:
        candidates = [
            (f, s)
            for f in fast_grid
            for s in slow_grid
            if f < s and s < len(train_df)
        ]
        if not candidates:
            raise ValueError("当前训练集长度不足以覆盖任何 (fast_window, slow_window) 网格组合。")

        best_pair: Optional[tuple[int, int]] = None
        for fast_w, slow_w in candidates:
            _, stats = run_strategy_backtest(
                data=train_df,
                fast_window=fast_w,
                slow_window=slow_w,
                stop_loss=stop_loss,
                cash=cash,
                commission=commission,
                strategy_type="sma_cross",
            )
            ret = float(stats["Return [%]"])
            grid_rows.append(
                {
                    "fast_window": fast_w,
                    "slow_window": slow_w,
                    "Return [%]": ret,
                    "Max. Drawdown [%]": float(stats["Max. Drawdown [%]"]),
                    "# Trades": int(stats["# Trades"]),
                }
            )
            if ret > best_return:
                best_return = ret
                best_pair = (fast_w, slow_w)
                best_stats = stats

        assert best_pair is not None and best_stats is not None
        best_fast, best_slow = best_pair
        best_bb_w, best_bb_s = None, None
        best_label = f"{best_fast}/{best_slow}"
        default_label = f"{DEFAULT_FAST}/{DEFAULT_SLOW}"

        _, oos_best_stats = run_strategy_backtest(
            data=test_df,
            fast_window=best_fast,
            slow_window=best_slow,
            stop_loss=stop_loss,
            cash=cash,
            commission=commission,
            strategy_type="sma_cross",
        )
        _, oos_default_stats = run_strategy_backtest(
            data=test_df,
            fast_window=DEFAULT_FAST,
            slow_window=DEFAULT_SLOW,
            stop_loss=stop_loss,
            cash=cash,
            commission=commission,
            strategy_type="sma_cross",
        )

    grid_results_df = (
        pd.DataFrame(grid_rows).sort_values("Return [%]", ascending=False).reset_index(drop=True)
    )
    oos_buy_hold = float(oos_default_stats["Buy & Hold Return [%]"])
    is_best_metrics = _extract_metrics(best_stats)
    oos_best_metrics = _extract_metrics(oos_best_stats)
    oos_default_metrics = _extract_metrics(oos_default_stats)

    summary_rows = [
        {
            "样本区间": "训练集 (前60% In-Sample)",
            "参数方案": f"网格最优 ({best_label})",
            "Return [%]": is_best_metrics["Return [%]"],
            "Max. Drawdown [%]": is_best_metrics["Max. Drawdown [%]"],
            "Sharpe Ratio": is_best_metrics["Sharpe Ratio"],
            "# Trades": is_best_metrics["# Trades"],
        },
        {
            "样本区间": "测试集 (后40% Out-of-Sample)",
            "参数方案": f"锁定训练集最优 ({best_label})",
            "Return [%]": oos_best_metrics["Return [%]"],
            "Max. Drawdown [%]": oos_best_metrics["Max. Drawdown [%]"],
            "Sharpe Ratio": oos_best_metrics["Sharpe Ratio"],
            "# Trades": oos_best_metrics["# Trades"],
        },
        {
            "样本区间": "测试集 (后40% Out-of-Sample)",
            "参数方案": f"默认参数 ({default_label})",
            "Return [%]": oos_default_metrics["Return [%]"],
            "Max. Drawdown [%]": oos_default_metrics["Max. Drawdown [%]"],
            "Sharpe Ratio": oos_default_metrics["Sharpe Ratio"],
            "# Trades": oos_default_metrics["# Trades"],
        },
        {
            "样本区间": "测试集 (后40% Out-of-Sample)",
            "参数方案": "Buy & Hold (买完躺平基准)",
            "Return [%]": oos_buy_hold,
            "Max. Drawdown [%]": float("nan"),
            "Sharpe Ratio": float("nan"),
            "# Trades": 1,
        },
    ]

    return ExperimentCResult(
        train_start=train_df.index.min().strftime("%Y-%m-%d"),
        train_end=train_df.index.max().strftime("%Y-%m-%d"),
        test_start=test_df.index.min().strftime("%Y-%m-%d"),
        test_end=test_df.index.max().strftime("%Y-%m-%d"),
        train_rows=len(train_df),
        test_rows=len(test_df),
        best_fast=best_fast,
        best_slow=best_slow,
        in_sample_best_return=is_best_metrics["Return [%]"],
        oos_best_return=oos_best_metrics["Return [%]"],
        oos_default_return=oos_default_metrics["Return [%]"],
        oos_buy_hold_return=oos_buy_hold,
        summary_df=pd.DataFrame(summary_rows),
        grid_results_df=grid_results_df,
        strategy_type=strategy_type,
        best_bb_window=best_bb_w,
        best_bb_std=best_bb_s,
        best_param_label=best_label,
        default_param_label=default_label,
    )
