"""多 ETF 双重动量轮动离线单元测试（合成 OHLCV 数据，不依赖外网）。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.rotation import (
    align_multi_etf_data,
    run_rotation_backtest,
    run_rotation_experiment_1,
    run_rotation_experiment_2,
    run_rotation_experiment_3_oos,
)
from src.web_api import app


def _make_ohlcv(dates: pd.DatetimeIndex, opens: list[float], closes: list[float]) -> pd.DataFrame:
    o = np.array(opens, dtype=float)
    c = np.array(closes, dtype=float)
    h = np.maximum(o, c) * 1.005
    l = np.minimum(o, c) * 0.995
    return pd.DataFrame(
        {
            "Open": o,
            "High": h,
            "Low": l,
            "Close": c,
            "Volume": np.full(len(dates), 1_000_000.0),
        },
        index=dates,
    )


def test_align_multi_etf_data_inner_join_mismatched_dates() -> None:
    """验证交易日数量不一致时严格按交集对齐且无缺失值。"""
    d_full = pd.bdate_range("2024-01-01", periods=20)
    d_sub = d_full.delete([3, 10])  # 缺失 2 个交易日

    df_a = _make_ohlcv(d_full, [100.0 + i for i in range(20)], [100.5 + i for i in range(20)])
    df_b = _make_ohlcv(d_sub, [200.0 + i for i in range(18)], [200.5 + i for i in range(18)])

    open_df, close_df = align_multi_etf_data({"A": df_a, "B": df_b}, symbols=["A", "B"])
    assert len(open_df) == 18
    assert len(close_df) == 18
    assert list(open_df.index) == list(d_sub)
    assert not open_df.isna().any().any()
    assert not close_df.isna().any().any()


def test_rotation_no_lookahead_bias() -> None:
    """零未来函数校验：修改 t+1 收盘及之后行情不得影响 t+1 开盘调仓执行。"""
    dates = pd.bdate_range("2024-01-01", periods=30)
    a_px = [100.0 + i * 1.2 for i in range(30)]
    b_px = [100.0 + i * 0.4 for i in range(30)]
    pm1 = {
        "A": _make_ohlcv(dates, a_px, a_px),
        "B": _make_ohlcv(dates, b_px, b_px),
    }

    res1 = run_rotation_backtest(pm1, symbols=["A", "B"], lookback=5, rebalance_days=5)
    assert len(res1["trades"]) >= 1
    first_trade_1 = res1["trades"][0]
    exec_idx = dates.get_loc(pd.Timestamp(first_trade_1["date"]))

    # 剧烈篡改成交日当日收盘价及之后所有日期的开盘/收盘价
    pm2 = {k: v.copy() for k, v in pm1.items()}
    pm2["A"].iloc[exec_idx, pm2["A"].columns.get_loc("Close")] *= 0.5
    pm2["B"].iloc[exec_idx, pm2["B"].columns.get_loc("Close")] *= 2.0
    pm2["A"].iloc[exec_idx + 1 :] *= 3.0
    pm2["B"].iloc[exec_idx + 1 :] *= 0.3

    res2 = run_rotation_backtest(pm2, symbols=["A", "B"], lookback=5, rebalance_days=5)
    first_trade_2 = res2["trades"][0]
    assert first_trade_1 == first_trade_2


def test_rotation_absolute_momentum_cash_filter() -> None:
    """验证全员动量 <= 0 时绝对动量避险自动空仓转入 CASH。"""
    dates = pd.bdate_range("2024-01-01", periods=30)
    # 先涨后全面下跌
    a_px = [100.0, 102.0, 104.0, 106.0, 108.0, 110.0] + [110.0 - i * 2.0 for i in range(1, 25)]
    b_px = [100.0, 101.0, 102.0, 103.0, 104.0, 105.0] + [105.0 - i * 1.8 for i in range(1, 25)]
    pm = {
        "A": _make_ohlcv(dates, a_px, a_px),
        "B": _make_ohlcv(dates, b_px, b_px),
    }

    res = run_rotation_backtest(
        pm, symbols=["A", "B"], lookback=5, rebalance_days=5, use_cash_filter=True, stop_loss=None
    )
    assert res["metrics"]["空仓占比 [%]"] > 50.0
    assert any(t["reason"] == "绝对动量避险" and t["to_symbol"] == "CASH" for t in res["trades"])
    assert res["holdings"].iloc[-1] == "CASH"


def test_rotation_stop_loss_hold_cash_vs_substitute_next() -> None:
    """构造第1名急跌触发止损、第2名温和上涨行情，校验方案 A 与方案 B 分支行为。"""
    dates = pd.bdate_range("2024-01-01", periods=22)
    # warmup = 5 (bar 5 为首个调仓信号日，bar 6 开盘买入 A；bar 15 为下一个调仓信号日)
    # bar 0..5: A=100->115(+15%), B=100->105(+5%), C=100->97(-3%)
    # bar 6: A=115(建仓), B=106; bar 7: A=104(暴跌-9.5%触发-5%止损), B=108
    # bar 8..14: A 继续下跌后反弹(100..112), B 稳步上涨(109..118)
    # bar 15..21: B 继续领涨
    a_px = [
        100.0, 103.0, 106.0, 109.0, 112.0, 115.0,
        115.0, 104.0, 103.0, 101.0, 103.0, 106.0, 108.0, 110.0, 111.0,
        111.0, 111.0, 111.0, 111.0, 111.0, 111.0, 111.0,
    ]
    b_px = [
        100.0, 101.0, 102.0, 103.0, 104.0, 105.0,
        106.0, 108.0, 109.0, 111.0, 113.0, 115.0, 116.0, 117.0, 118.0,
        119.0, 120.0, 121.0, 122.0, 123.0, 124.0, 125.0,
    ]
    c_px = [100.0 - i * 0.4 for i in range(22)]

    pm = {
        "A": _make_ohlcv(dates, a_px, a_px),
        "B": _make_ohlcv(dates, b_px, b_px),
        "C": _make_ohlcv(dates, c_px, c_px),
    }

    res_a = run_rotation_backtest(
        pm,
        symbols=["A", "B", "C"],
        lookback=5,
        rebalance_days=10,
        use_cash_filter=True,
        stop_loss=0.05,
        stop_loss_action="hold_cash",
        commission=0.001,
        cash=100_000.0,
    )
    res_b = run_rotation_backtest(
        pm,
        symbols=["A", "B", "C"],
        lookback=5,
        rebalance_days=10,
        use_cash_filter=True,
        stop_loss=0.05,
        stop_loss_action="substitute_next",
        commission=0.001,
        cash=100_000.0,
    )

    # 方案 A：bar 7 收盘触发止损 -> bar 8 开盘平仓并保持 CASH 直到下个调仓日 bar 16
    assert res_a["metrics"]["止损触发次数"] == 1
    assert any(t["reason"] == "触发硬止损-原地冷静" and t["to_symbol"] == "CASH" for t in res_a["trades"])
    bar8_dt = dates[8]
    bar15_dt = dates[15]
    assert (res_a["holdings"].loc[bar8_dt:bar15_dt] == "CASH").all()

    # 方案 B：bar 8 开盘卖出 A 并立刻切换为第 2 名 B，且本周期不再买回被止损的 A
    assert res_b["metrics"]["止损触发次数"] == 1
    sub_trades = [t for t in res_b["trades"] if t["reason"] == "触发硬止损-替补切换"]
    assert len(sub_trades) == 1
    assert sub_trades[0]["from_symbol"] == "A"
    assert sub_trades[0]["to_symbol"] == "B"
    assert sub_trades[0]["date"] == dates[8].strftime("%Y-%m-%d")
    assert (res_b["holdings"].loc[bar8_dt:bar15_dt] == "B").all()
    assert res_b["metrics"]["Return [%]"] > res_a["metrics"]["Return [%]"]


def test_rotation_commission_zero_when_unchanged_and_double_on_swap() -> None:
    """校验换手成本：持仓不变零扣费，不同标的对调扣双边手续费。"""
    dates = pd.bdate_range("2024-01-01", periods=25)
    # 1) A 始终领涨：只在建仓时扣 1 次单边，后续调仓日不换仓零扣费
    a_const = [100.0 + i * 2.0 for i in range(25)]
    b_const = [100.0 + i * 0.5 for i in range(25)]
    pm_hold = {"A": _make_ohlcv(dates, a_const, a_const), "B": _make_ohlcv(dates, b_const, b_const)}

    res_hold = run_rotation_backtest(
        pm_hold, symbols=["A", "B"], lookback=5, rebalance_days=5, stop_loss=None, commission=0.001, cash=100_000.0
    )
    assert res_hold["metrics"]["# Trades"] == 1
    expected_single_fee = 100_000.0 - 100_000.0 / 1.001
    assert res_hold["metrics"]["累计手续费 [$]"] == pytest.approx(expected_single_fee, abs=0.05)

    # 2) A 先领涨，第 10 天 B 突然超越 A 发生对调（卖出 A + 买入 B 扣双边）
    a_swap = [100.0 + i * 2.0 if i <= 7 else 114.0 for i in range(25)]
    b_swap = [100.0 + i * 0.5 if i <= 7 else 104.0 + (i - 7) * 5.0 for i in range(25)]
    pm_swap = {"A": _make_ohlcv(dates, a_swap, a_swap), "B": _make_ohlcv(dates, b_swap, b_swap)}

    res_swap = run_rotation_backtest(
        pm_swap, symbols=["A", "B"], lookback=5, rebalance_days=5, stop_loss=None, commission=0.001, cash=100_000.0
    )
    swap_trades = [t for t in res_swap["trades"] if t["from_symbol"] == "A" and t["to_symbol"] == "B"]
    assert len(swap_trades) == 1
    assert swap_trades[0]["fee"] > expected_single_fee * 1.8  # 卖出 + 买入双边手续费


def test_rotation_experiments_and_web_api_endpoint(tmp_path, monkeypatch) -> None:
    """验证轮动实验 1/2/3 与 POST /api/rotation 接口端到端返回完整结构。"""
    from fastapi.testclient import TestClient

    monkeypatch.setattr("src.web_api.OUTPUT_DIR", tmp_path)
    client = TestClient(app)

    res = client.post(
        "/api/rotation",
        json={
            "symbols": ["510300", "518880", "513100"],
            "demo": True,
            "lookback": 20,
            "rebalance_days": 20,
            "use_cash_filter": True,
            "switch_buffer": 0.0,
            "stop_loss": 0.05,
            "stop_loss_action": "substitute_next",
            "commission": 0.001,
            "cash": 100000,
        },
    )
    assert res.status_code == 200
    payload = res.json()
    assert payload["meta"]["symbols"] == ["510300", "518880", "513100"]
    assert len(payload["series"]["dates"]) == 1250 - 20
    assert len(payload["series"]["rotation_equity"]) == 1250 - 20
    assert len(payload["holding_segments"]) >= 1
    assert len(payload["experiment_1"]["rows"]) == 4
    assert len(payload["experiment_2"]["rows"]) == 4
    assert len(payload["experiment_3"]["summary_rows"]) == 4
    assert pd.Timestamp(payload["experiment_3"]["train_end"]) < pd.Timestamp(payload["experiment_3"]["test_start"])
    assert (tmp_path / "rotation_report.md").exists()
