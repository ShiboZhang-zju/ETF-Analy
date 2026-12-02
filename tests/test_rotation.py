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
    assert len(payload["experiment_1"]["rows"]) == 7
    assert len(payload["experiment_2"]["rows"]) == 4
    assert len(payload["experiment_3"]["summary_rows"]) == 4
    assert pd.Timestamp(payload["experiment_3"]["train_end"]) < pd.Timestamp(payload["experiment_3"]["test_start"])
    assert (tmp_path / "rotation_report.md").exists()

    # 再验证传入 top_k=2 时 /api/rotation 正常返回分散槽位与 Top-2 曲线
    res_top2 = client.post(
        "/api/rotation",
        json={
            "symbols": ["510300", "518880", "513100"],
            "demo": True,
            "top_k": 2,
            "lookback": 20,
            "rebalance_days": 20,
            "stop_loss": 0.05,
            "stop_loss_action": "substitute_next",
            "commission": 0.001,
            "cash": 100000,
        },
    )
    assert res_top2.status_code == 200
    payload2 = res_top2.json()
    assert payload2["meta"]["top_k"] == 2
    assert any("+" in h for h in payload2["series"]["holdings"])
    assert len(payload2["series"]["top2_scheme_b_equity"]) == 1250 - 20
    assert len(payload2["experiment_4"]["rows"]) == 5

    # 验证开启 511010 国债避险 + inv_vol 波动率倒数加权能正常返回
    res_def = client.post(
        "/api/rotation",
        json={
            "symbols": ["510300", "518880", "513100"],
            "demo": True,
            "top_k": 2,
            "safe_haven_symbol": "511010",
            "weighting_method": "inv_vol",
            "vol_window": 20,
            "lookback": 20,
            "rebalance_days": 20,
            "stop_loss": 0.05,
            "stop_loss_action": "hold_cash",
            "commission": 0.001,
            "cash": 100000,
        },
    )
    assert res_def.status_code == 200
    payload_def = res_def.json()
    assert payload_def["meta"]["safe_haven_symbol"] == "511010"
    assert payload_def["meta"]["weighting_method"] == "inv_vol"
    assert any("511010" in h for h in payload_def["series"]["holdings"])
    assert payload_def["metrics"]["defensive_ratio_pct"] > 0.0


def test_topk_1_backwards_consistency() -> None:
    """验证 top_k=1 与默认单标的轮动在 hold_cash / substitute_next 下结果完全一致，且非法 top_k 抛错。"""
    from src.rotation import load_rotation_universe

    price_map, _ = load_rotation_universe(symbols=["510300", "518880", "513100"], demo=True)
    for action in ("hold_cash", "substitute_next"):
        res_default = run_rotation_backtest(
            price_map,
            symbols=["510300", "518880", "513100"],
            lookback=20,
            rebalance_days=20,
            stop_loss=0.05,
            stop_loss_action=action,
            commission=0.001,
            cash=100_000.0,
        )
        res_k1 = run_rotation_backtest(
            price_map,
            symbols=["510300", "518880", "513100"],
            lookback=20,
            rebalance_days=20,
            stop_loss=0.05,
            stop_loss_action=action,
            commission=0.001,
            cash=100_000.0,
            top_k=1,
        )
        assert np.allclose(res_default["equity"], res_k1["equity"])
        assert res_default["holdings"].tolist() == res_k1["holdings"].tolist()
        assert res_default["metrics"] == res_k1["metrics"]
        assert res_default["trades"] == res_k1["trades"]

    with pytest.raises(ValueError, match="top_k"):
        run_rotation_backtest(price_map, symbols=["510300", "518880", "513100"], top_k=0)
    with pytest.raises(ValueError, match="top_k"):
        run_rotation_backtest(price_map, symbols=["510300", "518880", "513100"], top_k=4)


def test_topk_2_net_delta_rebalance_fee() -> None:
    """验证 [A, B] -> [A, C] 换仓时仅对净差额扣费，保留的 A 不做先卖后买。"""
    dates = pd.bdate_range("2024-01-01", periods=20)
    # idx=0..6: A 和 B 同速上涨 (+2/日)，C 上涨较慢 (+0.2/日) -> idx=5 选 [A, B]
    # idx=7..19: A 继续平稳，B 回撤至低于 C，C 快速拉升 -> idx=10 选 [A, C]
    a_px = [100.0 + i * 2.0 for i in range(20)]
    b_px = [100.0 + i * 2.0 if i <= 6 else 108.0 for i in range(20)]
    c_px = [100.0 + i * 0.2 if i <= 6 else 101.2 + (i - 6) * 4.0 for i in range(20)]
    pm = {
        "A": _make_ohlcv(dates, a_px, a_px),
        "B": _make_ohlcv(dates, b_px, b_px),
        "C": _make_ohlcv(dates, c_px, c_px),
    }

    res = run_rotation_backtest(
        pm,
        symbols=["A", "B", "C"],
        lookback=5,
        rebalance_days=5,
        use_cash_filter=True,
        switch_buffer=0.0,
        stop_loss=None,
        commission=0.001,
        cash=100_000.0,
        top_k=2,
    )

    # 第一个调仓日 (Open[6]) 应买入 A+B；第二个调仓日 (Open[11]) 应换为 A+C
    assert res["holdings"].iloc[1] == "A+B"
    assert res["holdings"].iloc[6] == "A+C"

    swap_trades = [t for t in res["trades"] if t["date"] == dates[11].strftime("%Y-%m-%d")]
    assert len(swap_trades) == 1
    assert "B" in swap_trades[0]["from_symbol"]
    assert "C" in swap_trades[0]["to_symbol"]
    # 仅半仓 B 卖出 + 半仓 C 买入，总手续费约 100_000 * 0.5 * 2 * 0.001 ≈ 100，远小于全仓双边 ~200
    assert swap_trades[0]["fee"] < 125.0


def test_topk_2_fixed_slot_cash_filter() -> None:
    """验证 top_k=2 且只有 1 只 ETF 动量 > 0 时，采用固定槽位 50% 持仓 + 50% CASH。"""
    dates = pd.bdate_range("2024-01-01", periods=16)
    a_px = [100.0 + i * 2.0 for i in range(16)]  # 稳定上涨，动量 > 0
    b_px = [100.0 - i * 1.5 for i in range(16)]  # 持续下跌，动量 < 0
    c_px = [100.0 - i * 2.0 for i in range(16)]  # 持续下跌，动量 < 0
    pm = {
        "A": _make_ohlcv(dates, a_px, a_px),
        "B": _make_ohlcv(dates, b_px, b_px),
        "C": _make_ohlcv(dates, c_px, c_px),
    }

    res = run_rotation_backtest(
        pm,
        symbols=["A", "B", "C"],
        lookback=5,
        rebalance_days=5,
        use_cash_filter=True,
        stop_loss=None,
        commission=0.0,
        cash=100_000.0,
        top_k=2,
    )

    # 从首个调仓成交日起应全部为 A+CASH
    assert all(h == "A+CASH" for h in res["holdings"][1:])
    # 50% 槽位空仓，日均现金占比应在 40% ~ 55% 之间（而非 0%）
    assert 40.0 <= res["metrics"]["空仓占比 [%]"] <= 55.0
    # 组合收益应约为纯持有 A 的一半（绝非 100% 集中到 A）
    a_ret = (a_px[-1] / a_px[6] - 1.0) * 100.0
    assert res["metrics"]["Return [%]"] < a_ret * 0.65
    assert res["metrics"]["Return [%]"] > a_ret * 0.35


def test_topk_2_independent_slot_stop_loss() -> None:
    """验证 top_k=2 中仅 1 个槽位触发硬止损时，另一只不受影响；hold_cash vs substitute_next 正确分流。"""
    dates = pd.bdate_range("2024-01-01", periods=16)
    # idx=5 信号日：B 涨幅最大，A 第二，C 第三 (均 > 0) -> Open[6] 买入 A 与 B
    # idx=7 收盘：B 相对 Open[6] 暴跌 > 10% 触发 -5% 止损，而 A 继续上涨
    a_px = [100.0 + i * 1.5 for i in range(16)]
    b_px = [100.0 + i * 2.5 if i <= 6 else 95.0 for i in range(16)]
    c_px = [100.0 + i * 1.0 for i in range(16)]
    pm = {
        "A": _make_ohlcv(dates, a_px, a_px),
        "B": _make_ohlcv(dates, b_px, b_px),
        "C": _make_ohlcv(dates, c_px, c_px),
    }

    res_a = run_rotation_backtest(
        pm,
        symbols=["A", "B", "C"],
        lookback=5,
        rebalance_days=20,
        use_cash_filter=True,
        stop_loss=0.05,
        stop_loss_action="hold_cash",
        commission=0.0,
        cash=100_000.0,
        top_k=2,
    )
    # aligned index: 0=dates[5], 1=dates[6] (买入 A+B), 2=dates[7] (B止损信号), 3=dates[8] (B卖出->A+CASH)
    assert res_a["holdings"].iloc[1] == "A+B"
    assert res_a["holdings"].iloc[3] == "A+CASH"
    assert res_a["metrics"]["止损触发次数"] == 1

    res_b = run_rotation_backtest(
        pm,
        symbols=["A", "B", "C"],
        lookback=5,
        rebalance_days=20,
        use_cash_filter=True,
        stop_loss=0.05,
        stop_loss_action="substitute_next",
        commission=0.0,
        cash=100_000.0,
        top_k=2,
    )
    assert res_b["holdings"].iloc[1] == "A+B"
    # 次日开盘仅 B 被替补为 C，A 继续原封不动留在持仓中
    assert res_b["holdings"].iloc[3] == "A+C"
    assert res_b["metrics"]["止损触发次数"] == 1
    sl_trades = [t for t in res_b["trades"] if "止损" in t["action"]]
    assert len(sl_trades) == 1
    assert "B" in sl_trades[0]["from_symbol"]
    assert sl_trades[0]["to_symbol"] == "C"


def test_defense_backwards_compatibility_with_defaults() -> None:
    """验证 safe_haven_symbol=None 与 weighting_method='equal' 与缺省调用 100% 一致。"""
    from src.rotation import load_rotation_universe

    price_map, _ = load_rotation_universe(symbols=["510300", "518880", "513100"], demo=True)
    res_omitted = run_rotation_backtest(
        price_map,
        symbols=["510300", "518880", "513100"],
        lookback=20,
        rebalance_days=20,
        top_k=2,
        stop_loss=0.05,
        commission=0.001,
        cash=100_000.0,
    )
    res_explicit = run_rotation_backtest(
        price_map,
        symbols=["510300", "518880", "513100"],
        lookback=20,
        rebalance_days=20,
        top_k=2,
        stop_loss=0.05,
        commission=0.001,
        cash=100_000.0,
        safe_haven_symbol=None,
        weighting_method="equal",
        vol_window=20,
    )
    assert np.allclose(res_omitted["equity"], res_explicit["equity"])
    assert res_omitted["holdings"].tolist() == res_explicit["holdings"].tolist()
    assert res_omitted["metrics"] == res_explicit["metrics"]


def test_safe_haven_treasury_etf_tracks_yield_fees_and_no_stop_loss() -> None:
    """验证全员下跌切入国债避险精确跟踪国债收益、真实扣费，且国债急跌不触发进攻硬止损。"""
    dates = pd.bdate_range("2024-01-01", periods=16)
    a_px = [100.0 - i * 1.0 for i in range(16)]
    b_px = [100.0 - i * 1.2 for i in range(16)]
    # 模拟国债稳步上涨，但在第 12 天故意制造 -10% 急跌（检验绝不触发 5% 进攻硬止损）
    h_px = [100.0 + i * 0.5 for i in range(16)]
    h_px[12] = 95.0
    pm = {
        "A": _make_ohlcv(dates, a_px, a_px),
        "B": _make_ohlcv(dates, b_px, b_px),
        "H": _make_ohlcv(dates, h_px, h_px),
    }

    res = run_rotation_backtest(
        pm,
        symbols=["A", "B"],
        lookback=5,
        rebalance_days=5,
        top_k=2,
        use_cash_filter=True,
        stop_loss=0.05,
        stop_loss_action="hold_cash",
        commission=0.001,
        cash=100_000.0,
        safe_haven_symbol="H",
        weighting_method="equal",
    )

    # Open[6] 建仓 100% 买入 H；后续全程持有 H 且零止损触发
    assert all(h == "H" for h in res["holdings"].iloc[1:])
    assert res["metrics"]["止损触发次数"] == 0
    assert res["metrics"]["防守/避险占比 [%]"] == pytest.approx(100.0, abs=1e-6)
    # 建仓扣一次单边买入费，且连续两期同持 H 不重复换手（零额外手续费）
    expected_buy_fee = 100_000.0 - 100_000.0 / 1.001
    assert res["metrics"]["累计手续费 [$]"] == pytest.approx(expected_buy_fee, abs=0.05)
    # 期末净值严格等于 (100_000 / 1.001) * (H_close[-1] / H_open[6])
    expected_final = (100_000.0 / 1.001) * (h_px[-1] / h_px[6])
    assert res["metrics"]["Equity Final [$]"] == pytest.approx(expected_final, rel=1e-4)


def test_inv_vol_weighting_ratio_and_zero_lookahead() -> None:
    """验证波动率倒数加权比例严格匹配 1/sigma_t，且篡改 t+1 收盘之后的数据不影响 t+1 开盘权重。"""
    dates = pd.bdate_range("2024-01-01", periods=16)
    # idx=0..10：A 低波稳健上行；B 高波大幅震荡上行；均正动量
    a_close = [100.0, 100.4, 100.8, 101.2, 101.6, 102.0, 102.4, 102.8, 103.2, 103.6, 104.0, 114.4, 115.0, 115.5, 116.0, 116.5]
    a_open = list(a_close)
    a_open[11] = 104.0  # idx=11 当日 A 涨 +10% (Close[11]/Open[11] = 1.10)

    b_close = [100.0, 103.5, 99.5, 104.5, 99.8, 105.0, 100.2, 105.5, 100.5, 105.8, 106.0, 106.0, 106.5, 107.0, 107.5, 108.0]
    b_open = list(b_close)
    b_open[11] = 106.0  # idx=11 当日 B 零涨跌 (Close[11]/Open[11] = 1.00)

    pm_clean = {
        "A": _make_ohlcv(dates, a_open, a_close),
        "B": _make_ohlcv(dates, b_open, b_close),
    }

    res = run_rotation_backtest(
        pm_clean,
        symbols=["A", "B"],
        lookback=10,
        rebalance_days=10,
        top_k=2,
        use_cash_filter=True,
        stop_loss=None,
        commission=0.0,
        cash=100_000.0,
        weighting_method="inv_vol",
        vol_window=10,
    )

    # 计算截至 idx=10 收盘的真实样本波动率 ddof=1
    sigma_a = pd.Series(a_close[:11]).pct_change().iloc[1:11].std(ddof=1)
    sigma_b = pd.Series(b_close[:11]).pct_change().iloc[1:11].std(ddof=1)
    expected_w_a = (1.0 / sigma_a) / (1.0 / sigma_a + 1.0 / sigma_b)
    assert expected_w_a > 0.75

    # aligned[0]=idx 10 (空仓), aligned[1]=idx 11 (Open[11]建仓)
    day11_ret = float(res["equity"].iloc[1]) / 100_000.0 - 1.0
    actual_w_a = day11_ret / 0.10
    assert actual_w_a == pytest.approx(expected_w_a, abs=1e-5)

    # 篡改 idx=11 收盘及之后的 B 价格为剧烈暴跌，重跑时 idx=11 开盘买入权重应丝毫不变（零未来函数）
    b_tampered_close = list(b_close)
    b_tampered_close[12:] = [70.0, 130.0, 65.0, 140.0]
    pm_tampered = {
        "A": _make_ohlcv(dates, a_open, a_close),
        "B": _make_ohlcv(dates, b_open, b_tampered_close),
    }
    res_tampered = run_rotation_backtest(
        pm_tampered,
        symbols=["A", "B"],
        lookback=10,
        rebalance_days=10,
        top_k=2,
        use_cash_filter=True,
        stop_loss=None,
        commission=0.0,
        cash=100_000.0,
        weighting_method="inv_vol",
        vol_window=10,
    )
    assert float(res_tampered["equity"].iloc[1]) == pytest.approx(float(res["equity"].iloc[1]), abs=1e-8)


def test_topk_2_single_winner_fixed_slot_with_safe_haven() -> None:
    """验证 top_k=2 + inv_vol 且仅 1 只正动量时，严格执行 50% 进攻 + 50% 国债避险。"""
    dates = pd.bdate_range("2024-01-01", periods=15)
    a_open = [100.0 + i * 1.0 for i in range(15)]
    a_close = list(a_open)
    a_close[6] = a_open[6] * 1.20  # Open[6] 买入当天 A 涨 +20%

    b_px = [100.0 - i * 1.5 for i in range(15)]  # 负动量被过滤
    h_open = [100.0 + i * 0.1 for i in range(15)]
    h_close = list(h_open)
    h_close[6] = h_open[6] * 1.04  # Open[6] 买入当天 H 涨 +4%

    pm = {
        "A": _make_ohlcv(dates, a_open, a_close),
        "B": _make_ohlcv(dates, b_px, b_px),
        "H": _make_ohlcv(dates, h_open, h_close),
    }
    res = run_rotation_backtest(
        pm,
        symbols=["A", "B"],
        lookback=5,
        rebalance_days=5,
        top_k=2,
        use_cash_filter=True,
        stop_loss=None,
        commission=0.0,
        cash=100_000.0,
        safe_haven_symbol="H",
        weighting_method="inv_vol",
        vol_window=5,
    )

    assert res["holdings"].iloc[1] == "A+H"
    # 若 50% A (+20%) + 50% H (+4%)，aligned[1] (idx=6) 总净值严格等于 112_000.0
    assert float(res["equity"].iloc[1]) == pytest.approx(112_000.0, abs=1e-4)
    assert 40.0 <= res["metrics"]["防守/避险占比 [%]"] <= 55.0
