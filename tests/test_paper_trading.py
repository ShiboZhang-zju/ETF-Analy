"""本地 ETF 模拟盘与实盘信号系统离线单元测试（使用 tmp_path 与合成行情，不污染默认账本）。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import paper_trader
from src.paper_trading import (
    calc_trade_commission,
    execute_orders,
    generate_signal,
    get_paper_status,
    init_paper_account,
    load_paper_state,
)


def _make_df(dates: pd.DatetimeIndex, opens: list[float], closes: list[float]) -> pd.DataFrame:
    o = np.array(opens, dtype=float)
    c = np.array(closes, dtype=float)
    return pd.DataFrame(
        {
            "Open": o,
            "High": np.maximum(o, c) * 1.005,
            "Low": np.minimum(o, c) * 0.995,
            "Close": c,
            "Volume": np.full(len(dates), 1_000_000.0),
        },
        index=dates,
    )


def _patch_loaders(monkeypatch, hfq_map: dict[str, pd.DataFrame], raw_map: dict[str, pd.DataFrame]) -> None:
    """将 src.data_loader 与 src.paper_trading 中的行情读取替换为内存构造行情。"""

    def fake_hfq(symbol: str, **kwargs):
        return hfq_map[symbol].copy(), None, True

    def fake_raw(symbol: str, **kwargs):
        return raw_map[symbol].copy(), None, True

    monkeypatch.setattr("src.paper_trading.load_etf_data", fake_hfq)
    monkeypatch.setattr("src.paper_trading.load_unadjusted_etf_data", fake_raw)


def test_paper_init_and_overwrite_protection(tmp_path, monkeypatch) -> None:
    """验证 init 创建全套账本文件、1/N 影子账户及防误覆盖机制。"""
    dates = pd.bdate_range("2025-01-01", periods=30)
    raw_map = {
        "510300": _make_df(dates, [4.0] * 30, [4.0] * 30),
        "518880": _make_df(dates, [6.0] * 30, [6.0] * 30),
        "513100": _make_df(dates, [1.5] * 30, [1.5] * 30),
    }
    _patch_loaders(monkeypatch, raw_map, raw_map)

    acc_dir = tmp_path / "paper_acc"
    res = init_paper_account(
        cash=30_000.0,
        commission=0.0001,
        min_commission=5.0,
        account_dir=acc_dir,
        data_dir=tmp_path,
    )
    assert res["init_date"] == dates[-1].strftime("%Y-%m-%d")
    assert (acc_dir / "state.json").exists()
    assert (acc_dir / "trades.csv").exists()
    assert (acc_dir / "nav_history.csv").exists()

    state = load_paper_state(acc_dir)
    assert state["cash"] == 30_000.0
    assert state["benchmark"]["positions"]["510300"]["shares"] == pytest.approx(10_000.0 / 4.0)
    assert state["benchmark"]["positions"]["518880"]["shares"] == pytest.approx(10_000.0 / 6.0)
    assert state["benchmark"]["positions"]["513100"]["shares"] == pytest.approx(10_000.0 / 1.5)

    # 未传 --force 严禁覆盖
    with pytest.raises(FileExistsError, match="--force"):
        init_paper_account(cash=50_000.0, account_dir=acc_dir, data_dir=tmp_path)

    # 显式 force=True 允许重置
    init_paper_account(cash=50_000.0, account_dir=acc_dir, data_dir=tmp_path, force=True)
    assert load_paper_state(acc_dir)["cash"] == 50_000.0


def test_paper_signal_hfq_scores_deadband_lots_and_qdii_warning(tmp_path, monkeypatch) -> None:
    """验证信号严格用 hfq 计算、不复权价格按 100 股向下取整、513100 触发溢价提醒及 5% 防抖带拦截。"""
    dates = pd.bdate_range("2025-01-01", periods=25)
    # 510300: 不复权 Close 停留在 4.00，但 hfq 因分红连续上涨 +25%（验证信号看 hfq 而非 raw！）
    hfq_300 = [4.0 + i * 0.04 for i in range(25)]
    raw_300 = [4.0] * 25
    # 513100 (QDII): hfq 与 raw 均上涨，触发入选与溢价高亮提醒
    hfq_ndx = [1.50 + i * 0.015 + (0.01 if i % 2 == 0 else -0.005) for i in range(25)]
    raw_ndx = list(hfq_ndx)
    # 518880: 持续下跌负动量，淘汰出局
    hfq_gld = [6.0 - i * 0.03 for i in range(25)]
    raw_gld = list(hfq_gld)

    hfq_map = {
        "510300": _make_df(dates, hfq_300, hfq_300),
        "518880": _make_df(dates, hfq_gld, hfq_gld),
        "513100": _make_df(dates, hfq_ndx, hfq_ndx),
    }
    raw_map = {
        "510300": _make_df(dates, raw_300, raw_300),
        "518880": _make_df(dates, raw_gld, raw_gld),
        "513100": _make_df(dates, raw_ndx, raw_ndx),
    }
    _patch_loaders(monkeypatch, hfq_map, raw_map)

    acc_dir = tmp_path / "acc_sig"
    init_paper_account(cash=20_000.0, account_dir=acc_dir, data_dir=tmp_path)

    sig = generate_signal(account_dir=acc_dir, refresh=False, data_dir=tmp_path)
    assert sig["deadband_triggered"] is False
    assert "513100" in sig["qdii_alerts"]

    orders = sig["pending_orders"]
    assert len(orders) == 2
    assert {o["symbol"] for o in orders} == {"510300", "513100"}
    for o in orders:
        assert o["side"] == "BUY"
        assert o["shares"] >= 100
        assert o["shares"] % 100 == 0
    # 510300 使用不复权价格 4.00 估算手数
    order_300 = next(o for o in orders if o["symbol"] == "510300")
    assert order_300["est_price"] == pytest.approx(4.0, abs=1e-4)

    # 构造“已按近似目标权重持仓”场景，验证 |target_weight - cur_weight| < 5% 命中防抖带
    state = load_paper_state(acc_dir)
    target_map = {r["symbol"]: r["target_weight_pct"] / 100.0 for r in sig["rankings"]}
    total_cap = 20_000.0
    w_300 = target_map["510300"]
    w_ndx = target_map["513100"]
    px_300 = raw_300[-1]
    px_ndx = raw_ndx[-1]
    sh_300 = int((total_cap * w_300) / px_300)
    sh_ndx = int((total_cap * w_ndx) / px_ndx)
    used_cash = sh_300 * px_300 + sh_ndx * px_ndx
    state["positions"] = {
        "510300": {"shares": float(sh_300), "avg_cost": px_300},
        "513100": {"shares": float(sh_ndx), "avg_cost": px_ndx},
    }
    state["cash"] = round(total_cap - used_cash, 2)
    state["pending_orders"] = []
    from src.paper_trading import save_paper_state

    save_paper_state(state, acc_dir)

    sig_db = generate_signal(account_dir=acc_dir, refresh=False, data_dir=tmp_path)
    assert sig_db["deadband_triggered"] is True
    assert sig_db["max_weight_diff_pct"] < 5.0
    assert sig_db["pending_orders"] == []


def test_paper_execute_prevents_lookahead_skip_min_comm_and_idempotent(tmp_path, monkeypatch) -> None:
    """验证严禁同日偷跑、先卖后买现金守恒、--skip/--price/min_commission 与重复执行幂等性。"""
    dates = pd.bdate_range("2025-01-01", periods=25)
    up_a = [4.0 + i * 0.04 for i in range(25)]
    dn_b = [6.0 - i * 0.04 for i in range(25)]
    up_c = [1.5 + i * 0.02 for i in range(25)]
    hfq_map = {
        "510300": _make_df(dates, up_a, up_a),
        "518880": _make_df(dates, dn_b, dn_b),
        "513100": _make_df(dates, up_c, up_c),
    }
    raw_map = dict(hfq_map)
    _patch_loaders(monkeypatch, hfq_map, raw_map)

    acc_dir = tmp_path / "acc_exec"
    init_paper_account(cash=1_000.0, commission=0.0001, min_commission=5.0, account_dir=acc_dir, data_dir=tmp_path)

    # 先人工写入一笔已有 518880 持仓，验证“先卖后买”：只有先卖出 518880 才能凑够现金买入 510300
    state = load_paper_state(acc_dir)
    state["positions"] = {"518880": {"shares": 2000.0, "avg_cost": 5.2}}
    state["cash"] = 200.0
    from src.paper_trading import save_paper_state

    save_paper_state(state, acc_dir)

    sig = generate_signal(account_dir=acc_dir, refresh=False, data_dir=tmp_path)
    assert any(o["side"] == "SELL" and o["symbol"] == "518880" for o in sig["pending_orders"])
    assert any(o["side"] == "BUY" and o["symbol"] == "510300" for o in sig["pending_orders"])
    assert any(o["side"] == "BUY" and o["symbol"] == "513100" for o in sig["pending_orders"])

    # 1) 尚未到信号日之后的下一交易日，自动模式必须拒绝偷跑成交
    with pytest.raises(RuntimeError, match="偷跑"):
        execute_orders(account_dir=acc_dir, refresh=False, data_dir=tmp_path)

    # 2) 使用手动 --price + --skip 513100 执行（同时验证最低 5 元佣金）
    res_exec = execute_orders(
        account_dir=acc_dir,
        price_overrides={"518880": 5.10, "510300": 4.96},
        skip_symbols=["513100"],
        exec_date="2025-02-06",
        refresh=False,
        data_dir=tmp_path,
    )
    assert res_exec["executed"] is True
    assert len(res_exec["skipped_trades"]) == 1
    assert res_exec["skipped_trades"][0]["symbol"] == "513100"
    assert res_exec["skipped_trades"][0]["reason"] == "skipped_by_user"

    # 验证佣金核算（min_commission = 5.0）且卖出在先买入在后现金守恒不透支
    assert res_exec["cash"] >= 0.0
    trades_df = pd.read_csv(acc_dir / "trades.csv", dtype={"symbol": str})
    assert trades_df.iloc[0]["side"] == "SELL"
    assert trades_df.iloc[0]["symbol"] == "518880"
    assert trades_df.iloc[0]["commission"] == pytest.approx(calc_trade_commission(2000 * 5.10, 0.0001, 5.0))
    assert "skipped_by_user" in trades_df["reason"].values

    buy_300 = trades_df[(trades_df["side"] == "BUY") & (trades_df["symbol"] == "510300")].iloc[0]
    assert buy_300["commission"] == pytest.approx(5.0)

    # 3) 重复执行幂等性：pending_orders 已清空，不重复下单不扣费
    res_repeat = execute_orders(account_dir=acc_dir, refresh=False, data_dir=tmp_path)
    assert res_repeat["executed"] is False
    assert load_paper_state(acc_dir)["cash"] == pytest.approx(res_exec["cash"], abs=1e-4)

    # 4) 验证自动模式（次日开盘价存在时严格按 Open[T+1] 成交）
    acc_auto = tmp_path / "acc_auto"
    init_paper_account(cash=20_000.0, commission=0.0001, min_commission=0.0, account_dir=acc_auto, data_dir=tmp_path)
    generate_signal(account_dir=acc_auto, refresh=False, data_dir=tmp_path)

    dates_ext = pd.bdate_range("2025-01-01", periods=26)
    ext_map = {
        "510300": _make_df(dates_ext, up_a + [4.50], up_a + [4.60]),
        "518880": _make_df(dates_ext, dn_b + [4.90], dn_b + [4.95]),
        "513100": _make_df(dates_ext, up_c + [2.20], up_c + [2.25]),
    }
    _patch_loaders(monkeypatch, ext_map, ext_map)
    auto_res = execute_orders(account_dir=acc_auto, refresh=False, data_dir=tmp_path)
    assert auto_res["executed"] is True
    assert auto_res["exec_date"] == dates_ext[-1].strftime("%Y-%m-%d")
    auto_trades = pd.read_csv(acc_auto / "trades.csv", dtype={"symbol": str})
    row_a = auto_trades[auto_trades["symbol"] == "510300"].iloc[0]
    assert row_a["price"] == pytest.approx(4.50, abs=1e-4)


def test_paper_status_nav_drawdown_and_benchmark_alpha(tmp_path, monkeypatch) -> None:
    """验证 status 盯市收益、回撤计算及 1/N 影子账户对比（含 CLI 调用）。"""
    dates = pd.bdate_range("2025-01-01", periods=25)
    up_a = [4.0 + i * 0.04 for i in range(25)]
    dn_b = [6.0 - i * 0.04 for i in range(25)]
    up_c = [2.0 + i * 0.02 for i in range(25)]
    base_map = {
        "510300": _make_df(dates, up_a, up_a),
        "518880": _make_df(dates, dn_b, dn_b),
        "513100": _make_df(dates, up_c, up_c),
    }
    _patch_loaders(monkeypatch, base_map, base_map)

    acc_dir = tmp_path / "acc_status"
    status_md = tmp_path / "paper_status.md"

    assert paper_trader.main(["init", "--account-dir", str(acc_dir), "--data-dir", str(tmp_path), "--cash", "20000"]) == 0
    assert paper_trader.main(["signal", "--account-dir", str(acc_dir), "--data-dir", str(tmp_path), "--no-refresh"]) == 0

    # 新交易日大涨 -> 记录高点净值
    dates_rally = pd.bdate_range("2025-01-01", periods=26)
    rally_map = {
        "510300": _make_df(dates_rally, up_a + [up_a[-1]], up_a + [up_a[-1] * 1.10]),
        "518880": _make_df(dates_rally, dn_b + [dn_b[-1]], dn_b + [dn_b[-1] * 0.98]),
        "513100": _make_df(dates_rally, up_c + [up_c[-1]], up_c + [up_c[-1] * 1.08]),
    }
    _patch_loaders(monkeypatch, rally_map, rally_map)
    assert paper_trader.main(["execute", "--account-dir", str(acc_dir), "--data-dir", str(tmp_path), "--no-refresh"]) == 0
    st1 = get_paper_status(account_dir=acc_dir, refresh=False, data_dir=tmp_path, output_md_path=status_md)
    assert st1["summary"]["return_pct"] > 0.0
    assert st1["summary"]["alpha_pct"] > 0.0

    # 次日回调 -> 验证历史最大回撤更新且报告生成
    dates_drop = pd.bdate_range("2025-01-01", periods=27)
    drop_map = {
        "510300": _make_df(dates_drop, up_a + [up_a[-1], up_a[-1] * 1.02], up_a + [up_a[-1] * 1.10, up_a[-1] * 0.99]),
        "518880": _make_df(dates_drop, dn_b + [dn_b[-1], dn_b[-1]], dn_b + [dn_b[-1] * 0.98, dn_b[-1] * 0.97]),
        "513100": _make_df(dates_drop, up_c + [up_c[-1], up_c[-1] * 1.01], up_c + [up_c[-1] * 1.08, up_c[-1] * 0.98]),
    }
    _patch_loaders(monkeypatch, drop_map, drop_map)
    st2 = get_paper_status(account_dir=acc_dir, refresh=False, data_dir=tmp_path, output_md_path=status_md)
    assert st2["summary"]["max_drawdown_pct"] < 0.0
    assert st2["summary"]["trade_count"] == 2
    assert status_md.exists()


def test_paper_daily_multi_day_catchup_and_idempotency(tmp_path, monkeypatch) -> None:
    """验证停机多日后 daily 逐日按 T+1 Open 补登、满 5 日自动调仓、零未来函数及幂等性。"""
    from src.paper_trading import run_daily_simulation

    dates_init = pd.bdate_range("2025-01-01", periods=25)
    # 前 25 天：510300 & 513100 上涨，518880 小幅下跌（给 a0 加入正常日内波动，避免 inv_vol 将高波新标的压到不足 1 手）
    a0 = [4.0 + i * 0.04 + (0.04 if i % 2 == 0 else -0.02) for i in range(25)]
    b0 = [2.5 - i * 0.015 for i in range(25)]
    c0 = [2.0 + i * 0.03 for i in range(25)]
    init_map = {
        "510300": _make_df(dates_init, a0, a0),
        "518880": _make_df(dates_init, b0, b0),
        "513100": _make_df(dates_init, c0, c0),
    }
    _patch_loaders(monkeypatch, init_map, init_map)

    acc_dir = tmp_path / "acc_daily"
    init_res = init_paper_account(cash=30_000.0, commission=0.0001, account_dir=acc_dir, data_dir=tmp_path)
    assert init_res["init_date"] == dates_init[-1].strftime("%Y-%m-%d")

    # 停机 7 个交易日（D1..D7）：
    # D1(idx=25) 继续保持 510300/513100 领涨 -> D1 收盘首次出单买入 [510300, 513100] -> D2(idx=26) 开盘成交
    # D2..D6(idx=26..30): 518880 强势反超，513100 回落 -> 满5日于 D6 收盘出单换仓 [510300, 518880] -> D7(idx=31) 开盘成交
    dates_ext = pd.bdate_range("2025-01-01", periods=32)
    a_ext = a0 + [a0[-1] + j * 0.05 + (0.04 if j % 2 == 0 else -0.02) for j in range(1, 8)]
    b_ext = b0 + [b0[-1]] + [b0[-1] + j * 0.14 for j in range(1, 7)]
    c_ext = c0 + [c0[-1] + 0.05] + [c0[-1] - j * 0.12 for j in range(1, 7)]
    ext_map = {
        "510300": _make_df(dates_ext, a_ext, a_ext),
        "518880": _make_df(dates_ext, b_ext, b_ext),
        "513100": _make_df(dates_ext, c_ext, c_ext),
    }
    _patch_loaders(monkeypatch, ext_map, ext_map)

    res1 = run_daily_simulation(account_dir=acc_dir, refresh=False, data_dir=tmp_path)
    assert res1["up_to_date"] is False
    assert len(res1["processed_dates"]) == 7
    assert res1["processed_dates"][0] == dates_ext[25].strftime("%Y-%m-%d")
    assert res1["processed_dates"][-1] == dates_ext[-1].strftime("%Y-%m-%d")

    trades_df = pd.read_csv(acc_dir / "trades.csv", dtype={"symbol": str})
    # D2(idx=26) 买入 510300 & 513100；D7(idx=31) 卖出 513100 并买入 518880
    d2_str = dates_ext[26].strftime("%Y-%m-%d")
    d7_str = dates_ext[31].strftime("%Y-%m-%d")
    assert set(trades_df[trades_df["date"] == d2_str]["symbol"]) == {"510300", "513100"}
    assert any((trades_df["date"] == d7_str) & (trades_df["side"] == "SELL") & (trades_df["symbol"] == "513100"))
    assert any((trades_df["date"] == d7_str) & (trades_df["side"] == "BUY") & (trades_df["symbol"] == "518880"))
    # 验证 D2 成交价严格等于 idx=26 的 Open（零未来函数）
    d2_a_price = float(trades_df[(trades_df["date"] == d2_str) & (trades_df["symbol"] == "510300")]["price"].iloc[0])
    assert d2_a_price == pytest.approx(a_ext[26], abs=1e-4)

    nav_df = pd.read_csv(acc_dir / "nav_history.csv")
    assert len(nav_df) == 8  # init 1 行 + 补登 7 行，逐日完整无重无漏
    assert nav_df["date"].is_unique
    assert (acc_dir / "daily.log").exists()

    # 幂等性验证：同一天再次调用 daily，必须零交易、零新增净值行、余额一致
    cash_before = load_paper_state(acc_dir)["cash"]
    res2 = run_daily_simulation(account_dir=acc_dir, refresh=False, data_dir=tmp_path)
    assert res2["up_to_date"] is True
    assert res2["processed_dates"] == []
    assert res2["trades_executed"] == []
    assert len(pd.read_csv(acc_dir / "nav_history.csv")) == 8
    assert load_paper_state(acc_dir)["cash"] == pytest.approx(cash_before, abs=1e-6)
    assert paper_trader.main(["daily", "--account-dir", str(acc_dir), "--data-dir", str(tmp_path), "--no-refresh"]) == 0


def test_paper_web_api_endpoints(tmp_path, monkeypatch) -> None:
    """验证 /api/paper/status -> /api/paper/init -> /api/paper/daily 全流程接口结构。"""
    from fastapi.testclient import TestClient
    from src.web_api import app

    paper_dir = tmp_path / "web_paper"
    out_dir = tmp_path / "web_out"
    monkeypatch.setattr("src.web_api.PAPER_ACCOUNT_DIR", paper_dir)
    monkeypatch.setattr("src.web_api.OUTPUT_DIR", out_dir)
    monkeypatch.setattr("src.web_api.DATA_DIR", tmp_path)

    dates0 = pd.bdate_range("2025-01-01", periods=25)
    a0 = [4.0 + i * 0.04 for i in range(25)]
    b0 = [6.0 - i * 0.03 for i in range(25)]
    c0 = [2.0 + i * 0.03 for i in range(25)]
    map0 = {
        "510300": _make_df(dates0, a0, a0),
        "518880": _make_df(dates0, b0, b0),
        "513100": _make_df(dates0, c0, c0),
    }
    _patch_loaders(monkeypatch, map0, map0)

    client = TestClient(app)

    # 1) 未初始化状态
    r_uninit = client.get("/api/paper/status")
    assert r_uninit.status_code == 200
    assert r_uninit.json()["initialized"] is False

    # 2) 初始化模拟盘
    r_init = client.post("/api/paper/init", json={"cash": 20000, "commission": 0.0001, "demo": False})
    assert r_init.status_code == 200
    p_init = r_init.json()
    assert p_init["initialized"] is True
    assert p_init["summary"]["total_asset"] == 20000.0
    assert len(p_init["nav_history"]) == 1

    # 3) 新增 2 个交易日并触发 POST /api/paper/daily
    dates2 = pd.bdate_range("2025-01-01", periods=27)
    a2 = a0 + [a0[-1] + 0.05, a0[-1] + 0.12]
    b2 = b0 + [b0[-1] - 0.03, b0[-1] - 0.05]
    c2 = c0 + [c0[-1] + 0.04, c0[-1] + 0.08]
    map2 = {
        "510300": _make_df(dates2, a2, a2),
        "518880": _make_df(dates2, b2, b2),
        "513100": _make_df(dates2, c2, c2),
    }
    _patch_loaders(monkeypatch, map2, map2)

    r_daily = client.post("/api/paper/daily")
    assert r_daily.status_code == 200
    p_daily = r_daily.json()
    assert p_daily["initialized"] is True
    assert len(p_daily["daily_result"]["processed_dates"]) == 2
    assert len(p_daily["nav_history"]) == 3
    assert p_daily["summary"]["trade_count"] >= 1
    assert len(p_daily["holdings"]) >= 1

    # 4) 再次 GET /api/paper/status 返回最新持久化状态
    r_status = client.get("/api/paper/status")
    assert r_status.status_code == 200
    assert r_status.json()["summary"]["as_of_date"] == dates2[-1].strftime("%Y-%m-%d")
