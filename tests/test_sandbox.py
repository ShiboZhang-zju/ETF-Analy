"""离线单元测试（使用合成 OHLCV 数据，不依赖外网）。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_loader import (
    REQUIRED_COLUMNS,
    generate_demo_ohlcv,
    load_etf_data,
    standardize_ohlcv,
)
from src.experiments import (
    run_experiment_a_stop_loss,
    run_experiment_b_commission,
    run_experiment_c_oos,
    split_train_test,
)
from src.report import generate_markdown_report, save_baseline_plot
from src.strategies import run_strategy_backtest
from src.web_api import app


def test_standardize_ohlcv_handles_tz_nan_unsorted_and_extra_cols() -> None:
    """测试带时区、乱序、缺失行及多余列的数据能正确清洗。"""
    dates = pd.to_datetime(
        ["2024-01-04", "2024-01-02", "2024-01-03", "2024-01-05"]
    ).tz_localize("America/New_York")
    raw = pd.DataFrame(
        {
            "Open": [103.0, 100.0, np.nan, 105.0],
            "High": [104.0, 101.0, 102.0, 106.0],
            "Low": [102.0, 99.0, 100.0, 104.0],
            "Close": [103.5, 100.5, 101.5, 105.5],
            "Volume": [1000, 1200, 1100, 1300],
            "Dividends": [0.0, 0.0, 0.0, 0.0],
        },
        index=dates,
    )

    cleaned = standardize_ohlcv(raw)
    assert list(cleaned.columns) == REQUIRED_COLUMNS
    assert cleaned.index.tz is None
    assert cleaned.index.is_monotonic_increasing
    assert len(cleaned) == 3  # 含 NaN 的 2024-01-03 被剔除
    assert list(cleaned.index.strftime("%Y-%m-%d")) == [
        "2024-01-02",
        "2024-01-04",
        "2024-01-05",
    ]


def test_standardize_ohlcv_handles_chinese_columns_and_multiindex() -> None:
    """测试中文列映射（akshare 风格）与 MultiIndex 列名拍平。"""
    cn_raw = pd.DataFrame(
        {
            "日期": ["2024-02-02", "2024-02-01"],
            "开盘": [3.50, 3.40],
            "最高": [3.55, 3.45],
            "最低": [3.48, 3.38],
            "收盘": [3.52, 3.42],
            "成交量": [500000, 400000],
            "成交额": [1750000, 1360000],
        }
    )
    cn_cleaned = standardize_ohlcv(cn_raw)
    assert list(cn_cleaned.columns) == REQUIRED_COLUMNS
    assert cn_cleaned.index.is_monotonic_increasing
    assert cn_cleaned.loc[pd.Timestamp("2024-02-01"), "Close"] == pytest.approx(3.42)

    idx = pd.date_range("2024-03-01", periods=2, freq="B")
    mi_cols = pd.MultiIndex.from_tuples(
        [
            ("Open", "SPY"),
            ("High", "SPY"),
            ("Low", "SPY"),
            ("Close", "SPY"),
            ("Volume", "SPY"),
        ]
    )
    mi_raw = pd.DataFrame(
        [[500.0, 502.0, 499.0, 501.0, 10000], [501.0, 503.0, 500.0, 502.0, 11000]],
        index=idx,
        columns=mi_cols,
    )
    mi_cleaned = standardize_ohlcv(mi_raw)
    assert list(mi_cleaned.columns) == REQUIRED_COLUMNS
    assert len(mi_cleaned) == 2


def test_standardize_ohlcv_rejects_non_positive_prices() -> None:
    """测试非正价格应触发质量校验异常。"""
    idx = pd.date_range("2024-01-01", periods=2, freq="B")
    bad_df = pd.DataFrame(
        {
            "Open": [10.0, 0.0],
            "High": [11.0, 11.0],
            "Low": [9.0, 9.0],
            "Close": [10.5, 10.5],
            "Volume": [100, 100],
        },
        index=idx,
    )
    with pytest.raises(ValueError, match="非正值"):
        standardize_ohlcv(bad_df)


def test_load_etf_data_cache_and_refresh(tmp_path, monkeypatch) -> None:
    """测试本地 CSV 缓存命中与 --refresh 强制重新拉取。"""
    sample = generate_demo_ohlcv(periods=30)
    calls = {"count": 0}

    def fake_fetch(symbol: str, period: str = "5y", start=None, end=None):
        calls["count"] += 1
        return sample

    monkeypatch.setattr("src.data_loader._fetch_from_yfinance", fake_fetch)

    df1, path1, hit1 = load_etf_data(symbol="SPY", source="yfinance", data_dir=tmp_path)
    assert hit1 is False
    assert calls["count"] == 1
    assert path1 is not None and path1.exists()
    assert len(df1) == 30

    df2, _, hit2 = load_etf_data(symbol="SPY", source="yfinance", data_dir=tmp_path)
    assert hit2 is True
    assert calls["count"] == 1  # 未重复拉取
    assert len(df2) == 30

    df3, _, hit3 = load_etf_data(
        symbol="SPY", source="yfinance", refresh=True, data_dir=tmp_path
    )
    assert hit3 is False
    assert calls["count"] == 2
    assert len(df3) == 30


def test_strategy_golden_cross_and_hard_stop_loss() -> None:
    """构造先跌后涨再急跌的行情，验证金叉买入与硬止损触发早于死叉平仓。"""
    # 16 天缓慢阴跌 -> 6 天上涨（触发 3/15 金叉）-> 突然急跌 7%+ 后横盘再深跌
    # 横盘阶段 3 日均线仍高于 15 日均线（未死叉），因此仅止损组会提前平仓
    closes = (
        [100.0 - i * 0.5 for i in range(16)]  # 100.0 -> 92.5
        + [94.0, 97.0, 101.0, 105.0, 108.0, 110.0]
        + [97.0, 97.0, 97.0, 92.0, 88.0, 84.0, 80.0, 76.0]
    )
    dates = pd.bdate_range("2024-01-01", periods=len(closes))
    prices = np.array(closes, dtype=float)
    df = pd.DataFrame(
        {
            "Open": prices,
            "High": prices * 1.005,
            "Low": prices * 0.995,
            "Close": prices,
            "Volume": np.full(len(closes), 1_000_000.0),
        },
        index=dates,
    )

    _, stats_sl = run_strategy_backtest(
        df, fast_window=3, slow_window=15, stop_loss=0.05, commission=0.0
    )
    _, stats_no_sl = run_strategy_backtest(
        df, fast_window=3, slow_window=15, stop_loss=None, commission=0.0
    )

    trades_sl = stats_sl["_trades"]
    trades_no_sl = stats_no_sl["_trades"]

    assert len(trades_sl) >= 1, "应至少触发一次金叉买入并完成交易"
    assert len(trades_no_sl) >= 1

    # 开启 5% 止损应在急跌段早于死叉平仓，从而保留更多净值
    first_exit_sl = trades_sl.iloc[0]["ExitBar"]
    first_exit_no_sl = trades_no_sl.iloc[0]["ExitBar"]
    assert first_exit_sl < first_exit_no_sl
    assert float(stats_sl["Return [%]"]) > float(stats_no_sl["Return [%]"])


def test_experiment_c_train_test_boundary_strictly_disjoint() -> None:
    """验证实验 C 训练集与测试集时间边界严格不重叠。"""
    df = generate_demo_ohlcv(periods=350, seed=123)
    train_df, test_df = split_train_test(df, train_ratio=0.6)

    assert len(train_df) == 210
    assert len(test_df) == 140
    assert train_df.index.max() < test_df.index.min()

    exp_c = run_experiment_c_oos(
        df,
        fast_grid=(5, 10, 20),
        slow_grid=(20, 40, 60),
    )
    assert pd.Timestamp(exp_c.train_end) < pd.Timestamp(exp_c.test_start)
    assert exp_c.best_fast < exp_c.best_slow
    assert len(exp_c.summary_df) == 4
    assert "Buy & Hold (买完躺平基准)" in set(exp_c.summary_df["参数方案"])


def test_experiments_a_b_and_report_generation(tmp_path) -> None:
    """验证实验 A/B 及 Markdown/HTML 报告生成全流程（不打开浏览器）。"""
    df = generate_demo_ohlcv(periods=300, seed=42)
    bt_base, base_stats = run_strategy_backtest(df, fast_window=20, slow_window=60, stop_loss=0.05)
    exp_a = run_experiment_a_stop_loss(df)
    exp_b = run_experiment_b_commission(df)
    exp_c = run_experiment_c_oos(df, fast_grid=(5, 10, 20), slow_grid=(20, 40, 60))

    assert len(exp_a) == 4
    assert len(exp_b) == 6

    html_path = save_baseline_plot(bt_base, tmp_path / "SPY_baseline.html")
    md_path = generate_markdown_report(
        symbol="SPY",
        source="yfinance",
        data=df,
        cash=100_000.0,
        commission=0.001,
        baseline_stats=base_stats,
        exp_a_df=exp_a,
        exp_b_df=exp_b,
        exp_c=exp_c,
        output_md_path=tmp_path / "SPY_report.md",
        html_path=html_path,
        is_demo=True,
    )

    assert html_path.exists() and html_path.stat().st_size > 0
    assert md_path.exists()
    content = md_path.read_text(encoding="utf-8")
    assert "实验 A" in content and "实验 B" in content and "实验 C" in content


def test_web_api_index_and_analyze_endpoint(tmp_path, monkeypatch) -> None:
    """验证 FastAPI 单页前端托管与 /api/analyze 离线分析接口。"""
    from fastapi.testclient import TestClient

    monkeypatch.setattr("src.web_api.OUTPUT_DIR", tmp_path)
    client = TestClient(app)

    home = client.get("/")
    assert home.status_code == 200
    assert "ETF-Analy" in home.text

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}

    invalid = client.post(
        "/api/analyze",
        json={"symbol": "SPY", "demo": True, "fast_window": 60, "slow_window": 20},
    )
    assert invalid.status_code == 422

    res = client.post(
        "/api/analyze",
        json={
            "symbol": "SPY",
            "demo": True,
            "fast_window": 20,
            "slow_window": 60,
            "stop_loss": 0.05,
            "run_experiments": True,
        },
    )
    assert res.status_code == 200
    payload = res.json()
    assert payload["meta"]["symbol"] == "SPY"
    assert len(payload["baseline"]["series"]["dates"]) == 1250
    assert len(payload["experiment_a"]["rows"]) == 4
    assert len(payload["experiment_b"]["rows"]) == 6
    assert len(payload["experiment_c"]["summary_rows"]) == 4
    assert (tmp_path / "SPY_baseline.html").exists()
    assert (tmp_path / "SPY_report.md").exists()


def test_akshare_fallback_to_tencent_hfq(monkeypatch) -> None:
    """验证东方财富接口异常时，自动降级到腾讯后复权接口。"""
    import akshare as ak
    from src.data_loader import _fetch_from_akshare

    sample = generate_demo_ohlcv(periods=20).reset_index()
    sample.columns = ["date", "open", "high", "low", "close", "volume"]
    captured: dict[str, object] = {}

    def failing_em(**kwargs):
        raise RuntimeError("Push2RateLimitError")

    def fake_tx(symbol: str, start_date: str, end_date: str, adjust: str):
        captured.update(
            {"symbol": symbol, "start_date": start_date, "end_date": end_date, "adjust": adjust}
        )
        return sample

    monkeypatch.setattr(ak, "fund_etf_hist_em", failing_em)
    monkeypatch.setattr(ak, "stock_zh_a_hist_tx", fake_tx)

    raw = _fetch_from_akshare(symbol="518880", start="2021-01-01")
    cleaned = standardize_ohlcv(raw)
    assert captured["symbol"] == "sh518880"
    assert captured["adjust"] == "hfq"
    assert len(cleaned) == 20


def test_web_api_cached_showcase_endpoint(tmp_path, monkeypatch) -> None:
    """验证 /api/cached 能读取本地缓存并按优先级返回展示摘要。"""
    from fastapi.testclient import TestClient

    data_dir = tmp_path / "data"
    out_dir = tmp_path / "outputs"
    data_dir.mkdir()
    out_dir.mkdir()

    demo_df = generate_demo_ohlcv(periods=150)
    demo_df.to_csv(data_dir / "akshare_513100.csv", index_label="Date")
    demo_df.to_csv(data_dir / "akshare_518880.csv", index_label="Date")

    monkeypatch.setattr("src.web_api.DATA_DIR", data_dir)
    monkeypatch.setattr("src.web_api.OUTPUT_DIR", out_dir)
    client = TestClient(app)

    res = client.get("/api/cached")
    assert res.status_code == 200
    items = res.json()["items"]
    assert [it["symbol"] for it in items] == ["518880", "513100"]
    assert items[0]["label"] == "黄金 ETF"
    assert items[1]["label"] == "纳指 ETF"
    assert items[0]["rows"] == 150


def test_bollinger_mean_reversion_entry_take_profit_and_stop_loss() -> None:
    """构造横盘后急跌反弹及持续暴跌行情，验证布林带下轨买入、中轨止盈与硬止损。"""
    # 1) 横盘震荡 -> 跌破下轨 -> 反弹回中轨上方止盈 -> 后续继续横盘
    flat = [100.0, 100.4, 99.6, 100.3, 99.7, 100.2, 99.8, 100.1, 99.9, 100.0, 100.2, 99.8]
    rebound_closes = flat + [95.0, 95.5, 97.5, 101.0, 101.2, 101.0, 101.1]
    dates_rb = pd.bdate_range("2024-01-01", periods=len(rebound_closes))
    p_rb = np.array(rebound_closes, dtype=float)
    df_rebound = pd.DataFrame(
        {
            "Open": p_rb,
            "High": p_rb * 1.005,
            "Low": p_rb * 0.995,
            "Close": p_rb,
            "Volume": np.full(len(p_rb), 1_000_000.0),
        },
        index=dates_rb,
    )

    _, stats_rb = run_strategy_backtest(
        df_rebound,
        strategy_type="bollinger_mr",
        bb_window=10,
        bb_std=1.5,
        stop_loss=0.05,
        commission=0.0,
    )
    trades_rb = stats_rb["_trades"]
    assert len(trades_rb) == 1
    assert trades_rb.iloc[0]["ReturnPct"] > 0
    assert trades_rb.iloc[0]["ExitBar"] < len(df_rebound) - 1  # 反弹过中轨主动止盈

    # 2) 横盘后跌破下轨买入，随后持续暴跌触发 5% 硬止损
    crash_closes = flat + [95.0, 95.0, 88.0, 82.0, 76.0, 70.0]
    dates_cr = pd.bdate_range("2024-01-01", periods=len(crash_closes))
    p_cr = np.array(crash_closes, dtype=float)
    df_crash = pd.DataFrame(
        {
            "Open": p_cr,
            "High": p_cr * 1.005,
            "Low": p_cr * 0.995,
            "Close": p_cr,
            "Volume": np.full(len(p_cr), 1_000_000.0),
        },
        index=dates_cr,
    )

    _, stats_sl = run_strategy_backtest(
        df_crash,
        strategy_type="bollinger_mr",
        bb_window=10,
        bb_std=1.5,
        stop_loss=0.05,
        commission=0.0,
    )
    _, stats_no_sl = run_strategy_backtest(
        df_crash,
        strategy_type="bollinger_mr",
        bb_window=10,
        bb_std=1.5,
        stop_loss=None,
        commission=0.0,
    )

    assert len(stats_sl["_trades"]) >= 1
    assert stats_sl["_trades"].iloc[0]["ExitBar"] < stats_no_sl["_trades"].iloc[0]["ExitBar"]
    assert float(stats_sl["Return [%]"]) > float(stats_no_sl["Return [%]"])


def test_web_api_bollinger_mr_endpoint(tmp_path, monkeypatch) -> None:
    """验证 /api/analyze 传入 strategy_type='bollinger_mr' 返回完整布林带结构。"""
    from fastapi.testclient import TestClient

    monkeypatch.setattr("src.web_api.OUTPUT_DIR", tmp_path)
    client = TestClient(app)

    res = client.post(
        "/api/analyze",
        json={
            "symbol": "SPY",
            "demo": True,
            "strategy_type": "bollinger_mr",
            "bb_window": 20,
            "bb_std": 2.0,
            "stop_loss": 0.05,
            "run_experiments": True,
        },
    )
    assert res.status_code == 200
    payload = res.json()
    assert payload["meta"]["strategy_type"] == "bollinger_mr"
    series = payload["baseline"]["series"]
    assert "bb_upper" in series and "bb_mid" in series and "bb_lower" in series
    assert len(series["bb_mid"]) == 1250
    assert len(payload["experiment_a"]["rows"]) == 4
    assert "布林参数" in payload["experiment_a"]["rows"][0]
    assert len(payload["experiment_b"]["rows"]) == 6
    assert "10/1.5σ" in payload["experiment_b"]["rows"][0]["策略类型"]
    assert payload["experiment_c"]["strategy_type"] == "bollinger_mr"
    assert payload["experiment_c"]["best_bb_window"] is not None
    assert payload["experiment_c"]["best_bb_std"] is not None
    assert len(payload["experiment_c"]["summary_rows"]) == 4


def test_hybrid_portfolio_weights_and_subaccount_sum() -> None:
    """验证 sma_weight=1.0/0.0 一致性与 sma_weight=0.5 净值精确相加。"""
    from src.strategies import run_hybrid_portfolio_backtest

    df = generate_demo_ohlcv(periods=350, seed=42)

    # 1) sma_weight = 1.0 与纯双均线完全一致
    h100 = run_hybrid_portfolio_backtest(
        df, sma_weight=1.0, fast_window=20, slow_window=60, bb_window=20, bb_std=2.0
    )
    _, pure_sma = run_strategy_backtest(
        df, fast_window=20, slow_window=60, stop_loss=0.05, strategy_type="sma_cross"
    )
    assert np.allclose(h100["combined_equity"].values, h100["sma_100_equity"].values)
    assert h100["hybrid_metrics"]["Return [%]"] == pytest.approx(h100["sma_100_metrics"]["Return [%]"])
    assert h100["hybrid_metrics"]["Return [%]"] == pytest.approx(float(pure_sma["Return [%]"]))
    assert h100["hybrid_metrics"]["Max. Drawdown [%]"] == pytest.approx(float(pure_sma["Max. Drawdown [%]"]))
    assert h100["hybrid_metrics"]["# Trades"] == int(pure_sma["# Trades"])

    # 2) sma_weight = 0.0 与纯布林带完全一致
    h0 = run_hybrid_portfolio_backtest(
        df, sma_weight=0.0, fast_window=20, slow_window=60, bb_window=20, bb_std=2.0
    )
    _, pure_bb = run_strategy_backtest(
        df, stop_loss=0.05, strategy_type="bollinger_mr", bb_window=20, bb_std=2.0
    )
    assert np.allclose(h0["combined_equity"].values, h0["bb_100_equity"].values)
    assert h0["hybrid_metrics"]["Return [%]"] == pytest.approx(h0["bb_100_metrics"]["Return [%]"])
    assert h0["hybrid_metrics"]["Max. Drawdown [%]"] == pytest.approx(h0["bb_100_metrics"]["Max. Drawdown [%]"])
    assert h0["hybrid_metrics"]["# Trades"] == int(pure_bb["# Trades"])

    # 3) sma_weight = 0.5 时，组合净值严格等于两子账户之和，且起跑权重与收益率严格线性一致
    h50 = run_hybrid_portfolio_backtest(
        df, sma_weight=0.5, fast_window=20, slow_window=60, bb_window=20, bb_std=2.0
    )
    expected_sum = h50["sma_sub_equity"].values + h50["bb_sub_equity"].values
    assert np.allclose(h50["combined_equity"].values, expected_sum)
    assert len(h50["combined_equity"]) == len(df) - 60
    assert float(h50["combined_equity"].iloc[0]) == pytest.approx(100_000.0, abs=1e-6)
    assert float(h50["sma_100_equity"].iloc[0]) == pytest.approx(100_000.0, abs=1e-6)
    assert float(h50["bb_100_equity"].iloc[0]) == pytest.approx(100_000.0, abs=1e-6)
    assert float(h50["bh_equity"].iloc[0]) == pytest.approx(100_000.0, abs=1e-6)

    sma_sub_ret = (
        float(h50["sma_sub_equity"].iloc[-1]) - float(h50["sma_sub_equity"].iloc[0])
    ) / float(h50["sma_sub_equity"].iloc[0]) * 100.0
    bb_sub_ret = (
        float(h50["bb_sub_equity"].iloc[-1]) - float(h50["bb_sub_equity"].iloc[0])
    ) / float(h50["bb_sub_equity"].iloc[0]) * 100.0
    expected_combined_ret = 0.5 * sma_sub_ret + 0.5 * bb_sub_ret
    assert float(h50["hybrid_metrics"]["Return [%]"]) == pytest.approx(
        expected_combined_ret, abs=1e-6
    )


def test_web_api_hybrid_portfolio_endpoint(tmp_path, monkeypatch) -> None:
    """验证 /api/analyze 传入 strategy_type='hybrid_portfolio' 返回完整结构。"""
    from fastapi.testclient import TestClient

    monkeypatch.setattr("src.web_api.OUTPUT_DIR", tmp_path)
    client = TestClient(app)

    res = client.post(
        "/api/analyze",
        json={
            "symbol": "SPY",
            "demo": True,
            "strategy_type": "hybrid_portfolio",
            "sma_weight": 0.5,
            "fast_window": 20,
            "slow_window": 60,
            "bb_window": 20,
            "bb_std": 2.0,
            "stop_loss": 0.05,
            "run_experiments": True,
        },
    )
    assert res.status_code == 200
    payload = res.json()
    assert payload["meta"]["strategy_type"] == "hybrid_portfolio"
    assert payload["meta"]["sma_weight"] == pytest.approx(0.5)

    series = payload["baseline"]["series"]
    assert len(series["dates"]) == 1250 - 60
    assert "equity" in series and "sma_equity" in series and "bb_equity" in series and "buy_hold_equity" in series
    assert len(payload["baseline"]["comparison_rows"]) == 4
    assert "improvements" in payload["baseline"]
    assert len(payload["experiment_a"]["rows"]) == 4
    assert len(payload["experiment_b"]["rows"]) == 3
    assert len(payload["experiment_c"]["summary_rows"]) == 5
    assert payload["experiment_c"]["grid_top_rows"] == []
