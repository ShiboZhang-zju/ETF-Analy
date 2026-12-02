"""FastAPI 后端服务：为前端交互界面提供 ETF 回测与三组对照实验 API。"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.data_loader import load_etf_data, standardize_ohlcv
from src.experiments import (
    DEFAULT_BB_STD,
    DEFAULT_BB_WINDOW,
    DEFAULT_CASH,
    DEFAULT_COMMISSION,
    DEFAULT_FAST,
    DEFAULT_SLOW,
    DEFAULT_SMA_WEIGHT,
    DEFAULT_STOP_LOSS,
    run_baseline,
    run_experiment_a_stop_loss,
    run_experiment_b_commission,
    run_experiment_c_oos,
    run_hybrid_baseline,
)
from src.report import (
    _interpret_baseline,
    _interpret_exp_a,
    _interpret_exp_b,
    _interpret_exp_c,
    _interpret_rotation_exp1,
    _interpret_rotation_exp2,
    _interpret_rotation_exp3,
    _interpret_rotation_exp4,
    generate_markdown_report,
    generate_rotation_markdown_report,
    save_baseline_plot,
)
from src.rotation import (
    DEFAULT_ROTATION_SYMBOLS,
    DEFAULT_SAFE_HAVEN_SYMBOL,
    StopLossAction,
    WeightingMethod,
    load_rotation_universe,
    run_rotation_backtest,
    run_rotation_experiment_1,
    run_rotation_experiment_2,
    run_rotation_experiment_3_oos,
    run_rotation_experiment_4_defense,
)
from src.paper_trading import (
    DEFAULT_PAPER_DIR,
    get_paper_status,
    init_paper_account,
    is_paper_initialized,
    run_daily_simulation,
)
from src.strategies import StrategyType, compute_bollinger_bands, compute_sma

BASE_DIR = Path(__file__).resolve().parent.parent
WEB_DIR = BASE_DIR / "web"
OUTPUT_DIR = BASE_DIR / "outputs"
DATA_DIR = BASE_DIR / "data"
PAPER_ACCOUNT_DIR = DATA_DIR / "paper_account"

SYMBOL_LABELS: dict[str, str] = {
    "SPY": "标普500 ETF",
    "QQQ": "纳指100 ETF",
    "510300": "沪深300 ETF",
    "510500": "中证500 ETF",
    "518880": "黄金 ETF",
    "513100": "纳指 ETF",
}

WEB_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="ETF-Analy Web 沙盒",
    description="单只宽基 ETF 分析与回测交互式 API",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")


class AnalyzeRequest(BaseModel):
    """前端回测与对照实验请求参数。"""

    symbol: str = Field(default="SPY", min_length=1, max_length=20)
    source: Literal["yfinance", "akshare"] = "yfinance"
    period: str = "5y"
    start: Optional[str] = None
    end: Optional[str] = None
    refresh: bool = False
    demo: bool = True
    cash: float = Field(default=DEFAULT_CASH, gt=0)
    commission: float = Field(default=DEFAULT_COMMISSION, ge=0, lt=0.1)
    strategy_type: StrategyType = "sma_cross"
    fast_window: int = Field(default=DEFAULT_FAST, ge=1, le=250)
    slow_window: int = Field(default=DEFAULT_SLOW, ge=2, le=500)
    bb_window: int = Field(default=DEFAULT_BB_WINDOW, ge=5, le=250)
    bb_std: float = Field(default=DEFAULT_BB_STD, gt=0.1, le=5.0)
    sma_weight: float = Field(default=DEFAULT_SMA_WEIGHT, ge=0.0, le=1.0)
    stop_loss: Optional[float] = Field(default=DEFAULT_STOP_LOSS, ge=0, lt=1)
    run_experiments: bool = True


class RotationRequest(BaseModel):
    """多 ETF 双重动量轮动请求参数。"""

    symbols: list[str] = Field(default_factory=lambda: list(DEFAULT_ROTATION_SYMBOLS), min_length=2)
    source: Literal["auto", "yfinance", "akshare"] = "auto"
    period: str = "5y"
    start: Optional[str] = None
    end: Optional[str] = None
    refresh: bool = False
    demo: bool = False
    cash: float = Field(default=DEFAULT_CASH, gt=0)
    commission: float = Field(default=DEFAULT_COMMISSION, ge=0, lt=0.1)
    lookback: int = Field(default=20, ge=2, le=250)
    rebalance_days: int = Field(default=20, ge=1, le=250)
    use_cash_filter: bool = True
    switch_buffer: float = Field(default=0.0, ge=0.0, le=0.5)
    stop_loss: Optional[float] = Field(default=DEFAULT_STOP_LOSS, ge=0, lt=1)
    stop_loss_action: StopLossAction = "hold_cash"
    top_k: int = Field(default=1, ge=1, le=20)
    safe_haven_symbol: Optional[str] = None
    weighting_method: WeightingMethod = "equal"
    vol_window: int = Field(default=20, ge=2, le=250)


class PaperInitRequest(BaseModel):
    """Web 看板一键初始化模拟盘请求参数。"""

    cash: float = Field(default=10_000.0, gt=0)
    commission: float = Field(default=0.0001, ge=0, lt=0.1)
    min_commission: float = Field(default=0.0, ge=0)
    force: bool = False
    demo: bool = False


def _clean_value(val: Any) -> Any:
    """将 NaN/Inf/numpy 标量转为合法 JSON 类型。"""
    if val is None:
        return None
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return None
        return round(val, 4)
    if hasattr(val, "item"):
        return _clean_value(val.item())
    if isinstance(val, pd.Timestamp):
        return val.strftime("%Y-%m-%d")
    return val


def _df_to_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """将 DataFrame 转为 JSON 安全的字典列表。"""
    records: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        records.append({str(col): _clean_value(row[col]) for col in df.columns})
    return records


def _serialize_trades(trades_df: pd.DataFrame) -> list[dict[str, Any]]:
    """序列化交易明细表。"""
    if trades_df is None or trades_df.empty:
        return []
    result: list[dict[str, Any]] = []
    for _, row in trades_df.iterrows():
        item: dict[str, Any] = {
            "entry_time": _clean_value(row["EntryTime"]),
            "exit_time": _clean_value(row["ExitTime"]),
            "entry_price": round(float(row["EntryPrice"]), 4),
            "exit_price": round(float(row["ExitPrice"]), 4),
            "size": int(row["Size"]),
            "pnl": round(float(row["PnL"]), 2),
            "return_pct": round(float(row["ReturnPct"]) * 100.0, 2),
        }
        if "Strategy" in trades_df.columns:
            item["strategy"] = str(row["Strategy"])
        result.append(item)
    return result


@app.get("/")
def serve_index() -> FileResponse:
    """返回单页前端首页。"""
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="前端页面 web/index.html 尚未创建。")
    return FileResponse(str(index_path))


@app.get("/api/health")
def health_check() -> dict[str, str]:
    """健康检查端点。"""
    return {"status": "ok"}


@app.get("/api/cached")
def list_cached_etfs() -> dict[str, Any]:
    """列出本地已缓存的实盘 ETF 行情及基准回测摘要，供前端展示与一键切换。"""
    if not DATA_DIR.exists():
        return {"items": []}

    items: list[dict[str, Any]] = []
    for csv_path in sorted(DATA_DIR.glob("*.csv")):
        stem = csv_path.stem
        if "_" not in stem:
            continue
        source, symbol = stem.split("_", 1)
        if source not in {"yfinance", "akshare"}:
            continue
        try:
            raw_df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
            df = standardize_ohlcv(raw_df)
            if len(df) <= DEFAULT_SLOW + 2:
                continue
            _, stats = run_baseline(
                data=df,
                cash=DEFAULT_CASH,
                commission=DEFAULT_COMMISSION,
                fast_window=DEFAULT_FAST,
                slow_window=DEFAULT_SLOW,
                stop_loss=DEFAULT_STOP_LOSS,
            )
        except Exception:
            continue

        items.append(
            {
                "symbol": symbol,
                "label": SYMBOL_LABELS.get(symbol, symbol),
                "source": source,
                "rows": len(df),
                "start_date": df.index.min().strftime("%Y-%m-%d"),
                "end_date": df.index.max().strftime("%Y-%m-%d"),
                "return_pct": _clean_value(float(stats["Return [%]"])),
                "buy_hold_return_pct": _clean_value(float(stats["Buy & Hold Return [%]"])),
                "max_drawdown_pct": _clean_value(float(stats["Max. Drawdown [%]"])),
                "sharpe_ratio": _clean_value(stats.get("Sharpe Ratio")),
                "trades": int(stats["# Trades"]),
                "has_report": (OUTPUT_DIR / f"{symbol}_report.md").exists(),
                "report_url": f"/outputs/{symbol}_report.md",
                "has_html": (OUTPUT_DIR / f"{symbol}_baseline.html").exists(),
                "html_url": f"/outputs/{symbol}_baseline.html",
            }
        )

    # 优先将 518880（黄金）和 513100（纳指）排在前面展示
    priority = {"518880": 0, "513100": 1}
    items.sort(key=lambda item: (priority.get(item["symbol"], 99), item["symbol"]))
    return {"items": items}


@app.post("/api/analyze")
def run_analysis(req: AnalyzeRequest) -> dict[str, Any]:
    """执行基准回测及（可选）三组对照实验，返回结构化 JSON 结果。"""
    symbol = req.symbol.strip().upper() if req.source == "yfinance" else req.symbol.strip()
    if req.strategy_type in {"sma_cross", "hybrid_portfolio"} and req.fast_window >= req.slow_window:
        raise HTTPException(
            status_code=422,
            detail=f"短期均线 ({req.fast_window}) 必须严格小于长期均线 ({req.slow_window})。",
        )

    stop_loss = None if req.stop_loss is None or req.stop_loss == 0 else float(req.stop_loss)

    try:
        df, cache_path, from_cache = load_etf_data(
            symbol=symbol,
            source=req.source,
            period=req.period,
            start=req.start or None,
            end=req.end or None,
            refresh=req.refresh,
            data_dir=DATA_DIR,
            demo=req.demo,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"行情数据加载失败：{exc}。如遇外网限流或无法访问，可勾选“离线演示模式 (--demo)”体验完整功能。",
        ) from exc

    if req.strategy_type == "hybrid_portfolio":
        min_bars = max(req.slow_window, req.bb_window)
    elif req.strategy_type == "bollinger_mr":
        min_bars = req.bb_window
    else:
        min_bars = req.slow_window

    if len(df) <= min_bars + 2:
        raise HTTPException(
            status_code=422,
            detail=f"当前区间仅有 {len(df)} 条交易日，不足以计算周期窗口 ({min_bars})。",
        )

    hybrid_comp_df: pd.DataFrame | None = None
    hybrid_improvements: dict[str, Any] | None = None

    if req.strategy_type == "hybrid_portfolio":
        hybrid_res, hybrid_comp_df = run_hybrid_baseline(
            data=df,
            cash=req.cash,
            commission=req.commission,
            sma_weight=req.sma_weight,
            fast_window=req.fast_window,
            slow_window=req.slow_window,
            bb_window=req.bb_window,
            bb_std=req.bb_std,
            stop_loss=stop_loss,
        )
        bt_base = hybrid_res["dominant_bt"]
        warmup = int(hybrid_res["warmup"])
        aligned_df = hybrid_res["aligned_data"]

        fast_series = compute_sma(df["Close"], req.fast_window).iloc[warmup:]
        slow_series = compute_sma(df["Close"], req.slow_window).iloc[warmup:]
        bb_upper, bb_mid, bb_lower = compute_bollinger_bands(
            df["Close"], window=req.bb_window, num_std=req.bb_std
        )
        bb_upper = bb_upper.iloc[warmup:]
        bb_mid = bb_mid.iloc[warmup:]
        bb_lower = bb_lower.iloc[warmup:]

        series_payload: dict[str, Any] = {
            "dates": aligned_df.index.strftime("%Y-%m-%d").tolist(),
            "close": [round(float(x), 4) for x in aligned_df["Close"]],
            "fast_sma": [_clean_value(x) for x in fast_series],
            "slow_sma": [_clean_value(x) for x in slow_series],
            "bb_upper": [_clean_value(x) for x in bb_upper],
            "bb_mid": [_clean_value(x) for x in bb_mid],
            "bb_lower": [_clean_value(x) for x in bb_lower],
            "equity": [round(float(x), 2) for x in hybrid_res["combined_equity"]],
            "sma_equity": [round(float(x), 2) for x in hybrid_res["sma_100_equity"]],
            "bb_equity": [round(float(x), 2) for x in hybrid_res["bb_100_equity"]],
            "buy_hold_equity": [round(float(x), 2) for x in hybrid_res["bh_equity"]],
        }

        h_m = hybrid_res["hybrid_metrics"]
        sma_m = hybrid_res["sma_100_metrics"]
        bb_m = hybrid_res["bb_100_metrics"]
        bh_m = hybrid_res["bh_metrics"]

        base_stats_for_report: dict[str, Any] = {
            **h_m,
            "Buy & Hold Return [%]": bh_m["Return [%]"],
        }
        baseline_metrics = {
            "return_pct": _clean_value(h_m["Return [%]"]),
            "buy_hold_return_pct": _clean_value(bh_m["Return [%]"]),
            "max_drawdown_pct": _clean_value(h_m["Max. Drawdown [%]"]),
            "sharpe_ratio": _clean_value(h_m["Sharpe Ratio"]),
            "trades": int(h_m["# Trades"]),
            "win_rate_pct": _clean_value(h_m["Win Rate [%]"]),
            "equity_final": _clean_value(h_m["Equity Final [$]"]),
            "exposure_time_pct": None,
        }
        hybrid_improvements = {
            "dd_vs_sma": _clean_value(float(h_m["Max. Drawdown [%]"]) - float(sma_m["Max. Drawdown [%]"])),
            "dd_vs_bb": _clean_value(float(h_m["Max. Drawdown [%]"]) - float(bb_m["Max. Drawdown [%]"])),
            "sharpe_vs_sma": (
                _clean_value(float(h_m["Sharpe Ratio"]) - float(sma_m["Sharpe Ratio"]))
                if pd.notna(h_m["Sharpe Ratio"]) and pd.notna(sma_m["Sharpe Ratio"])
                else None
            ),
            "sharpe_vs_bb": (
                _clean_value(float(h_m["Sharpe Ratio"]) - float(bb_m["Sharpe Ratio"]))
                if pd.notna(h_m["Sharpe Ratio"]) and pd.notna(bb_m["Sharpe Ratio"])
                else None
            ),
        }
        serialized_trades = _serialize_trades(hybrid_res["trades_df"])
        baseline_notes = _interpret_baseline(base_stats_for_report)
        meta_start = aligned_df.index.min().strftime("%Y-%m-%d")
        meta_end = aligned_df.index.max().strftime("%Y-%m-%d")
        meta_rows = len(aligned_df)
    else:
        bt_base, base_stats = run_baseline(
            data=df,
            cash=req.cash,
            commission=req.commission,
            fast_window=req.fast_window,
            slow_window=req.slow_window,
            stop_loss=stop_loss,
            strategy_type=req.strategy_type,
            bb_window=req.bb_window,
            bb_std=req.bb_std,
        )

        equity_curve = base_stats["_equity_curve"]
        first_close = float(df["Close"].iloc[0])
        buy_hold_equity = [round(float(req.cash * (c / first_close)), 2) for c in df["Close"]]

        series_payload = {
            "dates": df.index.strftime("%Y-%m-%d").tolist(),
            "close": [round(float(x), 4) for x in df["Close"]],
            "equity": [round(float(x), 2) for x in equity_curve["Equity"]],
            "buy_hold_equity": buy_hold_equity,
        }
        if req.strategy_type == "bollinger_mr":
            bb_upper, bb_mid, bb_lower = compute_bollinger_bands(
                df["Close"], window=req.bb_window, num_std=req.bb_std
            )
            series_payload["bb_upper"] = [_clean_value(x) for x in bb_upper]
            series_payload["bb_mid"] = [_clean_value(x) for x in bb_mid]
            series_payload["bb_lower"] = [_clean_value(x) for x in bb_lower]
        else:
            fast_series = compute_sma(df["Close"], req.fast_window)
            slow_series = compute_sma(df["Close"], req.slow_window)
            series_payload["fast_sma"] = [_clean_value(x) for x in fast_series]
            series_payload["slow_sma"] = [_clean_value(x) for x in slow_series]

        base_stats_for_report = base_stats
        baseline_metrics = {
            "return_pct": _clean_value(float(base_stats["Return [%]"])),
            "buy_hold_return_pct": _clean_value(float(base_stats["Buy & Hold Return [%]"])),
            "max_drawdown_pct": _clean_value(float(base_stats["Max. Drawdown [%]"])),
            "sharpe_ratio": _clean_value(base_stats.get("Sharpe Ratio")),
            "trades": int(base_stats["# Trades"]),
            "win_rate_pct": _clean_value(base_stats.get("Win Rate [%]")),
            "equity_final": _clean_value(float(base_stats["Equity Final [$]"])),
            "exposure_time_pct": _clean_value(float(base_stats["Exposure Time [%]"])),
        }
        serialized_trades = _serialize_trades(base_stats["_trades"])
        baseline_notes = _interpret_baseline(base_stats)
        meta_start = df.index.min().strftime("%Y-%m-%d")
        meta_end = df.index.max().strftime("%Y-%m-%d")
        meta_rows = len(df)

    response: dict[str, Any] = {
        "meta": {
            "symbol": symbol,
            "source": req.source,
            "strategy_type": req.strategy_type,
            "is_demo": req.demo,
            "from_cache": from_cache,
            "cache_path": str(cache_path) if cache_path else None,
            "rows": meta_rows,
            "start_date": meta_start,
            "end_date": meta_end,
            "cash": req.cash,
            "commission": req.commission,
            "fast_window": req.fast_window,
            "slow_window": req.slow_window,
            "bb_window": req.bb_window,
            "bb_std": req.bb_std,
            "sma_weight": req.sma_weight,
            "stop_loss": stop_loss,
        },
        "baseline": {
            "metrics": baseline_metrics,
            "interpretations": baseline_notes,
            "series": series_payload,
            "trades": serialized_trades,
            "comparison_rows": _df_to_records(hybrid_comp_df) if hybrid_comp_df is not None else None,
            "improvements": hybrid_improvements,
        },
    }

    if req.run_experiments:
        exp_a_df = run_experiment_a_stop_loss(
            data=df,
            cash=req.cash,
            commission=req.commission,
            fast_window=req.fast_window,
            slow_window=req.slow_window,
            strategy_type=req.strategy_type,
            bb_window=req.bb_window,
            bb_std=req.bb_std,
            sma_weight=req.sma_weight,
        )
        exp_b_df = run_experiment_b_commission(
            data=df,
            cash=req.cash,
            stop_loss=stop_loss,
            strategy_type=req.strategy_type,
            fast_window=req.fast_window,
            slow_window=req.slow_window,
            bb_window=req.bb_window,
            bb_std=req.bb_std,
            sma_weight=req.sma_weight,
        )
        exp_c = run_experiment_c_oos(
            data=df,
            cash=req.cash,
            commission=req.commission,
            stop_loss=stop_loss,
            strategy_type=req.strategy_type,
            fast_window=req.fast_window,
            slow_window=req.slow_window,
            bb_window=req.bb_window,
            bb_std=req.bb_std,
            sma_weight=req.sma_weight,
        )

        sl_label = "关闭止损" if stop_loss is None else f"{stop_loss * 100:.0f}% 硬止损"
        if req.strategy_type == "hybrid_portfolio":
            sma_pct = round(req.sma_weight * 100)
            bb_pct = 100 - sma_pct
            strategy_label = (
                f"多策略组合 ({sma_pct}% SMA {req.fast_window}/{req.slow_window} + "
                f"{bb_pct}% BB {req.bb_window}/{req.bb_std:.1f}σ + {sl_label})"
            )
        elif req.strategy_type == "bollinger_mr":
            strategy_label = f"布林带均值回归 {req.bb_window}/{req.bb_std:.1f}σ + {sl_label}"
        else:
            strategy_label = f"SMA {req.fast_window}/{req.slow_window} + {sl_label}"

        html_path = save_baseline_plot(bt_base, OUTPUT_DIR / f"{symbol}_baseline.html")
        md_path = generate_markdown_report(
            symbol=symbol,
            source=req.source,
            data=df,
            cash=req.cash,
            commission=req.commission,
            baseline_stats=base_stats_for_report,
            exp_a_df=exp_a_df,
            exp_b_df=exp_b_df,
            exp_c=exp_c,
            output_md_path=OUTPUT_DIR / f"{symbol}_report.md",
            html_path=html_path,
            is_demo=req.demo,
            strategy_type=req.strategy_type,
            strategy_label=strategy_label,
            hybrid_comparison_df=hybrid_comp_df,
        )

        response["experiment_a"] = {
            "rows": _df_to_records(exp_a_df),
            "interpretations": _interpret_exp_a(exp_a_df),
        }
        response["experiment_b"] = {
            "rows": _df_to_records(exp_b_df.drop(columns=["commission"], errors="ignore")),
            "interpretations": _interpret_exp_b(exp_b_df),
        }
        response["experiment_c"] = {
            "strategy_type": exp_c.strategy_type,
            "train_start": exp_c.train_start,
            "train_end": exp_c.train_end,
            "test_start": exp_c.test_start,
            "test_end": exp_c.test_end,
            "train_rows": exp_c.train_rows,
            "test_rows": exp_c.test_rows,
            "best_fast": exp_c.best_fast,
            "best_slow": exp_c.best_slow,
            "best_bb_window": exp_c.best_bb_window,
            "best_bb_std": exp_c.best_bb_std,
            "best_param_label": exp_c.best_param_label,
            "summary_rows": _df_to_records(exp_c.summary_df),
            "grid_top_rows": _df_to_records(exp_c.grid_results_df.head(10)),
            "interpretations": _interpret_exp_c(exp_c),
        }
        response["artifacts"] = {
            "bokeh_html_url": f"/outputs/{html_path.name}",
            "report_url": f"/outputs/{md_path.name}",
            "markdown_report": md_path.read_text(encoding="utf-8"),
        }

    return response


@app.post("/api/rotation")
def run_rotation_analysis(req: RotationRequest) -> dict[str, Any]:
    """执行多 ETF 双重动量轮动及实验 1/2/3，返回净值曲线、持仓时间轴与换仓流水。"""
    clean_symbols: list[str] = []
    for raw_sym in req.symbols:
        for part in raw_sym.split(","):
            sym = part.strip()
            if sym and sym not in clean_symbols:
                clean_symbols.append(sym)
    if len(clean_symbols) < 2:
        raise HTTPException(status_code=422, detail="多标的轮动至少需要 2 只不同的 ETF 代码。")
    if req.top_k > len(clean_symbols):
        raise HTTPException(status_code=422, detail=f"top_k ({req.top_k}) 不能超过标的池数量 ({len(clean_symbols)})。")

    eff_safe = (
        None
        if (req.safe_haven_symbol is None or req.safe_haven_symbol.strip().upper() in {"", "NONE", "CASH"})
        else req.safe_haven_symbol.strip()
    )
    if eff_safe and eff_safe in clean_symbols:
        raise HTTPException(status_code=422, detail=f"避险资产 {eff_safe} 不能与进攻标的池重复。")

    stop_loss = None if req.stop_loss is None or req.stop_loss == 0 else float(req.stop_loss)

    try:
        price_map, meta_map = load_rotation_universe(
            symbols=clean_symbols,
            source=req.source,
            period=req.period,
            start=req.start or None,
            end=req.end or None,
            refresh=req.refresh,
            data_dir=DATA_DIR,
            demo=req.demo,
            safe_haven_symbol=eff_safe,
        )
        rot_res = run_rotation_backtest(
            price_map=price_map,
            symbols=clean_symbols,
            lookback=req.lookback,
            rebalance_days=req.rebalance_days,
            use_cash_filter=req.use_cash_filter,
            switch_buffer=req.switch_buffer,
            stop_loss=stop_loss,
            stop_loss_action=req.stop_loss_action,
            commission=req.commission,
            cash=req.cash,
            top_k=req.top_k,
            safe_haven_symbol=eff_safe,
            weighting_method=req.weighting_method,
            vol_window=req.vol_window,
        )
        exp1 = run_rotation_experiment_1(
            price_map=price_map,
            symbols=clean_symbols,
            lookback=req.lookback,
            rebalance_days=req.rebalance_days,
            use_cash_filter=req.use_cash_filter,
            switch_buffer=req.switch_buffer,
            stop_loss=stop_loss,
            commission=req.commission,
            cash=req.cash,
            safe_haven_symbol=eff_safe,
            weighting_method=req.weighting_method,
            vol_window=req.vol_window,
        )
        exp2_df = run_rotation_experiment_2(
            price_map=price_map,
            symbols=clean_symbols,
            lookback=req.lookback,
            use_cash_filter=req.use_cash_filter,
            stop_loss=stop_loss,
            stop_loss_action=req.stop_loss_action,
            commission=req.commission,
            cash=req.cash,
            top_k=req.top_k,
            safe_haven_symbol=eff_safe,
            weighting_method=req.weighting_method,
            vol_window=req.vol_window,
        )
        exp3 = run_rotation_experiment_3_oos(
            price_map=price_map,
            symbols=clean_symbols,
            use_cash_filter=req.use_cash_filter,
            switch_buffer=req.switch_buffer,
            stop_loss=stop_loss,
            stop_loss_action=req.stop_loss_action,
            commission=req.commission,
            cash=req.cash,
            top_k=req.top_k,
            safe_haven_symbol=eff_safe,
            weighting_method=req.weighting_method,
            vol_window=req.vol_window,
        )
        exp4 = run_rotation_experiment_4_defense(
            price_map=price_map,
            symbols=clean_symbols,
            safe_haven_symbol=eff_safe or DEFAULT_SAFE_HAVEN_SYMBOL,
            lookback=req.lookback,
            rebalance_days=req.rebalance_days,
            vol_window=req.vol_window,
            top_k=2,
            use_cash_filter=req.use_cash_filter,
            switch_buffer=req.switch_buffer,
            stop_loss=stop_loss,
            stop_loss_action=req.stop_loss_action,
            commission=req.commission,
            cash=req.cash,
            data_dir=DATA_DIR,
            demo=req.demo,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"轮动回测执行失败：{exc}",
        ) from exc

    md_path = generate_rotation_markdown_report(
        symbols=clean_symbols,
        rotation_res=rot_res,
        exp1_df=exp1["df"],
        exp2_df=exp2_df,
        exp3=exp3,
        cash=req.cash,
        commission=req.commission,
        lookback=req.lookback,
        rebalance_days=req.rebalance_days,
        use_cash_filter=req.use_cash_filter,
        switch_buffer=req.switch_buffer,
        stop_loss=stop_loss,
        stop_loss_action=req.stop_loss_action,
        top_k=req.top_k,
        safe_haven_symbol=eff_safe,
        weighting_method=req.weighting_method,
        vol_window=req.vol_window,
        exp4_df=exp4["df"],
        output_md_path=OUTPUT_DIR / "rotation_report.md",
        is_demo=req.demo,
    )

    dates = rot_res["aligned_dates"]
    m = rot_res["metrics"]
    series_payload: dict[str, Any] = {
        "dates": dates.strftime("%Y-%m-%d").tolist(),
        "rotation_equity": [round(float(x), 2) for x in rot_res["equity"]],
        "no_sl_equity": [round(float(x), 2) for x in exp1["no_sl_equity"]],
        "scheme_a_equity": [round(float(x), 2) for x in exp1["scheme_a_equity"]],
        "scheme_b_equity": [round(float(x), 2) for x in exp1["scheme_b_equity"]],
        "equal_weight_equity": [round(float(x), 2) for x in rot_res["equal_weight_equity"]],
        "asset_equities": {
            sym: [round(float(x), 2) for x in eq]
            for sym, eq in rot_res["single_equities"].items()
        },
        "holdings": rot_res["holdings"].tolist(),
        "exp4_dates": exp4["dates"].strftime("%Y-%m-%d").tolist(),
        "exp4_ew_equity": [round(float(x), 2) for x in exp4["ew_equity"]],
        "exp4_eq_cash_equity": [round(float(x), 2) for x in exp4["eq_cash_equity"]],
        "exp4_eq_haven_equity": [round(float(x), 2) for x in exp4["eq_haven_equity"]],
        "exp4_iv_cash_equity": [round(float(x), 2) for x in exp4["iv_cash_equity"]],
        "exp4_iv_haven_equity": [round(float(x), 2) for x in exp4["iv_haven_equity"]],
    }
    for opt_key in ("top2_no_sl_equity", "top2_scheme_a_equity", "top2_scheme_b_equity"):
        if exp1.get(opt_key) is not None:
            series_payload[opt_key] = [round(float(x), 2) for x in exp1[opt_key]]

    return {
        "meta": {
            "symbols": clean_symbols,
            "top_k": req.top_k,
            "safe_haven_symbol": eff_safe,
            "weighting_method": req.weighting_method,
            "vol_window": req.vol_window,
            "is_demo": req.demo,
            "rows": len(dates),
            "start_date": dates.min().strftime("%Y-%m-%d"),
            "end_date": dates.max().strftime("%Y-%m-%d"),
            "lookback": req.lookback,
            "rebalance_days": req.rebalance_days,
            "use_cash_filter": req.use_cash_filter,
            "switch_buffer": req.switch_buffer,
            "stop_loss": stop_loss,
            "stop_loss_action": req.stop_loss_action,
            "cash": req.cash,
            "commission": req.commission,
            "sources": meta_map,
        },
        "metrics": {
            "return_pct": _clean_value(m["Return [%]"]),
            "equal_weight_return_pct": _clean_value(m["Buy & Hold (1/N) [%]"]),
            "max_drawdown_pct": _clean_value(m["Max. Drawdown [%]"]),
            "sharpe_ratio": _clean_value(m["Sharpe Ratio"]),
            "trades": int(m["# Trades"]),
            "stop_loss_count": int(m["止损触发次数"]),
            "cash_ratio_pct": _clean_value(m["空仓占比 [%]"]),
            "defensive_ratio_pct": _clean_value(m["防守/避险占比 [%]"]),
            "total_commission": _clean_value(m["累计手续费 [$]"]),
            "equity_final": _clean_value(m["Equity Final [$]"]),
        },
        "series": series_payload,
        "holding_segments": rot_res["holding_segments"],
        "trades": rot_res["trades"],
        "experiment_1": {
            "rows": _df_to_records(exp1["df"]),
            "interpretations": _interpret_rotation_exp1(exp1["df"]),
        },
        "experiment_2": {
            "rows": _df_to_records(exp2_df),
            "interpretations": _interpret_rotation_exp2(exp2_df),
        },
        "experiment_3": {
            "train_start": exp3.train_start,
            "train_end": exp3.train_end,
            "test_start": exp3.test_start,
            "test_end": exp3.test_end,
            "train_rows": exp3.train_rows,
            "test_rows": exp3.test_rows,
            "best_lookback": exp3.best_lookback,
            "best_rebalance_days": exp3.best_rebalance_days,
            "summary_rows": _df_to_records(exp3.summary_df),
            "grid_top_rows": _df_to_records(exp3.grid_results_df.head(10)),
            "interpretations": _interpret_rotation_exp3(exp3),
        },
        "experiment_4": {
            "safe_haven_symbol": exp4["safe_haven_symbol"],
            "oos_start": exp4["oos_start"],
            "oos_end": exp4["oos_end"],
            "rows": _df_to_records(exp4["df"]),
            "interpretations": _interpret_rotation_exp4(exp4["df"]),
        },
        "artifacts": {
            "report_url": f"/outputs/{md_path.name}",
            "markdown_report": md_path.read_text(encoding="utf-8"),
        },
    }


def _build_paper_api_response(
    status_res: dict[str, Any],
    daily_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """将模拟盘状态字典清洗为合法 JSON 响应。"""
    payload = {
        "initialized": True,
        "account_dir": str(PAPER_ACCOUNT_DIR),
        "summary": {k: _clean_value(v) for k, v in status_res["summary"].items()},
        "config": status_res["config"],
        "holdings": [
            {k: _clean_value(v) for k, v in row.items()}
            for row in status_res["holdings"]
        ],
        "pending_orders": status_res["pending_orders"],
        "qdii_alerts": status_res["qdii_alerts"],
        "recent_trades": [
            {k: _clean_value(v) for k, v in row.items()}
            for row in status_res["recent_trades"]
        ],
        "nav_history": [
            {k: _clean_value(v) for k, v in row.items()}
            for row in status_res["nav_history"]
        ],
        "warnings": status_res.get("warnings", []),
        "report_url": "/outputs/paper_status.md",
    }
    if daily_info is not None:
        payload["daily_result"] = {
            "up_to_date": bool(daily_info["up_to_date"]),
            "message": daily_info["message"],
            "processed_dates": daily_info["processed_dates"],
            "trades_executed_count": len(daily_info["trades_executed"]),
        }
    return payload


@app.get("/api/paper/status")
def paper_status_endpoint() -> dict[str, Any]:
    """读取默认模拟盘账本状态、持仓明细、待执行订单与净值曲线。"""
    if not is_paper_initialized(PAPER_ACCOUNT_DIR):
        return {
            "initialized": False,
            "account_dir": str(PAPER_ACCOUNT_DIR),
        }
    try:
        res = get_paper_status(
            account_dir=PAPER_ACCOUNT_DIR,
            refresh=False,
            data_dir=DATA_DIR,
            output_md_path=OUTPUT_DIR / "paper_status.md",
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"读取模拟盘状态失败：{exc}") from exc
    return _build_paper_api_response(res)


@app.post("/api/paper/init")
def paper_init_endpoint(req: PaperInitRequest) -> dict[str, Any]:
    """在网页端一键初始化默认 v1.0 模拟盘账本与 1/N 影子基准。"""
    try:
        init_paper_account(
            cash=req.cash,
            commission=req.commission,
            min_commission=req.min_commission,
            account_dir=PAPER_ACCOUNT_DIR,
            data_dir=DATA_DIR,
            demo=req.demo,
            refresh=not req.demo,
            force=req.force,
        )
        res = get_paper_status(
            account_dir=PAPER_ACCOUNT_DIR,
            refresh=False,
            data_dir=DATA_DIR,
            output_md_path=OUTPUT_DIR / "paper_status.md",
        )
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"模拟盘初始化失败：{exc}") from exc
    return _build_paper_api_response(res)


@app.post("/api/paper/daily")
def paper_daily_endpoint() -> dict[str, Any]:
    """触发模拟盘幂等每日推进与断电补登至最新交易日。"""
    if not is_paper_initialized(PAPER_ACCOUNT_DIR):
        raise HTTPException(status_code=400, detail="模拟盘尚未初始化，请先创建模拟盘账户。")
    try:
        daily_info = run_daily_simulation(
            account_dir=PAPER_ACCOUNT_DIR,
            refresh=True,
            data_dir=DATA_DIR,
        )
        status_res = get_paper_status(
            account_dir=PAPER_ACCOUNT_DIR,
            refresh=False,
            data_dir=DATA_DIR,
            output_md_path=OUTPUT_DIR / "paper_status.md",
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"每日补登推进失败：{exc}") from exc
    return _build_paper_api_response(status_res, daily_info=daily_info)
