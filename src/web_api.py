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
    DEFAULT_STOP_LOSS,
    run_baseline,
    run_experiment_a_stop_loss,
    run_experiment_b_commission,
    run_experiment_c_oos,
)
from src.report import (
    _interpret_baseline,
    _interpret_exp_a,
    _interpret_exp_b,
    _interpret_exp_c,
    generate_markdown_report,
    save_baseline_plot,
)
from src.strategies import StrategyType, compute_bollinger_bands, compute_sma

BASE_DIR = Path(__file__).resolve().parent.parent
WEB_DIR = BASE_DIR / "web"
OUTPUT_DIR = BASE_DIR / "outputs"
DATA_DIR = BASE_DIR / "data"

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
    stop_loss: Optional[float] = Field(default=DEFAULT_STOP_LOSS, ge=0, lt=1)
    run_experiments: bool = True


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
        result.append(
            {
                "entry_time": _clean_value(row["EntryTime"]),
                "exit_time": _clean_value(row["ExitTime"]),
                "entry_price": round(float(row["EntryPrice"]), 4),
                "exit_price": round(float(row["ExitPrice"]), 4),
                "size": int(row["Size"]),
                "pnl": round(float(row["PnL"]), 2),
                "return_pct": round(float(row["ReturnPct"]) * 100.0, 2),
            }
        )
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
    if req.strategy_type == "sma_cross" and req.fast_window >= req.slow_window:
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

    min_bars = req.bb_window if req.strategy_type == "bollinger_mr" else req.slow_window
    if len(df) <= min_bars + 2:
        raise HTTPException(
            status_code=422,
            detail=f"当前区间仅有 {len(df)} 条交易日，不足以计算周期窗口 ({min_bars})。",
        )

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

    series_payload: dict[str, Any] = {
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

    response: dict[str, Any] = {
        "meta": {
            "symbol": symbol,
            "source": req.source,
            "strategy_type": req.strategy_type,
            "is_demo": req.demo,
            "from_cache": from_cache,
            "cache_path": str(cache_path) if cache_path else None,
            "rows": len(df),
            "start_date": df.index.min().strftime("%Y-%m-%d"),
            "end_date": df.index.max().strftime("%Y-%m-%d"),
            "cash": req.cash,
            "commission": req.commission,
            "fast_window": req.fast_window,
            "slow_window": req.slow_window,
            "bb_window": req.bb_window,
            "bb_std": req.bb_std,
            "stop_loss": stop_loss,
        },
        "baseline": {
            "metrics": baseline_metrics,
            "interpretations": _interpret_baseline(base_stats),
            "series": series_payload,
            "trades": _serialize_trades(base_stats["_trades"]),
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
        )
        exp_b_df = run_experiment_b_commission(
            data=df,
            cash=req.cash,
            stop_loss=stop_loss,
            strategy_type=req.strategy_type,
        )
        exp_c = run_experiment_c_oos(
            data=df,
            cash=req.cash,
            commission=req.commission,
            stop_loss=stop_loss,
            strategy_type=req.strategy_type,
        )

        sl_label = "关闭止损" if stop_loss is None else f"{stop_loss * 100:.0f}% 硬止损"
        strategy_label = (
            f"布林带均值回归 {req.bb_window}/{req.bb_std:.1f}σ + {sl_label}"
            if req.strategy_type == "bollinger_mr"
            else f"SMA {req.fast_window}/{req.slow_window} + {sl_label}"
        )

        html_path = save_baseline_plot(bt_base, OUTPUT_DIR / f"{symbol}_baseline.html")
        md_path = generate_markdown_report(
            symbol=symbol,
            source=req.source,
            data=df,
            cash=req.cash,
            commission=req.commission,
            baseline_stats=base_stats,
            exp_a_df=exp_a_df,
            exp_b_df=exp_b_df,
            exp_c=exp_c,
            output_md_path=OUTPUT_DIR / f"{symbol}_report.md",
            html_path=html_path,
            is_demo=req.demo,
            strategy_type=req.strategy_type,
            strategy_label=strategy_label,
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
