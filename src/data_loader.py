"""数据加载、标准化清洗、质量校验与本地 CSV 缓存模块。"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
PRICE_COLUMNS = ["Open", "High", "Low", "Close"]

CHINESE_COLUMN_MAP = {
    "日期": "Date",
    "开盘": "Open",
    "最高": "High",
    "最低": "Low",
    "收盘": "Close",
    "成交量": "Volume",
}

ENGLISH_COLUMN_ALIASES = {
    "date": "Date",
    "datetime": "Date",
    "open": "Open",
    "high": "High",
    "low": "Low",
    "close": "Close",
    "volume": "Volume",
}


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    """将可能存在的 MultiIndex 列名拍平为单层字符串列名。"""
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        flattened = []
        for col in out.columns:
            parts = [str(item) for item in col if item not in (None, "")]
            flattened.append(parts[0] if parts else "")
        out.columns = flattened
    return out


def standardize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """将原始行情 DataFrame 标准化为回测所需的 OHLCV 格式。

    处理规则：
    1. 拍平 MultiIndex 列名，映射中文列与常见大小写英文别名；
    2. 将日期列或索引转为升序、无时区（tz-naive）的 DatetimeIndex；
    3. 严格只保留 ["Open", "High", "Low", "Close", "Volume"]；
    4. 数值化并剔除包含缺失值的行，按时间升序排列并去重；
    5. 调用 validate_ohlcv 执行质量校验。
    """
    if df is None or df.empty:
        raise ValueError("输入行情数据为空，无法进行标准化。")

    out = _flatten_columns(df)

    rename_map: dict[str, str] = {}
    for col in out.columns:
        col_str = str(col).strip()
        if col_str in CHINESE_COLUMN_MAP:
            rename_map[col] = CHINESE_COLUMN_MAP[col_str]
        elif col_str.lower() in ENGLISH_COLUMN_ALIASES:
            rename_map[col] = ENGLISH_COLUMN_ALIASES[col_str.lower()]
    if rename_map:
        out = out.rename(columns=rename_map)

    if "Date" in out.columns:
        out["Date"] = pd.to_datetime(out["Date"], errors="coerce")
        out = out.dropna(subset=["Date"])
        out = out.set_index("Date")
    else:
        out.index = pd.to_datetime(out.index, errors="coerce")
        out = out[~out.index.isna()]

    if getattr(out.index, "tz", None) is not None:
        out.index = out.index.tz_localize(None)
    out.index.name = "Date"

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in out.columns]
    if missing_cols:
        raise ValueError(f"缺少必要行情列: {missing_cols}，当前列为: {list(out.columns)}")

    out = out[REQUIRED_COLUMNS].copy()
    for col in REQUIRED_COLUMNS:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out = out.dropna(subset=REQUIRED_COLUMNS)
    out = out.sort_index(ascending=True)
    out = out[~out.index.duplicated(keep="last")]

    validate_ohlcv(out)
    return out


def validate_ohlcv(df: pd.DataFrame) -> None:
    """校验标准化后的 OHLCV 数据质量。"""
    if df is None or df.empty:
        raise ValueError("清洗后的行情数据为空。")

    if list(df.columns) != REQUIRED_COLUMNS:
        raise ValueError(f"列顺序或名称不符合规范: {list(df.columns)}")

    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("索引必须是 DatetimeIndex。")

    if df.index.tz is not None:
        raise ValueError("索引必须为无时区（tz-naive）的 DatetimeIndex。")

    if not df.index.is_monotonic_increasing or not df.index.is_unique:
        raise ValueError("时间索引必须严格单调递增且无重复。")

    if df[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError("行情数据仍存在缺失值。")

    for col in PRICE_COLUMNS:
        if (df[col] <= 0).any():
            raise ValueError(f"价格列 {col} 存在非正值（<= 0）。")

    if (df["Volume"] < 0).any():
        raise ValueError("成交量列 Volume 存在负值。")


def _fetch_from_yfinance(
    symbol: str,
    period: str = "5y",
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """从 yfinance 拉取前复权（auto_adjust=True）日线行情。"""
    import yfinance as yf

    ticker = yf.Ticker(symbol)
    if start or end:
        raw = ticker.history(start=start, end=end, interval="1d", auto_adjust=True)
    else:
        raw = ticker.history(period=period, interval="1d", auto_adjust=True)

    if raw is None or raw.empty:
        raise RuntimeError(f"yfinance 未返回标的 {symbol} 的有效行情数据。")
    return raw


def _to_exchange_symbol(symbol: str) -> str:
    """为 6 位 A 股/ETF 代码补全交易所前缀（sh/sz）。"""
    clean = symbol.strip().lower()
    if clean.startswith(("sh", "sz")):
        return clean
    prefix = "sh" if clean.startswith(("5", "6")) else "sz"
    return f"{prefix}{clean}"


def _fetch_from_akshare(
    symbol: str,
    start: Optional[str] = None,
    end: Optional[str] = None,
    adjust: str = "hfq",
) -> pd.DataFrame:
    """从 akshare 拉取 A 股 ETF 日线行情（支持 'hfq' 后复权与 '' 不复权）。

    优先使用东方财富接口；若遇到限流或断连，自动降级至腾讯接口。
    """
    import akshare as ak

    start_date = start.replace("-", "") if start else "20150101"
    end_date = end.replace("-", "") if end else "20500101"

    raw = pd.DataFrame()
    em_error: Optional[Exception] = None
    try:
        raw = ak.fund_etf_hist_em(
            symbol=symbol,
            period="daily",
            start_date=start_date,
            end_date=end_date,
            adjust=adjust,
        )
    except Exception as exc:
        em_error = exc

    if raw is None or raw.empty:
        tx_symbol = _to_exchange_symbol(symbol)
        try:
            raw = ak.stock_zh_a_hist_tx(
                symbol=tx_symbol,
                start_date=start_date,
                end_date=end_date,
                adjust=adjust,
            )
        except Exception as tx_exc:
            raise RuntimeError(
                f"akshare 拉取标的 {symbol} (adjust='{adjust}') 失败（东财: {em_error}; 腾讯: {tx_exc}）。"
            ) from tx_exc

    if raw is None or raw.empty:
        raise RuntimeError(f"akshare 未返回标的 {symbol} 的有效行情数据。")
    return raw


def _slice_date_range(
    df: pd.DataFrame,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """按起止日期裁剪缓存数据。"""
    sliced = df
    if start:
        sliced = sliced[sliced.index >= pd.Timestamp(start)]
    if end:
        sliced = sliced[sliced.index <= pd.Timestamp(end)]
    if sliced.empty:
        raise ValueError(f"按日期范围 [{start}, {end}] 过滤后数据为空。")
    return sliced


def generate_demo_ohlcv(
    periods: int = 1250,
    seed: int = 42,
    start_date: str = "2020-01-02",
) -> pd.DataFrame:
    """生成离线确定性合成 ETF 日线数据，用于离线端到端验证。

    构造包含牛市趋势、阶段性急跌（触发止损）与震荡区间的价格序列。
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start_date, periods=periods)

    # 分段构造不同市场状态：慢牛、震荡、急跌、反弹
    t = np.arange(periods, dtype=float)
    drift = np.full(periods, 0.00035)
    # 制造两段明显急跌以触发硬止损与样本内外差异
    shock_1 = (t >= 260) & (t < 290)
    shock_2 = (t >= 860) & (t < 905)
    choppy = (t >= 500) & (t < 750)
    drift[shock_1] = -0.0055
    drift[shock_2] = -0.0045
    drift[choppy] = 0.00005

    noise = rng.normal(0.0, 0.011, size=periods)
    noise[choppy] = rng.normal(0.0, 0.015, size=int(choppy.sum()))
    log_returns = drift + noise

    close = 100.0 * np.exp(np.cumsum(log_returns))
    prev_close = np.concatenate([[100.0], close[:-1]])
    open_gap = rng.normal(0.0, 0.0025, size=periods)
    open_price = prev_close * (1.0 + open_gap)

    intraday_up = np.abs(rng.normal(0.005, 0.003, size=periods))
    intraday_down = np.abs(rng.normal(0.005, 0.003, size=periods))
    high = np.maximum(open_price, close) * (1.0 + intraday_up)
    low = np.minimum(open_price, close) * (1.0 - intraday_down)
    low = np.maximum(low, 0.01)

    volume = rng.integers(800_000, 4_500_000, size=periods).astype(float)

    df = pd.DataFrame(
        {
            "Open": np.round(open_price, 4),
            "High": np.round(high, 4),
            "Low": np.round(low, 4),
            "Close": np.round(close, 4),
            "Volume": volume,
        },
        index=dates,
    )
    df.index.name = "Date"
    validate_ohlcv(df)
    return df


def load_etf_data(
    symbol: str = "SPY",
    source: str = "yfinance",
    period: str = "5y",
    start: Optional[str] = None,
    end: Optional[str] = None,
    refresh: bool = False,
    data_dir: str | Path = "data",
    demo: bool = False,
) -> tuple[pd.DataFrame, Path | None, bool]:
    """加载、清洗并缓存单只 ETF 历史日线数据。

    返回: (清洗后的 OHLCV DataFrame, 缓存 CSV 路径或 None, 是否命中缓存)
    """
    if demo:
        demo_df = generate_demo_ohlcv()
        if start or end:
            demo_df = _slice_date_range(demo_df, start=start, end=end)
        return demo_df, None, False

    source_norm = source.strip().lower()
    if source_norm not in {"yfinance", "akshare"}:
        raise ValueError(f"不支持的数据源: {source}，仅支持 'yfinance' 或 'akshare'。")

    cache_dir = Path(data_dir)
    cache_path = cache_dir / f"{source_norm}_{symbol}.csv"

    if cache_path.exists() and not refresh:
        cached_raw = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        cleaned = standardize_ohlcv(cached_raw)
        if start or end:
            cleaned = _slice_date_range(cleaned, start=start, end=end)
        return cleaned, cache_path, True

    if source_norm == "yfinance":
        raw = _fetch_from_yfinance(symbol=symbol, period=period, start=start, end=end)
    else:
        raw = _fetch_from_akshare(symbol=symbol, start=start, end=end)

    cleaned = standardize_ohlcv(raw)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(cache_path, index_label="Date")

    if start or end:
        cleaned = _slice_date_range(cleaned, start=start, end=end)
    return cleaned, cache_path, False


def load_unadjusted_etf_data(
    symbol: str = "510300",
    source: str = "akshare",
    period: str = "5y",
    start: Optional[str] = None,
    end: Optional[str] = None,
    refresh: bool = False,
    data_dir: str | Path = "data",
    demo: bool = False,
) -> tuple[pd.DataFrame, Path | None, bool]:
    """加载并缓存单只 ETF 不复权（adjust=''）真实价格日线，用于模拟盘份额与市值计算。"""
    if demo:
        return load_etf_data(
            symbol=symbol,
            source=source,
            period=period,
            start=start,
            end=end,
            refresh=refresh,
            data_dir=data_dir,
            demo=True,
        )

    source_norm = source.strip().lower()
    if source_norm not in {"yfinance", "akshare"}:
        raise ValueError(f"不支持的数据源: {source}，仅支持 'yfinance' 或 'akshare'。")

    cache_dir = Path(data_dir)
    cache_path = cache_dir / f"{source_norm}_{symbol}_raw.csv"

    if cache_path.exists() and not refresh:
        cached_raw = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        cleaned = standardize_ohlcv(cached_raw)
        if start or end:
            cleaned = _slice_date_range(cleaned, start=start, end=end)
        return cleaned, cache_path, True

    if source_norm == "yfinance":
        import yfinance as yf

        ticker = yf.Ticker(symbol)
        if start or end:
            raw = ticker.history(start=start, end=end, interval="1d", auto_adjust=False)
        else:
            raw = ticker.history(period=period, interval="1d", auto_adjust=False)
        if raw is None or raw.empty:
            raise RuntimeError(f"yfinance 未返回标的 {symbol} 的不复权行情数据。")
    else:
        raw = _fetch_from_akshare(symbol=symbol, start=start, end=end, adjust="")

    cleaned = standardize_ohlcv(raw)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(cache_path, index_label="Date")

    if start or end:
        cleaned = _slice_date_range(cleaned, start=start, end=end)
    return cleaned, cache_path, False
