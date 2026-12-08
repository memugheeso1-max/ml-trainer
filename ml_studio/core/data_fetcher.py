from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from io import BytesIO, StringIO
import re
from typing import Any
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests

_HEADERS = {"User-Agent": "ML-Studio/1.0 (+https://localhost)"}
_TIMEOUT = 10
_MAX_ROWS = 25000


@dataclass
class OnlineDatasetOption:
    option_id: str
    title: str
    source: str
    description: str
    url: str
    target_hint: str | None = None
    kind: str = "csv"  # csv | finance | weather | openml | huggingface
    meta: dict[str, Any] | None = None


_FINANCE_SYMBOLS: dict[str, tuple[str, str, str]] = {
    "gold": ("GC=F", "xauusd", "Gold Futures (GC=F)"),
    "silver": ("SI=F", "xagusd", "Silver Futures (SI=F)"),
    "oil": ("CL=F", "cl.f", "Crude Oil Futures (CL=F)"),
    "crude": ("CL=F", "cl.f", "Crude Oil Futures (CL=F)"),
    "bitcoin": ("BTC-USD", "btcusd", "Bitcoin USD (BTC-USD)"),
    "btc": ("BTC-USD", "btcusd", "Bitcoin USD (BTC-USD)"),
    "ethereum": ("ETH-USD", "ethusd", "Ethereum USD (ETH-USD)"),
    "eth": ("ETH-USD", "ethusd", "Ethereum USD (ETH-USD)"),
    "apple": ("AAPL", "aapl.us", "Apple Inc. (AAPL)"),
    "aapl": ("AAPL", "aapl.us", "Apple Inc. (AAPL)"),
    "tesla": ("TSLA", "tsla.us", "Tesla Inc. (TSLA)"),
    "tsla": ("TSLA", "tsla.us", "Tesla Inc. (TSLA)"),
    "microsoft": ("MSFT", "msft.us", "Microsoft Corp. (MSFT)"),
    "msft": ("MSFT", "msft.us", "Microsoft Corp. (MSFT)"),
    "nvidia": ("NVDA", "nvda.us", "NVIDIA Corp. (NVDA)"),
    "nvda": ("NVDA", "nvda.us", "NVIDIA Corp. (NVDA)"),
    "google": ("GOOGL", "googl.us", "Alphabet Inc. (GOOGL)"),
    "googl": ("GOOGL", "googl.us", "Alphabet Inc. (GOOGL)"),
    "amazon": ("AMZN", "amzn.us", "Amazon.com Inc. (AMZN)"),
    "amzn": ("AMZN", "amzn.us", "Amazon.com Inc. (AMZN)"),
    "sp500": ("^GSPC", "^spx", "S&P 500 Index (^GSPC)"),
    "s&p": ("^GSPC", "^spx", "S&P 500 Index (^GSPC)"),
    "nasdaq": ("^IXIC", "^ndq", "NASDAQ Composite (^IXIC)"),
}

# Canonical raw CSV repositories (Seaborn & Plotly public datasets)
_PUBLIC_CSV_CATALOG: list[dict[str, Any]] = [
    {
        "id": "public_titanic",
        "title": "Titanic Passenger Survival (Seaborn)",
        "url": "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv",
        "source": "GitHub · seaborn-data",
        "description": "Passenger demographics, ticket class, fare, and survival outcome.",
        "target_hint": "survived",
        "keywords": ["titanic", "survived", "survival", "passenger", "ship"],
    },
    {
        "id": "public_penguins",
        "title": "Palmer Penguins (Seaborn)",
        "url": "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv",
        "source": "GitHub · seaborn-data",
        "description": "Penguin species measurements: bill length, flipper length, body mass, island.",
        "target_hint": "species",
        "keywords": ["penguin", "penguins", "species", "bird"],
    },
    {
        "id": "public_iris",
        "title": "Iris Flowers (Seaborn)",
        "url": "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv",
        "source": "GitHub · seaborn-data",
        "description": "Classic 150-flower iris dataset with sepal/petal dimensions and species.",
        "target_hint": "species",
        "keywords": ["iris", "flower", "species", "petal", "sepal"],
    },
    {
        "id": "public_diamonds",
        "title": "Diamonds Pricing (Seaborn)",
        "url": "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/diamonds.csv",
        "source": "GitHub · seaborn-data",
        "description": "Diamond carat, cut, color, clarity, dimensions, and price.",
        "target_hint": "price",
        "keywords": ["diamond", "diamonds", "jewelry", "carat", "price"],
    },
    {
        "id": "public_mpg",
        "title": "Auto MPG Fuel Efficiency (Seaborn)",
        "url": "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/mpg.csv",
        "source": "GitHub · seaborn-data",
        "description": "Car cylinders, horsepower, weight, acceleration, and fuel efficiency (mpg).",
        "target_hint": "mpg",
        "keywords": ["car", "auto", "mpg", "fuel", "vehicle", "mileage", "horsepower"],
    },
    {
        "id": "public_tips",
        "title": "Restaurant Tips (Seaborn)",
        "url": "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/tips.csv",
        "source": "GitHub · seaborn-data",
        "description": "Total bill, party size, day/time, and tip amounts.",
        "target_hint": "tip",
        "keywords": ["tip", "tips", "restaurant", "bill", "dining"],
    },
    {
        "id": "public_diabetes",
        "title": "Pima Indians Diabetes (Plotly Datasets)",
        "url": "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv",
        "source": "GitHub · plotly/datasets",
        "description": "Diagnostic measurements (glucose, BMI, age, blood pressure) and diabetes outcome.",
        "target_hint": "Outcome",
        "keywords": ["diabetes", "glucose", "bmi", "medical", "health", "insulin"],
    },
    {
        "id": "public_heart",
        "title": "Heart Disease Indicators (Plotly Datasets)",
        "url": "https://raw.githubusercontent.com/plotly/datasets/master/heart.csv",
        "source": "GitHub · plotly/datasets",
        "description": "Clinical measurements (age, cholesterol, blood pressure, chest pain) and heart disease.",
        "target_hint": "target",
        "keywords": ["heart", "cardiac", "cholesterol", "blood pressure", "medical", "disease"],
    },
]


def _extract_url(query: str) -> str | None:
    match = re.search(r"https?://[^\s<>'\"]+", query or "")
    return match.group(0).rstrip(".,);") if match else None


def _extract_city(query: str) -> str:
    match = re.search(r"\b(?:in|for|at)\s+([A-Za-z][A-Za-z\s]{1,28})$", (query or "").strip(), re.I)
    if match:
        candidate = match.group(1).strip()
        if candidate.lower() not in {"weather", "forecast", "rain", "temperature", "climate"}:
            return candidate
    return "London"


def _detect_finance_symbol(query: str) -> tuple[str, str, str] | None:
    text = (query or "").casefold()
    for keyword, info in _FINANCE_SYMBOLS.items():
        if re.search(rf"\b{re.escape(keyword)}\b", text):
            return info
    if any(w in text for w in ("stock", "share price", "market", "crypto", "forex", "commodity")):
        # Check for an explicit uppercase ticker in original query
        ticker_match = re.search(r"\b([A-Z]{2,5})\b", query or "")
        if ticker_match and ticker_match.group(1) not in {"ML", "AI", "CSV", "USD"}:
            sym = ticker_match.group(1)
            return (sym, f"{sym.lower()}.us", f"Stock {sym}")
        return ("SPY", "spy.us", "S&P 500 ETF (SPY)")
    return None


def _build_market_features(df: pd.DataFrame, include_crash_target: bool = False) -> pd.DataFrame:
    work = df.copy()
    for col in ("Open", "High", "Low", "Close", "Volume"):
        if col in work.columns:
            work[col] = pd.to_numeric(work[col], errors="coerce")
    work = work.dropna(subset=["Close"]).reset_index(drop=True)
    work["Return_1d_Pct"] = (work["Close"].pct_change() * 100).round(3)
    work["MA_7"] = work["Close"].rolling(7).mean().round(3)
    work["MA_30"] = work["Close"].rolling(30).mean().round(3)
    work["Volatility_7d"] = work["Return_1d_Pct"].rolling(7).std().round(3)
    work["Next_Day_Close"] = work["Close"].shift(-1).round(3)
    work["Next_Day_Trend"] = np.where(work["Next_Day_Close"] >= work["Close"], "Up", "Down")
    if include_crash_target:
        next_ret = (work["Next_Day_Close"] - work["Close"]) / work["Close"] * 100
        # Flag sharp >1.5% drops or bottom decile drops as Crash_Risk
        threshold = min(-1.0, float(next_ret.quantile(0.15))) if next_ret.notna().sum() >= 20 else -1.5
        work["Crash_Risk"] = np.where(next_ret <= threshold, "High Risk", "Normal")
    cols = [c for c in ("Date", "Open", "High", "Low", "Close", "Volume", "Return_1d_Pct", "MA_7", "MA_30", "Volatility_7d", "Next_Day_Close", "Next_Day_Trend", "Crash_Risk") if c in work.columns]
    return work[cols].dropna().reset_index(drop=True)


def search_online_datasets(query: str, max_results: int = 8) -> tuple[list[OnlineDatasetOption], list[str]]:
    """Search public online sources for datasets matching the user's prediction goal.

    Returns (options, diagnostics). Never raises on network failure; reports diagnostics cleanly.
    """
    options: list[OnlineDatasetOption] = []
    diagnostics: list[str] = []
    q = (query or "").strip()
    if not q:
        return options, diagnostics

    # 1. Direct URL
    direct_url = _extract_url(q)
    if direct_url:
        options.append(
            OnlineDatasetOption(
                option_id="direct_url",
                title=f"Direct URL dataset ({direct_url.split('/')[-1][:40] or 'file'})",
                source="Direct URL",
                description=f"Download tabular file directly from {direct_url}",
                url=direct_url,
                kind="csv",
            )
        )

    # 2. Live Financial Market Data (Yahoo Finance + Stooq)
    fin = _detect_finance_symbol(q)
    if fin:
        yahoo_sym, stooq_sym, label = fin
        wants_crash = "crash" in q.casefold() or "drop" in q.casefold() or "risk" in q.casefold()
        options.append(
            OnlineDatasetOption(
                option_id=f"finance_{yahoo_sym}",
                title=f"{label} — 5Y Daily Market History",
                source="Yahoo Finance / Stooq (Live)",
                description="Daily OHLCV prices with 7-day & 30-day moving averages, volatility, next-day price, trend, and crash risk.",
                url=f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(yahoo_sym)}?range=5y&interval=1d",
                target_hint="Crash_Risk" if wants_crash else ("Next_Day_Close" if "price" in q.casefold() else "Next_Day_Trend"),
                kind="finance",
                meta={"yahoo": yahoo_sym, "stooq": stooq_sym, "crash": wants_crash},
            )
        )

    # 3. Live Weather Data (Open-Meteo)
    if any(w in q.casefold() for w in ("weather", "rain", "temperature", "forecast", "climate", "humidity")):
        city = _extract_city(q)
        options.append(
            OnlineDatasetOption(
                option_id=f"weather_{city.lower()}",
                title=f"Historical Daily Weather — {city}",
                source="Open-Meteo Archive (Live)",
                description="2 years of daily temperature, precipitation, wind speed, and Next-Day Rain / Temp targets.",
                url="https://archive-api.open-meteo.com/v1/archive",
                target_hint="Next_Day_Temp_Max" if "temp" in q.casefold() else "Rain_Tomorrow",
                kind="weather",
                meta={"city": city},
            )
        )

    # 4. Verified Public CSV Catalog matches
    q_lower = q.casefold()
    for entry in _PUBLIC_CSV_CATALOG:
        if any(kw in q_lower for kw in entry["keywords"]):
            options.append(
                OnlineDatasetOption(
                    option_id=entry["id"],
                    title=entry["title"],
                    source=entry["source"],
                    description=entry["description"],
                    url=entry["url"],
                    target_hint=entry["target_hint"],
                    kind="csv",
                )
            )

    # 5. Live OpenML Dataset Search
    tokens = [t for t in re.findall(r"[a-zA-Z0-9]+", q_lower) if t not in {"predict", "prediction", "which", "going", "to", "for", "the", "a", "an", "of", "my", "is", "are", "data", "dataset", "model", "train", "analyzer", "analyser", "what", "when", "how"}]
    search_terms = tokens[:3] if tokens else [q_lower[:30]]
    seen_openml: set[str] = set()
    for term in search_terms[:2]:
        if len(term) < 3:
            continue
        try:
            resp = requests.get(
                f"https://www.openml.org/api/v1/json/data/list/limit/6/status/active/data_name/{quote(term)}",
                headers=_HEADERS,
                timeout=_TIMEOUT,
            )
            if resp.status_code == 200:
                payload = resp.json()
                datasets = payload.get("data", {}).get("dataset", [])
                if isinstance(datasets, dict):
                    datasets = [datasets]
                for ds in datasets:
                    did = str(ds.get("did", ""))
                    file_id = str(ds.get("file_id", ""))
                    if not did or not file_id or did in seen_openml:
                        continue
                    seen_openml.add(did)
                    quals = {q_item.get("name"): q_item.get("value") for q_item in ds.get("quality", []) if isinstance(q_item, dict)}
                    n_inst = quals.get("NumberOfInstances", "?")
                    n_feat = quals.get("NumberOfFeatures", "?")
                    options.append(
                        OnlineDatasetOption(
                            option_id=f"openml_{did}",
                            title=f"{ds.get('name', 'OpenML Dataset')} (OpenML #{did})",
                            source="OpenML Repository (Live)",
                            description=f"~{n_inst} rows, {n_feat} features · format: {ds.get('format', 'CSV')}",
                            url=f"https://www.openml.org/data/get_csv/{file_id}/dataset_{did}.csv",
                            kind="openml",
                            meta={"did": did, "file_id": file_id},
                        )
                    )
        except Exception as exc:
            diagnostics.append(f"OpenML search unavailable ({type(exc).__name__}).")
            break

    # 6. Hugging Face Datasets Hub Search (tabular/CSV datasets)
    if len(options) < max_results and search_terms:
        hf_query = " ".join(search_terms[:2])
        try:
            resp = requests.get(
                f"https://huggingface.co/api/datasets?search={quote(hf_query)}&sort=downloads&direction=-1&limit=5",
                headers=_HEADERS,
                timeout=_TIMEOUT,
            )
            if resp.status_code == 200:
                for item in resp.json():
                    ds_id = item.get("id")
                    if not ds_id:
                        continue
                    options.append(
                        OnlineDatasetOption(
                            option_id=f"hf_{ds_id}",
                            title=f"{ds_id} (Hugging Face)",
                            source="Hugging Face Datasets (Live)",
                            description=(item.get("description") or "Public dataset via Hugging Face Datasets Server")[:140],
                            url=f"https://datasets-server.huggingface.co/rows?dataset={quote(ds_id)}&config=default&split=train&offset=0&length=100",
                            kind="huggingface",
                            meta={"dataset_id": ds_id},
                        )
                    )
        except Exception as exc:
            diagnostics.append(f"Hugging Face search unavailable ({type(exc).__name__}).")

    return options[:max_results], diagnostics


def _fetch_finance_df(option: OnlineDatasetOption) -> pd.DataFrame:
    meta = option.meta or {}
    yahoo_sym = meta.get("yahoo", "GC=F")
    stooq_sym = meta.get("stooq", "xauusd")
    wants_crash = bool(meta.get("crash", False))

    # Try Yahoo Finance first
    try:
        resp = requests.get(
            f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(yahoo_sym)}?range=5y&interval=1d",
            headers=_HEADERS,
            timeout=_TIMEOUT,
        )
        if resp.status_code == 200:
            chart = resp.json().get("chart", {}).get("result", [])
            if chart:
                entry = chart[0]
                timestamps = entry.get("timestamp", [])
                quote_data = entry.get("indicators", {}).get("quote", [{}])[0]
                if timestamps and quote_data:
                    raw = pd.DataFrame({
                        "Date": pd.to_datetime(timestamps, unit="s").strftime("%Y-%m-%d"),
                        "Open": quote_data.get("open"),
                        "High": quote_data.get("high"),
                        "Low": quote_data.get("low"),
                        "Close": quote_data.get("close"),
                        "Volume": quote_data.get("volume"),
                    })
                    return _build_market_features(raw, include_crash_target=wants_crash)
    except Exception:
        pass

    # Stooq CSV fallback
    resp = requests.get(f"https://stooq.com/q/d/l/?s={quote(stooq_sym)}&i=d", headers=_HEADERS, timeout=_TIMEOUT)
    resp.raise_for_status()
    raw = pd.read_csv(StringIO(resp.text))
    if raw.empty or "Close" not in raw.columns:
        raise ValueError("Market data provider returned no historical rows.")
    return _build_market_features(raw, include_crash_target=wants_crash)


def _fetch_weather_df(option: OnlineDatasetOption) -> pd.DataFrame:
    city = (option.meta or {}).get("city", "London")
    geo = requests.get(
        f"https://geocoding-api.open-meteo.com/v1/search?name={quote(city)}&count=1&language=en&format=json",
        headers=_HEADERS,
        timeout=_TIMEOUT,
    )
    geo.raise_for_status()
    results = geo.json().get("results", [])
    if not results:
        lat, lon = 51.5072, -0.1276
    else:
        lat, lon = results[0]["latitude"], results[0]["longitude"]

    end_dt = date.today() - timedelta(days=2)
    start_dt = end_dt - timedelta(days=730)
    weather = requests.get(
        "https://archive-api.open-meteo.com/v1/archive",
        params={
            "latitude": lat,
            "longitude": lon,
            "start_date": start_dt.isoformat(),
            "end_date": end_dt.isoformat(),
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,wind_speed_10m_max,relative_humidity_2m_mean",
            "timezone": "auto",
        },
        headers=_HEADERS,
        timeout=_TIMEOUT,
    )
    weather.raise_for_status()
    daily = weather.json().get("daily", {})
    df = pd.DataFrame({
        "Date": daily.get("time", []),
        "Temp_Max_C": daily.get("temperature_2m_max", []),
        "Temp_Min_C": daily.get("temperature_2m_min", []),
        "Precipitation_mm": daily.get("precipitation_sum", []),
        "Wind_Max_Kmh": daily.get("wind_speed_10m_max", []),
        "Humidity_Mean_Pct": daily.get("relative_humidity_2m_mean", []),
    })
    df = df.dropna().reset_index(drop=True)
    if len(df) < 12:
        raise ValueError("Not enough historical weather rows were returned.")
    df["Next_Day_Temp_Max"] = df["Temp_Max_C"].shift(-1)
    df["Rain_Tomorrow"] = np.where(df["Precipitation_mm"].shift(-1) > 0.5, "Yes", "No")
    return df.iloc[:-1].reset_index(drop=True)


def _fetch_huggingface_df(option: OnlineDatasetOption) -> pd.DataFrame:
    ds_id = (option.meta or {}).get("dataset_id", "")
    splits_resp = requests.get(
        f"https://datasets-server.huggingface.co/splits?dataset={quote(ds_id)}",
        headers=_HEADERS,
        timeout=_TIMEOUT,
    )
    splits_resp.raise_for_status()
    splits = splits_resp.json().get("splits", [])
    if not splits:
        raise ValueError("This Hugging Face dataset does not expose tabular splits via Datasets Server.")
    config = splits[0]["config"]
    split = splits[0]["split"]

    all_rows: list[dict[str, Any]] = []
    for offset in (0, 100, 200, 300, 400):
        r = requests.get(
            "https://datasets-server.huggingface.co/rows",
            params={"dataset": ds_id, "config": config, "split": split, "offset": offset, "length": 100},
            headers=_HEADERS,
            timeout=_TIMEOUT,
        )
        if r.status_code != 200:
            break
        batch = [item.get("row", {}) for item in r.json().get("rows", [])]
        if not batch:
            break
        all_rows.extend(batch)
        if len(batch) < 100:
            break
    if not all_rows:
        raise ValueError("No rows could be fetched from this Hugging Face dataset.")
    df = pd.DataFrame(all_rows)
    # Keep scalar-friendly columns
    keep = [c for c in df.columns if not df[c].apply(lambda v: isinstance(v, (dict, list))).any()]
    if not keep:
        raise ValueError("This dataset contains nested objects rather than flat tabular columns.")
    return df[keep].head(_MAX_ROWS)


def fetch_online_dataset(option: OnlineDatasetOption) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Download an OnlineDatasetOption into a clean DataFrame."""
    if option.kind == "finance":
        df = _fetch_finance_df(option)
    elif option.kind == "weather":
        df = _fetch_weather_df(option)
    elif option.kind == "huggingface":
        df = _fetch_huggingface_df(option)
    else:
        resp = requests.get(option.url, headers=_HEADERS, timeout=15)
        resp.raise_for_status()
        url_lower = option.url.lower()
        if url_lower.endswith((".xlsx", ".xls")):
            df = pd.read_excel(BytesIO(resp.content))
        elif url_lower.endswith(".json"):
            df = pd.read_json(BytesIO(resp.content))
        else:
            text = resp.text
            df = pd.read_csv(StringIO(text), nrows=_MAX_ROWS)

    if df.empty or len(df.columns) < 2:
        raise ValueError("The fetched online dataset was empty or did not contain multiple columns.")
    if len(df) > _MAX_ROWS:
        df = df.head(_MAX_ROWS).copy()

    # Clean OpenML quoted strings or '?' missing placeholders
    df = df.replace("?", np.nan)
    return df, {
        "title": option.title,
        "source": option.source,
        "url": option.url,
        "target_hint": option.target_hint,
        "rows": len(df),
        "columns": len(df.columns),
    }
