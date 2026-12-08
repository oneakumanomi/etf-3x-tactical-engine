import numpy as np
import pandas as pd
import yfinance as yf


def fetch_ohlcv(ticker: str, period: str = "5y", interval: str = "1d") -> pd.DataFrame:
    df = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()

    # Medias móviles (Cruce Dorado / Muerte)
    d["SMA50"] = d["Close"].rolling(50).mean()
    d["SMA200"] = d["Close"].rolling(200).mean()

    # Retorno diario y Volumen Relativo (RVOL 20d)
    d["Ret1D"] = d["Close"].pct_change()
    d["VolAvg20"] = d["Volume"].rolling(20).mean()
    d["RVOL"] = d["Volume"] / d["VolAvg20"]

    # Soportes y Resistencias dinámicos (20 días previos)
    d["Res20"] = d["High"].shift(1).rolling(20).max()
    d["Sup20"] = d["Low"].shift(1).rolling(20).min()

    # On-Balance Volume (OBV)
    direction = np.sign(d["Close"].diff()).fillna(0)
    d["OBV"] = (direction * d["Volume"]).cumsum()
    d["OBV_MA10"] = d["OBV"].rolling(10).mean()

    # Chaikin Money Flow (CMF 20d - Proxy de flujo de capital y A/D)
    hl_range = (d["High"] - d["Low"]).replace(0, np.nan)
    mf_multiplier = ((d["Close"] - d["Low"]) - (d["High"] - d["Close"])) / hl_range
    mf_volume = mf_multiplier.fillna(0) * d["Volume"]
    d["CMF"] = mf_volume.rolling(20).sum() / d["Volume"].rolling(20).sum()

    # RSI (14)
    delta = d["Close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    d["RSI"] = 100 - (100 / (1 + rs))

    # Detección de divergencias (ventana de 10 sesiones)
    price_low_10 = d["Low"].rolling(10).min()
    price_prev_low = d["Low"].shift(10).rolling(10).min()
    rsi_low_10 = d["RSI"].rolling(10).min()
    rsi_prev_low = d["RSI"].shift(10).rolling(10).min()
    d["Bull_Div"] = (price_low_10 < price_prev_low) & (rsi_low_10 > rsi_prev_low) & (d["RSI"] < 42)

    price_high_10 = d["High"].rolling(10).max()
    price_prev_high = d["High"].shift(10).rolling(10).max()
    rsi_high_10 = d["RSI"].rolling(10).max()
    rsi_prev_high = d["RSI"].shift(10).rolling(10).max()
    d["Bear_Div"] = (price_high_10 > price_prev_high) & (rsi_high_10 < rsi_prev_high) & (d["RSI"] > 62)

    return d


def get_intraday_vwap(ticker: str) -> float | None:
    df_intra = fetch_ohlcv(ticker, period="5d", interval="15m")
    if df_intra.empty:
        return None
    last_day = df_intra.index[-1].date()
    today_df = df_intra[df_intra.index.date == last_day]
    if today_df.empty or today_df["Volume"].sum() == 0:
        return None
    typical_price = (today_df["High"] + today_df["Low"] + today_df["Close"]) / 3
    return float((typical_price * today_df["Volume"]).sum() / today_df["Volume"].sum())
