from datetime import datetime
from zoneinfo import ZoneInfo
import pandas as pd
import yfinance as yf


def download_prices(ticker, period="10y"):
    """Download daily OHLCV from Yahoo Finance and clean it."""
    df = yf.download(ticker, period=period, interval="1d",
                     auto_adjust=False, progress=False)
    if df is None or df.empty:
        raise RuntimeError(f"No data returned for {ticker}. Check internet/ticker.")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    df.index.name = "Date"
    return drop_incomplete_today(df)


def drop_incomplete_today(df):
    """If today's candle is still forming (before ~3:45 PM IST), drop it."""
    now = datetime.now(ZoneInfo("Asia/Kolkata"))
    if (df.index[-1].date() == now.date() and now.weekday() < 5
            and (now.hour, now.minute) < (15, 45)):
        print("Note: today's candle is incomplete (market still open) - ignoring it.")
        df = df.iloc[:-1]
    return df


def next_weekday(date):
    d = pd.Timestamp(date) + pd.Timedelta(days=1)
    while d.weekday() >= 5:
        d += pd.Timedelta(days=1)
    return d
