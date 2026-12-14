"""Step 1: download REAL historical prices and save to data/stock_data.csv"""
from pathlib import Path
from config import TICKER, YEARS, DATA_PATH
from utils import download_prices

if __name__ == "__main__":
    df = download_prices(TICKER, period=f"{YEARS}y")
    Path(DATA_PATH).parent.mkdir(exist_ok=True)
    df.to_csv(DATA_PATH)
    print(f"Saved {len(df)} rows for {TICKER}")
    print(f"From {df.index[0].date()} to {df.index[-1].date()}")
    print(df.tail())
