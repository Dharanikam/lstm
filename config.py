# ---------- Settings (edit these) ----------
TICKER = "^NSEI"        # NIFTY 50. Others: "RELIANCE.NS", "TCS.NS", "INFY.NS", "^BSESN" (SENSEX)
YEARS = 10              # years of daily history to download
WINDOW = 60             # LSTM looks at the last 60 trading days
EPOCHS = 100            # max epochs (early stopping will stop sooner)
BATCH_SIZE = 32
SEED = 42

DATA_PATH = "data/stock_data.csv"
LOG_PATH = "predictions/prediction_log.csv"
