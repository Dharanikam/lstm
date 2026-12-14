# Stock Price LSTM (real data, next-day prediction + verification)

Default: NIFTY 50 (`^NSEI`). Change `TICKER` in `config.py` (e.g. `RELIANCE.NS`, `TCS.NS`).

## Setup (VS Code terminal, Python 3.10-3.12)
    python -m venv venv
    venv\Scripts\activate          # Windows   (Mac/Linux: source venv/bin/activate)
    pip install -r requirements.txt

## Daily workflow
1. After market close (3:45 PM IST or later, Mon-Fri):

       python fetch_data.py        # downloads REAL data from Yahoo Finance
       python train_predict.py     # trains LSTM, prints test accuracy, predicts next trading day

2. The next trading day, after 3:45 PM IST:

       python verify_prediction.py # fetches the real close and compares

Each run appends to `predictions/prediction_log.csv`, so verification accumulates over days.

## Outputs (`outputs/`)
`metrics.json`, `loss_curve.png`, `test_predictions.png`, `lstm_model.keras`, `verification_results.csv`

## How the model works
- Input: last 60 trading days of 6 features (return, range, open-close, volume change, MA ratio, volatility)
- Target: next-day log return, converted back to a price
- Chronological 70/15/15 train/val/test split; scaler fitted on training data only (no leakage)
- Compared against the naive baseline "tomorrow = today"

## Reading the results honestly
Daily prices are very close to a random walk. Price accuracy will look high (~98-99%) because prices
barely move day to day, but the naive baseline scores similarly. The meaningful numbers are
whether LSTM error beats the naive error and whether direction accuracy is above ~50-55%.
This is a learning project, not trading advice.
