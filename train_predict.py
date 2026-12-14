"""Step 2: train the LSTM, evaluate on held-out data, predict the NEXT trading day."""
import os, random, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from config import *
from utils import next_weekday, drop_incomplete_today

random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)
Path("outputs").mkdir(exist_ok=True); Path("predictions").mkdir(exist_ok=True)

# ---------- 1. Load data ----------
df = pd.read_csv(DATA_PATH, index_col="Date", parse_dates=True)
df = drop_incomplete_today(df)
print(f"Loaded {len(df)} rows: {df.index[0].date()} -> {df.index[-1].date()}")

# ---------- 2. Features (all use only past information) ----------
c = df["Close"]
f = pd.DataFrame(index=df.index)
f["ret"] = np.log(c / c.shift(1))                       # daily log return (also the target)
f["hl"] = (df["High"] - df["Low"]) / c                  # intraday range
f["oc"] = (df["Close"] - df["Open"]) / df["Open"]       # open->close move
f["vol_chg"] = np.log((df["Volume"] + 1) / (df["Volume"].shift(1) + 1))
f["ma_ratio"] = c / c.rolling(20).mean() - 1            # distance from 20-day average
f["volat20"] = f["ret"].rolling(20).std()               # 20-day volatility
f = f.replace([np.inf, -np.inf], np.nan).dropna()
df = df.loc[f.index]
F, close, dates = f.values, df["Close"].values, df.index
n = len(F)

# ---------- 3. Chronological split ----------
m = n - WINDOW                       # number of samples
train_end, val_end = int(m * 0.70), int(m * 0.85)
scaler = StandardScaler().fit(F[:WINDOW + train_end])    # fit on training period only
Fs = scaler.transform(F)

X = np.stack([Fs[i - WINDOW:i] for i in range(WINDOW, n)])
y = F[WINDOW:, 0]                    # next-day log return
prev = close[WINDOW - 1:n - 1]       # previous close (to rebuild price)
actual = close[WINDOW:]              # actual close
tdates = dates[WINDOW:]
y_std = y[:train_end].std()

Xtr, ytr = X[:train_end], y[:train_end] / y_std
Xva, yva = X[train_end:val_end], y[train_end:val_end] / y_std
Xte = X[val_end:]
print(f"Train {len(Xtr)} | Val {len(Xva)} | Test {len(Xte)} samples")

# ---------- 4. Model ----------
model = models.Sequential([
    layers.Input((WINDOW, F.shape[1])),
    layers.LSTM(64, return_sequences=True),
    layers.Dropout(0.2),
    layers.LSTM(32),
    layers.Dropout(0.2),
    layers.Dense(16, activation="relu"),
    layers.Dense(1),
])
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="huber")
model.summary()

hist = model.fit(
    Xtr, ytr, validation_data=(Xva, yva), epochs=EPOCHS, batch_size=BATCH_SIZE,
    shuffle=False, verbose=2,
    callbacks=[callbacks.EarlyStopping(patience=12, restore_best_weights=True),
               callbacks.ReduceLROnPlateau(patience=5, factor=0.5, min_lr=1e-5)])
model.save("outputs/lstm_model.keras")

# ---------- 5. Evaluate on the untouched test set ----------
pred_ret = model.predict(Xte, verbose=0).ravel() * y_std
p_prev, p_act, p_dt = prev[val_end:], actual[val_end:], tdates[val_end:]
p_lstm = p_prev * np.exp(pred_ret)
p_naive = p_prev                                    # baseline: "tomorrow = today"

def price_metrics(a, p):
    return {"RMSE": float(np.sqrt(mean_squared_error(a, p))),
            "MAE": float(mean_absolute_error(a, p)),
            "MAPE_%": float(np.mean(np.abs((a - p) / a)) * 100),
            "R2": float(r2_score(a, p))}

lstm_m, naive_m = price_metrics(p_act, p_lstm), price_metrics(p_act, p_naive)
act_ret = np.log(p_act / p_prev)
dir_acc = float(np.mean(np.sign(pred_ret) == np.sign(act_ret)) * 100)
up_rate = float(np.mean(act_ret > 0) * 100)

print("\n================ TEST RESULTS (data the model never saw) ================")
print(f"{'Metric':<10}{'LSTM':>14}{'Naive baseline':>18}")
for k in lstm_m:
    print(f"{k:<10}{lstm_m[k]:>14.4f}{naive_m[k]:>18.4f}")
print(f"Price accuracy (100 - MAPE): {100 - lstm_m['MAPE_%']:.2f}%")
print(f"Direction accuracy (up/down): {dir_acc:.2f}%   (market was up {up_rate:.2f}% of days)")
print("=========================================================================")
json.dump({"ticker": TICKER, "lstm": lstm_m, "naive": naive_m,
           "direction_accuracy_%": dir_acc, "up_day_rate_%": up_rate},
          open("outputs/metrics.json", "w"), indent=2)

# ---------- 6. Plots ----------
plt.figure(figsize=(8, 4))
plt.plot(hist.history["loss"], label="train"); plt.plot(hist.history["val_loss"], label="validation")
plt.title("Training loss"); plt.xlabel("epoch"); plt.legend(); plt.tight_layout()
plt.savefig("outputs/loss_curve.png", dpi=120); plt.close()

k = min(120, len(p_act))
plt.figure(figsize=(11, 5))
plt.plot(p_dt[-k:], p_act[-k:], label="Actual", lw=2)
plt.plot(p_dt[-k:], p_lstm[-k:], label="LSTM prediction", lw=1.5)
plt.plot(p_dt[-k:], p_naive[-k:], label="Naive (yesterday)", lw=1, alpha=0.6, ls="--")
plt.title(f"{TICKER}: next-day close, last {k} test days"); plt.legend(); plt.tight_layout()
plt.savefig("outputs/test_predictions.png", dpi=120); plt.close()

# ---------- 7. Predict the NEXT trading day ----------
x_last = Fs[-WINDOW:][None, ...]
next_ret = float(model.predict(x_last, verbose=0).ravel()[0] * y_std)
last_close, last_date = float(close[-1]), dates[-1]
pred_price = last_close * float(np.exp(next_ret))
target_date = next_weekday(last_date)

row = pd.DataFrame([{
    "ticker": TICKER, "last_data_date": last_date.date(),
    "predicted_for_date": target_date.date(),
    "last_close": round(last_close, 2), "predicted_close": round(pred_price, 2),
    "predicted_direction": "UP" if pred_price > last_close else "DOWN",
    "created_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")}])
if os.path.exists(LOG_PATH):
    old = pd.read_csv(LOG_PATH)
    old = old[~((old["ticker"] == TICKER) & (old["last_data_date"].astype(str) == str(last_date.date())))]
    row = pd.concat([old, row], ignore_index=True)
row.to_csv(LOG_PATH, index=False)

print("\n================ NEXT-DAY PREDICTION ================")
print(f"Ticker           : {TICKER}")
print(f"Last close ({last_date.date()}): {last_close:,.2f}")
print(f"Predicted close ({target_date.date()}): {pred_price:,.2f}  ({'UP' if pred_price > last_close else 'DOWN'})")
print(f"Saved to {LOG_PATH}")
print("Tomorrow after 3:45 PM IST run:  python verify_prediction.py")
