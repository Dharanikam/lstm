"""Step 3: run AFTER the next trading day closes. Compares saved predictions with real prices."""
import pandas as pd, numpy as np
from config import LOG_PATH
from utils import download_prices

log = pd.read_csv(LOG_PATH)
cache, rows = {}, []
for _, r in log.iterrows():
    t = r["ticker"]
    if t not in cache:
        cache[t] = download_prices(t, period="3mo")
    d = cache[t]
    after = d[d.index > pd.Timestamp(r["last_data_date"])]
    if after.empty:
        print(f"[{t}] actual price for {r['predicted_for_date']} not available yet (market not closed / data not updated).")
        continue
    act_date, act = after.index[0], float(after["Close"].iloc[0])
    pred, last = float(r["predicted_close"]), float(r["last_close"])
    err = pred - act
    rows.append({"ticker": t, "date": act_date.date(), "last_close": last,
                 "predicted": pred, "actual": round(act, 2),
                 "error": round(err, 2), "abs_pct_error": round(abs(err) / act * 100, 3),
                 "price_accuracy_%": round(100 - abs(err) / act * 100, 3),
                 "naive_abs_pct_error": round(abs(last - act) / act * 100, 3),
                 "direction_correct": (pred > last) == (act > last)})

if not rows:
    raise SystemExit("Nothing to verify yet.")
res = pd.DataFrame(rows)
res.to_csv("outputs/verification_results.csv", index=False)
pd.set_option("display.width", 200)
print("\n================ VERIFICATION ================")
print(res.to_string(index=False))
print("\n--- Summary ---")
print(f"Days verified          : {len(res)}")
print(f"Mean price accuracy    : {res['price_accuracy_%'].mean():.3f}%")
print(f"Mean abs % error (LSTM): {res['abs_pct_error'].mean():.3f}%")
print(f"Mean abs % error (naive 'tomorrow = today'): {res['naive_abs_pct_error'].mean():.3f}%")
print(f"Direction correct      : {res['direction_correct'].mean() * 100:.1f}%")
