"""
Deep Learning Part A — Time-Series Forecasting: RNN vs LSTM (from scratch, numpy only)
Task: predict tomorrow's temp_max in Lahore from the previous 14 days.
Data: data/lahore_daily_weather_2024_2026.csv (Open-Meteo archive, 2024-01-01 to 2026-12-06)

Run:  python3 train.py
Outputs:
  models/rnn_weights.npz, models/lstm_weights.npz
  models/training_curves.png
  results.json  (test RMSE/MAE + example predictions, used to write RESULTS.md)
"""

import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RNG = np.random.default_rng(42)
SEQ_LEN = 14
HIDDEN = 32
EPOCHS = 50
LR = 0.01
BATCH = 64

# ---------------------------------------------------------------- data
rows = []
with open("data/lahore_daily_weather_2024_2026.csv") as f:
    for r in csv.DictReader(f):
        rows.append([float(r["temp_max"]), float(r["temp_min"]),
                     float(r["temp_mean"]), float(r["precipitation"])])
data = np.array(rows)                       # (1071, 4)
dates = []
with open("data/lahore_daily_weather_2024_2026.csv") as f:
    for r in csv.DictReader(f):
        dates.append(r["date"])
dates = np.array(dates)

# chronological split of the raw days FIRST (70 / 15 / 15), then build windows
n = len(data)
n_train = int(n * 0.70)
n_val = int(n * 0.15)
train_raw, val_raw, test_raw = data[:n_train], data[n_train:n_train + n_val], data[n_train + n_val:]

# normalise with TRAIN statistics only (no leakage from val/test)
mu = train_raw.mean(axis=0)
sd = train_raw.std(axis=0)
sd[sd == 0] = 1.0

def make_windows(arr, dates_arr):
    """14-day windows -> next day's temp_max (feature 0)."""
    X, y, d = [], [], []
    a = (arr - mu) / sd
    for i in range(len(arr) - SEQ_LEN):
        X.append(a[i:i + SEQ_LEN])
        y.append(a[i + SEQ_LEN, 0])          # normalised temp_max of the target day
        d.append(dates_arr[i + SEQ_LEN])
    return np.array(X), np.array(y), np.array(d)

Xtr, ytr, dtr = make_windows(train_raw, dates[:n_train])
Xva, yva, dva = make_windows(val_raw, dates[n_train:n_train + n_val])
Xte, yte, dte = make_windows(test_raw, dates[n_train + n_val:])
print(f"windows: train={len(Xtr)} val={len(Xva)} test={len(Xte)}")
print(f"train days {dates[0]}..{dates[n_train-1]} | val {dates[n_train]}..{dates[n_train+n_val-1]} | test {dates[n_train+n_val]}..{dates[-1]}")

def denorm_temp_max(z):
    return z * sd[0] + mu[0]

def rmse_mae(y_true, y_pred):
    e = y_true - y_pred
    return float(np.sqrt(np.mean(e ** 2))), float(np.mean(np.abs(e)))

def adam_init(params):
    return {k: {"m": np.zeros_like(v), "v": np.zeros_like(v)} for k, v in params.items()}

def adam_step(params, grads, state, t, lr=LR, b1=0.9, b2=0.999, eps=1e-8):
    for k in params:
        g = grads[k]
        s = state[k]
        s["m"] = b1 * s["m"] + (1 - b1) * g
        s["v"] = b2 * s["v"] + (1 - b2) * g * g
        mhat = s["m"] / (1 - b1 ** t)
        vhat = s["v"] / (1 - b2 ** t)
        params[k] -= lr * mhat / (np.sqrt(vhat) + eps)

# ---------------------------------------------------------------- RNN
class RNN:
    def __init__(self, inp=4, hid=HIDDEN, out=1):
        s = 1.0 / np.sqrt(hid)
        self.p = {
            "Wxh": RNG.uniform(-s, s, (hid, inp)),
            "Whh": RNG.uniform(-s, s, (hid, hid)),
            "bh": np.zeros(hid),
            "Why": RNG.uniform(-s, s, (out, hid)),
            "by": np.zeros(out),
        }

    def forward(self, X):
        # X: (B, T, inp) -> predictions (B,), caches hidden states
        B, T, _ = X.shape
        h = np.zeros((B, self.p["Whh"].shape[0]))
        hs = [h]
        for t in range(T):
            h = np.tanh(X[:, t] @ self.p["Wxh"].T + h @ self.p["Whh"].T + self.p["bh"])
            hs.append(h)
        y = hs[-1] @ self.p["Why"].T + self.p["by"]
        return y[:, 0], hs

    def loss_grads(self, X, y):
        B, T, _ = X.shape
        pred, hs = self.forward(X)
        diff = pred - y
        loss = np.mean(diff ** 2)
        g = {k: np.zeros_like(v) for k, v in self.p.items()}
        dy = 2 * diff / B
        g["Why"] = dy[:, None].T @ hs[-1]
        g["by"] = np.array([dy.sum()])
        dh = dy[:, None] @ self.p["Why"]          # (B, hid)
        for t in reversed(range(T)):
            dt = dh * (1 - hs[t + 1] ** 2)        # tanh derivative
            g["bh"] += dt.sum(axis=0)
            g["Wxh"] += dt.T @ X[:, t]
            g["Whh"] += dt.T @ hs[t]
            dh = dt @ self.p["Whh"]
        # gradient clipping (keeps the simple RNN stable)
        for k in g:
            np.clip(g[k], -5, 5, out=g[k])
        return loss, g

    def predict(self, X):
        return self.forward(X)[0]

# ---------------------------------------------------------------- LSTM
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

class LSTM:
    def __init__(self, inp=4, hid=HIDDEN, out=1):
        s = 1.0 / np.sqrt(hid)
        self.p = {
            "W": RNG.uniform(-s, s, (4 * hid, inp + hid)),   # stacked i,f,g,o
            "b": np.zeros(4 * hid),
            "Wy": RNG.uniform(-s, s, (out, hid)),
            "by": np.zeros(out),
        }
        self.hid = hid

    def forward(self, X):
        B, T, _ = X.shape
        H = self.hid
        h = np.zeros((B, H))
        c = np.zeros((B, H))
        cache = []
        for t in range(T):
            z = np.concatenate([X[:, t], h], axis=1)
            a = z @ self.p["W"].T + self.p["b"]
            i = sigmoid(a[:, 0 * H:1 * H])
            f = sigmoid(a[:, 1 * H:2 * H])
            g = np.tanh(a[:, 2 * H:3 * H])
            o = sigmoid(a[:, 3 * H:4 * H])
            c = f * c + i * g
            h = o * np.tanh(c)
            cache.append((z, i, f, g, o, c, h))
        y = h @ self.p["Wy"].T + self.p["by"]
        return y[:, 0], cache

    def loss_grads(self, X, y):
        B, T, _ = X.shape
        H = self.hid
        pred, cache = self.forward(X)
        diff = pred - y
        loss = np.mean(diff ** 2)
        g = {k: np.zeros_like(v) for k, v in self.p.items()}
        dy = 2 * diff / B
        h_last = cache[-1][6]
        g["Wy"] = dy[:, None].T @ h_last
        g["by"] = np.array([dy.sum()])
        dh = dy[:, None] @ self.p["Wy"]
        dc = np.zeros((B, H))
        for t in reversed(range(T)):
            z, i, f, gg, o, c, h = cache[t]
            c_prev = cache[t - 1][5] if t > 0 else np.zeros((B, H))
            tanh_c = np.tanh(c)
            dc = dc + dh * o * (1 - tanh_c ** 2)
            di = dc * gg
            df = dc * c_prev
            dg = dc * i
            do = dh * tanh_c
            da = np.zeros((B, 4 * H))
            da[:, 0 * H:1 * H] = di * i * (1 - i)
            da[:, 1 * H:2 * H] = df * f * (1 - f)
            da[:, 2 * H:3 * H] = dg * (1 - gg ** 2)
            da[:, 3 * H:4 * H] = do * o * (1 - o)
            g["b"] += da.sum(axis=0)
            g["W"] += da.T @ z
            dz = da @ self.p["W"]
            dh = dz[:, 4:]
            dc = dc * f
        for k in g:
            np.clip(g[k], -5, 5, out=g[k])
        return loss, g

    def predict(self, X):
        return self.forward(X)[0]

# ---------------------------------------------------------------- training loop
def train(model, name):
    state = adam_init(model.p)
    train_hist, val_hist = [], []
    step = 0
    for ep in range(1, EPOCHS + 1):
        idx = RNG.permutation(len(Xtr))
        tot = 0.0
        for s in range(0, len(idx), BATCH):
            b = idx[s:s + BATCH]
            step += 1
            loss, grads = model.loss_grads(Xtr[b], ytr[b])
            adam_step(model.p, grads, state, step)
            tot += loss * len(b)
        train_hist.append(tot / len(Xtr))
        val_hist.append(float(np.mean((model.predict(Xva) - yva) ** 2)))
        if ep % 10 == 0 or ep == 1:
            print(f"{name} epoch {ep:2d}/{EPOCHS}  train MSE {train_hist[-1]:.4f}  val MSE {val_hist[-1]:.4f}")
    return train_hist, val_hist

rnn = RNN()
rnn_tr, rnn_va = train(rnn, "RNN ")
lstm = LSTM()
lstm_tr, lstm_va = train(lstm, "LSTM")

# ---------------------------------------------------------------- evaluate on the held-out test set
def eval_model(model):
    pred_n = model.predict(Xte)
    pred = denorm_temp_max(pred_n)
    true = denorm_temp_max(yte)
    return rmse_mae(true, pred), pred, true

(r_rmse, r_mae), r_pred, r_true = eval_model(rnn)
(l_rmse, l_mae), l_pred, l_true = eval_model(lstm)
print(f"\nTEST  RNN  RMSE {r_rmse:.2f} C  MAE {r_mae:.2f} C")
print(f"TEST  LSTM RMSE {l_rmse:.2f} C  MAE {l_mae:.2f} C")

# ---------------------------------------------------------------- save weights
np.savez("models/rnn_weights.npz", **rnn.p)
np.savez("models/lstm_weights.npz", **lstm.p)

# ---------------------------------------------------------------- training curves
plt.figure(figsize=(9, 5))
ep = range(1, EPOCHS + 1)
plt.plot(ep, rnn_tr, label="RNN train")
plt.plot(ep, rnn_va, label="RNN val", linestyle="--")
plt.plot(ep, lstm_tr, label="LSTM train")
plt.plot(ep, lstm_va, label="LSTM val", linestyle="--")
plt.xlabel("Epoch")
plt.ylabel("MSE (normalised temp_max)")
plt.title("Training curves — RNN vs LSTM (Lahore temp_max, 14-day windows)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("models/training_curves.png", dpi=150)
plt.close()

# ---------------------------------------------------------------- results file
examples = []
for k in [0, len(dte) // 4, len(dte) // 2, 3 * len(dte) // 4, len(dte) - 1]:
    examples.append({
        "date": str(dte[k]),
        "actual_temp_max": round(float(r_true[k]), 1),
        "rnn_pred": round(float(r_pred[k]), 1),
        "lstm_pred": round(float(l_pred[k]), 1),
    })
results = {
    "dataset": {"rows": int(n), "first_date": str(dates[0]), "last_date": str(dates[-1]),
                "train_days": f"{dates[0]}..{dates[n_train-1]}",
                "val_days": f"{dates[n_train]}..{dates[n_train+n_val-1]}",
                "test_days": f"{dates[n_train+n_val]}..{dates[-1]}",
                "windows": {"train": len(Xtr), "val": len(Xva), "test": len(Xte)}},
    "test": {"rnn": {"rmse_c": round(r_rmse, 2), "mae_c": round(r_mae, 2)},
             "lstm": {"rmse_c": round(l_rmse, 2), "mae_c": round(l_mae, 2)}},
    "examples": examples,
    "train_history": {"rnn_train_mse": [round(v, 4) for v in rnn_tr],
                      "rnn_val_mse": [round(v, 4) for v in rnn_va],
                      "lstm_train_mse": [round(v, 4) for v in lstm_tr],
                      "lstm_val_mse": [round(v, 4) for v in lstm_va]},
}
with open("results.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nSaved: models/rnn_weights.npz, models/lstm_weights.npz, models/training_curves.png, results.json")
for e in examples:
    print(e)
