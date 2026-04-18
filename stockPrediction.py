"""
Stock Price Prediction: Classical vs. Modern ML Methods
========================================================
Project: S&P 500 Stock Price Prediction
Stocks  : AAPL, MSFT, AMZN, GOOGL, NVDA, JPM, JNJ, XOM, AVGO, ORCL
Tasks   : (1) Regression  - predict next-day closing price
          (2) Classification - predict next-day price direction (Up/Down)
Models  : Logistic Regression, Random Forest, LSTM, Temporal Fusion Transformer (lite)
Improvements:
  [I1] Walk-Forward Cross-Validation (rolling window evaluation)
  [I2] Temporal Fusion Transformer with multi-head self-attention
"""

import os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (accuracy_score, f1_score, mean_squared_error,
                             mean_absolute_error, r2_score, confusion_matrix,
                             ConfusionMatrixDisplay)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")
np.random.seed(42)
torch.manual_seed(42)

# ── CONFIGURATION ─────────────────────────────────────────────────────
DATA_DIR   = Path(__file__).parent / "trainData"
OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

STOCKS     = ["AAPL","MSFT","AMZN","GOOGL","NVDA","JPM","JNJ","XOM","AVGO","ORCL"]
SEQ_LEN    = 20
BATCH_SIZE = 32
LSTM_EPOCHS = 30
TFT_EPOCHS  = 30
N_FOLDS     = 5
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── FEATURE ENGINEERING ───────────────────────────────────────────────

def load_stock(ticker):
    df = pd.read_csv(DATA_DIR / f"{ticker}_data.csv", parse_dates=["date"])
    df.sort_values("date", inplace=True)
    df.reset_index(drop=True, inplace=True)
    df.rename(columns={"close":"Close","open":"Open","high":"High",
                       "low":"Low","volume":"Volume"}, inplace=True)
    return df

def add_features(df):
    c = df["Close"].copy()
    df["MA5"]  = c.rolling(5).mean()
    df["MA10"] = c.rolling(10).mean()
    df["MA20"] = c.rolling(20).mean()
    df["EMA12"] = c.ewm(span=12, adjust=False).mean()
    df["EMA26"] = c.ewm(span=26, adjust=False).mean()
    df["MACD"]        = df["EMA12"] - df["EMA26"]
    df["MACD_signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    delta = c.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    df["RSI"] = 100 - 100 / (1 + gain / (loss + 1e-9))
    roll_std       = c.rolling(20).std()
    df["BB_width"] = 4 * roll_std / (df["MA20"] + 1e-9)
    df["log_ret"]    = np.log(c / c.shift(1))
    df["Volatility"] = df["log_ret"].rolling(10).std()
    df["Vol_ratio"]  = df["Volume"] / df["Volume"].rolling(10).mean()
    df["Mom5"]  = c - c.shift(5)
    df["Mom10"] = c - c.shift(10)
    df["Target_reg"] = c.shift(-1)
    df["Target_cls"] = (c.shift(-1) > c).astype(int)
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

FEAT_COLS = ["Open","High","Low","Close","Volume",
             "MA5","MA10","MA20","EMA12","EMA26",
             "MACD","MACD_signal","RSI","BB_width",
             "Volatility","Vol_ratio","Mom5","Mom10","log_ret"]

def make_sequences(df, seq_len):
    scaler = MinMaxScaler()
    data   = scaler.fit_transform(df[FEAT_COLS].values)
    X, yr, yc, y_logret, y_lastclose = [], [], [], [], []
    for i in range(seq_len, len(df)):
        X.append(data[i-seq_len:i])
        yr.append(df["Target_reg"].iloc[i])
        yc.append(df["Target_cls"].iloc[i])
        # Log-return target: log(next_close / current_close)
        cur_close  = df["Close"].iloc[i]
        next_close = df["Target_reg"].iloc[i]
        y_logret.append(np.log(next_close / (cur_close + 1e-9)))
        y_lastclose.append(cur_close)          # anchor for reconstruction
    return (np.array(X, dtype=np.float32),
            np.array(yr, dtype=np.float32),
            np.array(yc, dtype=np.int64),
            scaler,
            np.array(y_logret, dtype=np.float32),
            np.array(y_lastclose, dtype=np.float32))

# ── WALK-FORWARD CV [IMPROVEMENT 1] ───────────────────────────────────

def wf_splits(n, n_folds=5):
    fold_size = n // (n_folds + 1)
    for k in range(1, n_folds + 1):
        train_end = k * fold_size
        test_end  = min(train_end + fold_size, n)
        if test_end > n: break
        yield np.arange(0, train_end), np.arange(train_end, test_end)

# ── CLASSICAL MODELS ──────────────────────────────────────────────────

def classical_cls(X_flat, y_cls):
    res = {m: {"acc":[],"f1":[]} for m in ["LogReg","RF"]}
    for tr, te in wf_splits(len(X_flat), N_FOLDS):
        for name, clf in [("LogReg", LogisticRegression(max_iter=500)),
                          ("RF",     RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42))]:
            clf.fit(X_flat[tr], y_cls[tr])
            p = clf.predict(X_flat[te])
            res[name]["acc"].append(accuracy_score(y_cls[te], p))
            res[name]["f1"].append(f1_score(y_cls[te], p, zero_division=0))
    return {m: {"acc_mean":np.mean(v["acc"]), "acc_std":np.std(v["acc"]),
                "f1_mean":np.mean(v["f1"]),  "f1_std":np.std(v["f1"])}
            for m, v in res.items()}

def classical_reg(X_flat, y_reg):
    res = {m: {"rmse":[],"mae":[],"r2":[]} for m in ["Ridge","RF"]}
    for tr, te in wf_splits(len(X_flat), N_FOLDS):
        for name, reg in [("Ridge", Ridge(alpha=1.0)),
                          ("RF",    RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42))]:
            reg.fit(X_flat[tr], y_reg[tr])
            p = reg.predict(X_flat[te])
            res[name]["rmse"].append(np.sqrt(mean_squared_error(y_reg[te], p)))
            res[name]["mae"].append(mean_absolute_error(y_reg[te], p))
            res[name]["r2"].append(r2_score(y_reg[te], p))
    return {m: {"rmse_mean":np.mean(v["rmse"]), "rmse_std":np.std(v["rmse"]),
                "mae_mean":np.mean(v["mae"]),  "r2_mean":np.mean(v["r2"])}
            for m, v in res.items()}

# ── LSTM ──────────────────────────────────────────────────────────────

class LSTMModel(nn.Module):
    def __init__(self, inp, hidden=64, layers=2, out=1, drop=0.2):
        super().__init__()
        self.lstm = nn.LSTM(inp, hidden, layers, batch_first=True, dropout=drop)
        self.fc   = nn.Linear(hidden, out)
    def forward(self, x):
        o, _ = self.lstm(x)
        return self.fc(o[:, -1, :])

def run_lstm(X, y, task="reg"):
    res = {"rmse":[],"mae":[],"r2":[],"acc":[],"f1":[]}
    ni  = X.shape[2]
    for tr, te in wf_splits(len(X), N_FOLDS):
        Xtr = torch.tensor(X[tr]).to(DEVICE)
        Xte = torch.tensor(X[te]).to(DEVICE)
        if task == "reg":
            ytr = torch.tensor(y[tr]).unsqueeze(1).to(DEVICE)
            m   = LSTMModel(ni, out=1).to(DEVICE); crit = nn.MSELoss()
        else:
            ytr = torch.tensor(y[tr]).to(DEVICE)
            m   = LSTMModel(ni, out=2).to(DEVICE); crit = nn.CrossEntropyLoss()
        opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-5)
        ld  = DataLoader(TensorDataset(Xtr, ytr), BATCH_SIZE, shuffle=False)
        m.train()
        for _ in range(LSTM_EPOCHS):
            for xb, yb in ld:
                opt.zero_grad(); crit(m(xb), yb).backward(); opt.step()
        m.eval()
        with torch.no_grad(): p = m(Xte).cpu().numpy()
        if task == "reg":
            p = p.squeeze()
            res["rmse"].append(np.sqrt(mean_squared_error(y[te], p)))
            res["mae"].append(mean_absolute_error(y[te], p))
            res["r2"].append(r2_score(y[te], p))
        else:
            pc = np.argmax(p, axis=1)
            res["acc"].append(accuracy_score(y[te], pc))
            res["f1"].append(f1_score(y[te], pc, zero_division=0))
    if task == "reg":
        return {"rmse_mean":np.mean(res["rmse"]),"rmse_std":np.std(res["rmse"]),
                "mae_mean":np.mean(res["mae"]),  "r2_mean":np.mean(res["r2"])}
    return {"acc_mean":np.mean(res["acc"]),"acc_std":np.std(res["acc"]),
            "f1_mean":np.mean(res["f1"]), "f1_std":np.std(res["f1"])}

# ── TEMPORAL FUSION TRANSFORMER [IMPROVEMENT 2] ───────────────────────
#
# Key fix: TFT regression predicts LOG-RETURNS (stationary) instead of
# raw price levels.  This eliminates the distribution-shift problem that
# caused the flat-line prediction when training and test price ranges
# differ across walk-forward folds.
#
# Pipeline for regression:
#   train  → predict log_return = log(next_close / cur_close)
#   infer  → predicted_price = cur_close * exp(predicted_log_return)
#
# This keeps the target stationary (mean ≈ 0, bounded) and allows the
# model to generalise across folds with very different price levels.
# ──────────────────────────────────────────────────────────────────────

class MHSA(nn.Module):
    def __init__(self, d, h=4, drop=0.1):
        super().__init__()
        self.dh = d // h; self.h = h
        self.qkv = nn.Linear(d, 3*d)
        self.out  = nn.Linear(d, d)
        self.drop = nn.Dropout(drop)
    def forward(self, x):
        B,T,D = x.shape
        qkv = self.qkv(x).reshape(B,T,3,self.h,self.dh).permute(2,0,3,1,4)
        q,k,v = qkv[0],qkv[1],qkv[2]
        a = torch.softmax((q @ k.transpose(-2,-1)) * self.dh**-0.5, dim=-1)
        return self.out((self.drop(a) @ v).transpose(1,2).reshape(B,T,D))

class GRN(nn.Module):
    def __init__(self, d, drop=0.1):
        super().__init__()
        self.fc1=nn.Linear(d,d); self.fc2=nn.Linear(d,d)
        self.gate=nn.Linear(d,d); self.norm=nn.LayerNorm(d)
        self.drop=nn.Dropout(drop)
    def forward(self, x):
        h = self.drop(torch.relu(self.fc1(x)))
        return self.norm(x + torch.sigmoid(self.gate(x)) * self.fc2(h))

class TFT(nn.Module):
    """
    Lightweight TFT-inspired model.
    Ref: Lim et al. (2021), IJF — Temporal Fusion Transformers.

    Architecture:
      Input projection → GRN × 2 → Multi-head Self-Attention (4 heads)
      → LayerNorm + residual → GRN → output head (last timestep)

    For regression: predicts log-return (stationary target).
    For classification: predicts Up/Down logits directly.
    """
    def __init__(self, inp, d=64, h=4, out=1, drop=0.1):
        super().__init__()
        self.proj = nn.Linear(inp, d)
        self.grn1 = GRN(d, drop); self.grn2 = GRN(d, drop)
        self.attn = MHSA(d, h, drop)
        self.norm = nn.LayerNorm(d)
        self.grn3 = GRN(d, drop)
        self.head = nn.Linear(d, out)
    def forward(self, x):
        x = self.grn2(self.grn1(self.proj(x)))
        x = self.norm(x + self.attn(x))
        return self.head(self.grn3(x)[:, -1, :])


def _train_tft_model(model, Xtr, ytr, epochs, lr=5e-4, task="reg"):
    """Train a TFT model and return it. Shared by run_tft and pred_vs_actual."""
    crit = nn.MSELoss() if task == "reg" else nn.CrossEntropyLoss()
    opt  = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    # Warmup for 5 epochs then cosine annealing — more stable than pure cosine
    def lr_lambda(epoch):
        if epoch < 5:
            return (epoch + 1) / 5.0
        progress = (epoch - 5) / max(1, epochs - 5)
        return 0.5 * (1.0 + np.cos(np.pi * progress))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    ld = DataLoader(TensorDataset(Xtr, ytr), BATCH_SIZE, shuffle=True)
    model.train()
    for _ in range(epochs):
        for xb, yb in ld:
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
        sched.step()
    return model


def run_tft(X, y, task="reg", y_logret=None, y_lastclose=None):
    """
    Walk-forward TFT evaluation.

    Regression improvement: train on log-returns (y_logret), then convert
    predicted log-returns back to price levels for metric computation.
    This ensures the model sees a stationary target across all folds.
    """
    res = {"rmse":[],"mae":[],"r2":[],"acc":[],"f1":[]}
    ni  = X.shape[2]

    for tr, te in wf_splits(len(X), N_FOLDS):
        Xtr = torch.tensor(X[tr]).to(DEVICE)
        Xte = torch.tensor(X[te]).to(DEVICE)

        if task == "reg":
            # ── Use log-return as training target (stationary) ──────
            lr_tr = torch.tensor(y_logret[tr]).unsqueeze(1).to(DEVICE)
            m = TFT(ni, out=1).to(DEVICE)
            m = _train_tft_model(m, Xtr, lr_tr, TFT_EPOCHS, lr=5e-4, task="reg")

            m.eval()
            with torch.no_grad():
                pred_logret = m(Xte).cpu().numpy().squeeze()

            # Reconstruct price: next_close = cur_close * exp(log_return)
            pred_price = y_lastclose[te] * np.exp(pred_logret)
            actual_price = y[te]

            res["rmse"].append(np.sqrt(mean_squared_error(actual_price, pred_price)))
            res["mae"].append(mean_absolute_error(actual_price, pred_price))
            res["r2"].append(r2_score(actual_price, pred_price))

        else:
            ytr = torch.tensor(y[tr]).to(DEVICE)
            m = TFT(ni, out=2).to(DEVICE)
            m = _train_tft_model(m, Xtr, ytr, TFT_EPOCHS, lr=5e-4, task="cls")

            m.eval()
            with torch.no_grad():
                p = m(Xte).cpu().numpy()
            pc = np.argmax(p, axis=1)
            res["acc"].append(accuracy_score(y[te], pc))
            res["f1"].append(f1_score(y[te], pc, zero_division=0))

    if task == "reg":
        return {"rmse_mean":np.mean(res["rmse"]),"rmse_std":np.std(res["rmse"]),
                "mae_mean":np.mean(res["mae"]),  "r2_mean":np.mean(res["r2"])}
    return {"acc_mean":np.mean(res["acc"]),"acc_std":np.std(res["acc"]),
            "f1_mean":np.mean(res["f1"]), "f1_std":np.std(res["f1"])}

# ── VISUALISATION ─────────────────────────────────────────────────────

PALETTE = {"LogReg":"#4C72B0","Ridge":"#4C72B0",
           "RF":"#55A868","LSTM":"#C44E52","TFT":"#8172B3"}

def bar_chart_cls(all_cls):
    models = ["LogReg","RF","LSTM","TFT"]
    stocks = list(all_cls.keys()); n = len(stocks)
    x = np.arange(n); w = 0.2
    fig, ax = plt.subplots(figsize=(14,5))
    for i, mod in enumerate(models):
        vals = [all_cls[s][mod]["acc_mean"] for s in stocks]
        bars = ax.bar(x + i*w - 1.5*w, vals, w, label=mod, color=PALETTE[mod])
        for b in bars:
            ax.annotate(f"{b.get_height():.2f}",
                        xy=(b.get_x()+b.get_width()/2, b.get_height()),
                        xytext=(0,2), textcoords="offset points", ha="center", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(stocks, rotation=30, ha="right")
    ax.set_ylabel("Accuracy (Walk-Forward Mean)")
    ax.set_title("Classification Accuracy: Classical vs. Modern Models", fontsize=13, fontweight="bold")
    ax.legend(); ax.set_ylim(0,1); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR/"cls_accuracy_comparison.png", dpi=150); plt.close()
    print("  Saved cls_accuracy_comparison.png")

def bar_chart_reg(all_reg):
    models = ["Ridge","RF","LSTM","TFT"]
    stocks = list(all_reg.keys()); n = len(stocks)
    x = np.arange(n); w = 0.2
    fig, ax = plt.subplots(figsize=(14,5))
    for i, mod in enumerate(models):
        vals = [all_reg[s][mod]["rmse_mean"] for s in stocks]
        bars = ax.bar(x + i*w - 1.5*w, vals, w, label=mod, color=PALETTE[mod])
        for b in bars:
            ax.annotate(f"{b.get_height():.1f}",
                        xy=(b.get_x()+b.get_width()/2, b.get_height()),
                        xytext=(0,2), textcoords="offset points", ha="center", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(stocks, rotation=30, ha="right")
    ax.set_ylabel("RMSE (USD, Walk-Forward Mean)")
    ax.set_title("Regression RMSE: Classical vs. Modern Models", fontsize=13, fontweight="bold")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR/"reg_rmse_comparison.png", dpi=150); plt.close()
    print("  Saved reg_rmse_comparison.png")

def r2_heatmap(all_reg):
    models = ["Ridge","RF","LSTM","TFT"]
    stocks = list(all_reg.keys())
    mat = np.array([[all_reg[s][m]["r2_mean"] for m in models] for s in stocks])
    fig, ax = plt.subplots(figsize=(8,6))
    im = ax.imshow(mat, aspect="auto", cmap="RdYlGn", vmin=-0.1, vmax=1.0)
    ax.set_xticks(range(len(models))); ax.set_xticklabels(models, fontsize=11)
    ax.set_yticks(range(len(stocks))); ax.set_yticklabels(stocks, fontsize=10)
    for i in range(len(stocks)):
        for j in range(len(models)):
            ax.text(j, i, f"{mat[i,j]:.3f}", ha="center", va="center", fontsize=9)
    plt.colorbar(im, ax=ax, label="R²")
    ax.set_title("R² Score — Model × Stock", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR/"reg_r2_heatmap.png", dpi=150); plt.close()
    print("  Saved reg_r2_heatmap.png")

def pred_vs_actual_plot(ticker, X, y_reg, y_logret, y_lastclose):
    """
    Plot TFT (log-return based) and Ridge predictions vs actual close price
    on the last walk-forward fold for visual comparison.
    """
    splits = list(wf_splits(len(X), N_FOLDS))
    if not splits: return
    tr, te = splits[-1]

    # ── TFT: train on log-returns, reconstruct prices ────────────
    Xtr = torch.tensor(X[tr]).to(DEVICE)
    Xte = torch.tensor(X[te]).to(DEVICE)
    lr_tr = torch.tensor(y_logret[tr]).unsqueeze(1).to(DEVICE)

    m = TFT(X.shape[2], out=1).to(DEVICE)
    m = _train_tft_model(m, Xtr, lr_tr, TFT_EPOCHS, lr=5e-4, task="reg")

    m.eval()
    with torch.no_grad():
        pred_logret = m(Xte).cpu().numpy().squeeze()

    tft_prices = y_lastclose[te] * np.exp(pred_logret)

    # ── Ridge: train on raw prices for comparison ─────────────────
    from sklearn.linear_model import Ridge as RidgeSklearn
    Xf = X.reshape(len(X), -1)
    ridge = RidgeSklearn(alpha=1.0)
    ridge.fit(Xf[tr], y_reg[tr])
    ridge_prices = ridge.predict(Xf[te])

    actual = y_reg[te]

    # ── Metrics ───────────────────────────────────────────────────
    tft_rmse = np.sqrt(mean_squared_error(actual, tft_prices))
    tft_r2   = r2_score(actual, tft_prices)
    rdg_rmse = np.sqrt(mean_squared_error(actual, ridge_prices))
    rdg_r2   = r2_score(actual, ridge_prices)

    # ── Plot ──────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.plot(actual,      label="Actual",
            color="#2196F3", lw=1.5, zorder=3)
    ax.plot(tft_prices,  label=f"TFT (log-return) | RMSE={tft_rmse:.2f} R²={tft_r2:.3f}",
            color="#FF5722", lw=1.3, alpha=0.9, zorder=4)
    ax.plot(ridge_prices,label=f"Ridge             | RMSE={rdg_rmse:.2f} R²={rdg_r2:.3f}",
            color="#4CAF50", lw=1.0, alpha=0.75, linestyle="--", zorder=2)

    ax.set_title(f"TFT vs. Ridge: Predicted vs. Actual Close Price — {ticker}",
                 fontweight="bold", fontsize=12)
    ax.set_xlabel("Trading Days (Last Walk-Forward Test Fold)")
    ax.set_ylabel("Price (USD)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"pred_vs_actual_{ticker}.png", dpi=130)
    plt.close()
    print(f"  Saved pred_vs_actual_{ticker}.png  "
          f"[TFT RMSE={tft_rmse:.2f} R²={tft_r2:.3f} | "
          f"Ridge RMSE={rdg_rmse:.2f} R²={rdg_r2:.3f}]")

def cm_grid(all_cms):
    stocks = list(all_cms.keys())
    fig, axes = plt.subplots(2, 5, figsize=(18,7))
    for ax, t in zip(axes.flat, stocks):
        ConfusionMatrixDisplay(all_cms[t], display_labels=["Down","Up"]).plot(
            ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(t, fontsize=10, fontweight="bold")
        ax.set_xlabel(""); ax.set_ylabel("")
    fig.suptitle("Confusion Matrices — TFT Classification (Last Walk-Forward Fold)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR/"confusion_matrices.png", dpi=130); plt.close()
    print("  Saved confusion_matrices.png")

def wf_fold_plot(ticker, X_flat, y_cls):
    accs = []
    for tr, te in wf_splits(len(X_flat), N_FOLDS):
        rf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
        rf.fit(X_flat[tr], y_cls[tr])
        accs.append(accuracy_score(y_cls[te], rf.predict(X_flat[te])))
    fig, ax = plt.subplots(figsize=(7,4))
    ax.plot(range(1, len(accs)+1), accs, marker="o", color="#55A868")
    ax.axhline(np.mean(accs), ls="--", color="gray", label=f"Mean={np.mean(accs):.3f}")
    ax.set_xlabel("Walk-Forward Fold"); ax.set_ylabel("Accuracy")
    ax.set_title(f"Walk-Forward CV — Random Forest Classification ({ticker})", fontweight="bold")
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR/f"wf_fold_{ticker}.png", dpi=130); plt.close()
    print(f"  Saved wf_fold_{ticker}.png")

# ── EXPORT ────────────────────────────────────────────────────────────

def export_csv(all_cls, all_reg):
    cls_rows = [{"Stock":s,"Model":m,"Accuracy":round(v["acc_mean"],4),
                 "Acc_Std":round(v["acc_std"],4),"F1":round(v["f1_mean"],4),
                 "F1_Std":round(v["f1_std"],4)}
                for s,res in all_cls.items() for m,v in res.items()]
    pd.DataFrame(cls_rows).to_csv(OUTPUT_DIR/"results_classification.csv", index=False)

    reg_rows = [{"Stock":s,"Model":m,"RMSE":round(v["rmse_mean"],4),
                 "RMSE_Std":round(v["rmse_std"],4),"MAE":round(v["mae_mean"],4),
                 "R2":round(v["r2_mean"],4)}
                for s,res in all_reg.items() for m,v in res.items()]
    pd.DataFrame(reg_rows).to_csv(OUTPUT_DIR/"results_regression.csv", index=False)
    print("  Saved results_classification.csv & results_regression.csv")

def print_table(all_cls, all_reg):
    print("\n" + "="*72)
    print("  CLASSIFICATION  (Walk-Forward Mean Accuracy ± Std)")
    print("="*72)
    print(f"{'Stock':<8}{'LogReg':>16}{'RF':>16}{'LSTM':>16}{'TFT':>16}")
    print("-"*72)
    for s, res in all_cls.items():
        row = f"{s:<8}"
        for m in ["LogReg","RF","LSTM","TFT"]:
            row += f"  {res[m]['acc_mean']:.4f}±{res[m]['acc_std']:.3f}"
        print(row)
    print("\n" + "="*72)
    print("  REGRESSION  (Walk-Forward Mean RMSE | R²)")
    print("="*72)
    print(f"{'Stock':<8}{'Ridge':>16}{'RF':>16}{'LSTM':>16}{'TFT':>16}")
    print("-"*72)
    for s, res in all_reg.items():
        row = f"{s:<8}"
        for m in ["Ridge","RF","LSTM","TFT"]:
            row += f"  {res[m]['rmse_mean']:6.2f}|{res[m]['r2_mean']:.3f}"
        print(row)
    print("="*72)

# ── MAIN ──────────────────────────────────────────────────────────────

def main():
    print(f"\n{'='*60}")
    print("  Stock Prediction  |  Classical vs. Modern ML")
    print(f"  Device : {DEVICE}")
    print(f"  Stocks : {', '.join(STOCKS)}")
    print(f"{'='*60}\n")

    all_cls, all_reg, all_cms = {}, {}, {}

    for ticker in STOCKS:
        print(f"\n[{ticker}] ── loading & features ─────────────")
        df = add_features(load_stock(ticker))
        X, y_reg, y_cls, scaler, y_logret, y_lastclose = make_sequences(df, SEQ_LEN)
        Xf = X.reshape(len(X), -1)   # flattened for sklearn
        print(f"  Sequences: {X.shape}")

        print(f"[{ticker}] ── classical models ─────────────────")
        cc = classical_cls(Xf, y_cls)
        cr = classical_reg(Xf, y_reg)

        print(f"[{ticker}] ── LSTM ──────────────────────────────")
        lc = run_lstm(X, y_cls, "cls")
        lr = run_lstm(X, y_reg, "reg")

        print(f"[{ticker}] ── TFT ───────────────────────────────")
        tc = run_tft(X, y_cls, "cls")
        tr_res = run_tft(X, y_reg, "reg", y_logret=y_logret, y_lastclose=y_lastclose)

        all_cls[ticker] = {"LogReg":cc["LogReg"],"RF":cc["RF"],"LSTM":lc,"TFT":tc}
        all_reg[ticker] = {"Ridge":cr["Ridge"],  "RF":cr["RF"],"LSTM":lr,"TFT":tr_res}

        # confusion matrix (TFT, last fold)
        splits = list(wf_splits(len(X), N_FOLDS))
        if splits:
            train_i, test_i = splits[-1]
            Xtr = torch.tensor(X[train_i]).to(DEVICE)
            Xte = torch.tensor(X[test_i]).to(DEVICE)
            ytr = torch.tensor(y_cls[train_i]).to(DEVICE)
            cm_model = TFT(X.shape[2], out=2).to(DEVICE)
            cm_opt   = torch.optim.Adam(cm_model.parameters(), lr=5e-4)
            cm_ld    = DataLoader(TensorDataset(Xtr, ytr), BATCH_SIZE, shuffle=False)
            cm_model.train()
            for _ in range(TFT_EPOCHS):
                for xb, yb in cm_ld:
                    cm_opt.zero_grad()
                    nn.CrossEntropyLoss()(cm_model(xb), yb).backward(); cm_opt.step()
            cm_model.eval()
            with torch.no_grad(): p = cm_model(Xte).cpu().numpy()
            all_cms[ticker] = confusion_matrix(y_cls[test_i], np.argmax(p, axis=1))

        if ticker == "AAPL":
            wf_fold_plot(ticker, Xf, y_cls)
        if ticker in ("AAPL","NVDA"):
            pred_vs_actual_plot(ticker, X, y_reg, y_logret, y_lastclose)

    print("\n── Generating plots ──────────────────────────────────────")
    bar_chart_cls(all_cls)
    bar_chart_reg(all_reg)
    r2_heatmap(all_reg)
    cm_grid(all_cms)

    export_csv(all_cls, all_reg)
    print_table(all_cls, all_reg)
    print(f"\nAll outputs: {OUTPUT_DIR.resolve()}\n")

if __name__ == "__main__":
    main()
