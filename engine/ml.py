"""
ml.py - LEARNING FROM DATA (machine learning)

1. Elasticity: fit a log-log regression  ln(quantity) = a + e * ln(price).
   The slope e is the price elasticity (e = -1.6 means +10% price -> about -16% sales).
2. Bootstrap confidence interval: refit on 200 resampled datasets to show how sure we are.
3. Backtest: train on the first 80% of rows, predict the last 20%, report the error.
4. Segments: KMeans groups customers into Budget / Core / Premium.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression


# Built-in demo data (true elasticity -1.6) used when no CSV is uploaded
def sample_sales(seed=3, n=120, true_e=-1.6):
    r = np.random.default_rng(seed)
    price = r.uniform(300, 700, n)
    qty = 1000 * (price / 500) ** true_e * np.exp(r.normal(0, .12, n))
    return pd.DataFrame({"price": price.round(0), "quantity": qty.round(0)})


def _fit(df):
    return LinearRegression().fit(np.log(df[["price"]]), np.log(df["quantity"]))


def elasticity(df, boot=200, seed=0):
    r = np.random.default_rng(seed)
    bs = [_fit(df.iloc[r.integers(0, len(df), len(df))]).coef_[0] for _ in range(boot)]
    return float(_fit(df).coef_[0]), tuple(float(x) for x in np.percentile(bs, [2.5, 97.5]))


def backtest(df):
    """Train on the first 80% of rows, predict the last 20%, return error in %."""
    k = int(len(df) * .8)
    test = df.iloc[k:]
    pred = np.exp(_fit(df.iloc[:k]).predict(np.log(test[["price"]])))
    return float(np.mean(np.abs(pred - test["quantity"]) / test["quantity"]) * 100)


# Profit-maximising price for constant elasticity: p* = e/(1+e) * cost (only valid when e < -1)
def profit_max_price(e, cost):
    return e / (1 + e) * cost if e < -1 else None


def segments(c, k=3):
    w, needs = c
    X = np.column_stack([np.log(w), needs.sum(1)])
    labels = KMeans(k, n_init=10, random_state=0).fit_predict((X - X.mean(0)) / X.std(0))
    df = pd.DataFrame({"willingness": w, "needs": needs.sum(1), "seg": labels})
    s = df.groupby("seg").agg(customers=("seg", "size"), avg_willingness=("willingness", "mean"), avg_needs=("needs", "mean"))
    s = s.sort_values("avg_willingness").round(2)
    s.index = ["Budget", "Core", "Premium"][:k]
    return s


def demand_curve(df, e, cost, lo=None, hi=None, n=60):
    """Fitted constant-elasticity demand: quantity, revenue and profit over a price range.
    With e < -1 revenue only falls as price rises, so the revenue-max price is the cheapest tested price."""
    pm = profit_max_price(e, cost)
    lo, hi = lo or float(df["price"].min()), hi or max(float(df["price"].max()), 1.25 * pm if pm else 0)
    q0, p0 = float(np.exp(np.log(df["quantity"]).mean())), float(np.exp(np.log(df["price"]).mean()))
    p = np.linspace(lo, hi, n)
    q = q0 * (p / p0) ** e
    out = pd.DataFrame({"price": p, "quantity": q, "revenue": p * q, "profit": (p - cost) * q})
    return out, float(out.loc[out["revenue"].idxmax(), "price"]), float(out.loc[out["profit"].idxmax(), "price"])
