"""
market.py - THE TIER MARKET (Free / Pro / Enterprise)

Idea: we create 1,000 virtual customers. Each one looks at the three plans
and picks the plan that gives the most value for the money. Then we add up
revenue and profit. This lets a business test prices before using real money.
"""
import numpy as np
import pandas as pd

TIERS = ["Free", "Pro", "Enterprise"]
COST = np.array([40, 120, 260])  # monthly cost to serve ONE user on each plan (₹)
FEATURES = {"Analytics": .55, "API access": .3, "Automations": .4}  # share of customers who need each feature
TODAY = dict(pro=499, ent=1499, disc=0, plan=(1, 2, 2))  # baseline pricing we compare against


def customers(seed=1, n=1000, demand=1.0):
    """Create n virtual customers. Fixed seed = same customers every run (reproducible).
    w     = willingness to pay (log-normal: most people pay a little, a few pay a lot)
    needs = how much each customer values each feature (0 if they do not need it)."""
    r = np.random.default_rng(seed)
    w = 900 * demand * np.exp(r.normal(0, .7, n))
    p = np.array(list(FEATURES.values()))
    needs = (r.random((n, len(p))) < p) * (.1 + .35 * r.random((n, len(p))))
    return w, needs


def simulate(c, pro, ent, disc=0, plan=(1, 2, 2), pro_cost=None):
    """Run one month of the market.
    plan = which tier each feature is placed in (0=Free, 1=Pro, 2=Enterprise).
    Each customer picks the tier with the highest (value x willingness - price)."""
    w, needs = c
    cost = COST.copy()
    if pro_cost:
        cost[1] = pro_cost  # user can change the Pro cost in the sidebar
    price = np.array([0, pro, ent]) * (1 - disc / 100)  # discount applies to paid plans only
    plan = np.array(plan)
    # value of a tier = base value + value of every feature included in that tier or lower
    value = np.stack([.25 + needs[:, plan <= t].sum(1) for t in range(3)], 1)
    # each customer's choice = tier with the biggest (value * willingness - price)
    counts = np.bincount((w[:, None] * value - price).argmax(1), minlength=3)
    revenue = float(counts @ price)
    return {"counts": counts, "revenue": revenue, "profit": revenue - float(counts @ cost)}


def monte_carlo(pro, ent, disc, plan, runs=300, pro_cost=None, demand=1.0):
    """RISK TEST: repeat the experiment in 300 different markets (demand varies about +-15%)
    and record how much more (or less) profit the new prices make versus today's prices."""
    r, out = np.random.default_rng(7), []
    for k in range(runs):
        c = customers(100 + k, demand=demand * float(np.exp(r.normal(0, .15))))
        out.append(simulate(c, pro, ent, disc, plan, pro_cost)["profit"] - simulate(c, **TODAY, pro_cost=pro_cost)["profit"])
    return np.sort(out)


def break_even_lift(price, cost, disc_pct):
    """DISCOUNT TRAP formula: extra volume needed for a discount to break even = d / (m - d)
    where m = profit margin (price-cost)/price and d = discount. If d >= m it can never pay off."""
    m, d = (price - cost) / price, disc_pct / 100
    return None if m <= d else d / (m - d)


def price_sweep(c, ent, disc=0, plan=(1, 2, 2), lo=199, hi=1499, step=20, pro_cost=None):
    """Try every Pro price from lo to hi, record revenue and profit at each,
    and return the price with the highest revenue and the price with the highest profit."""
    prices = np.arange(lo, hi + 1, step)
    rows = [simulate(c, int(p), ent, disc, plan, pro_cost) for p in prices]
    df = pd.DataFrame({"price": prices, "revenue": [r["revenue"] for r in rows], "profit": [r["profit"] for r in rows]})
    return df, int(df.loc[df["revenue"].idxmax(), "price"]), int(df.loc[df["profit"].idxmax(), "price"])
