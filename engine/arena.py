"""
arena.py - THE PRICE WAR (three shops that LEARN)

Idea: Rithu, Jeevika and Karunya each sell the same product. Nobody tells the
shops what price to charge. They start knowing nothing and learn by trial and
error (Q-learning, a type of reinforcement learning) over 3,000 simulated
years. We then test four strategies against the shops that learned.
"""
import numpy as np
import pandas as pd

COST, SHOPS = 300, ["Rithu", "Jeevika", "Karunya"]
GRID = np.array([349, 399, 449, 499, 549, 599])  # the 6 prices a shop may choose
K = len(GRID)


def demand(prices, rng, n=2000):
    """2,000 customers each choose the shop with the best (their budget - price + random taste).
    A customer buys nothing if even the best option is not worth it."""
    r = rng.lognormal(np.log(600), .35, n)  # each customer's budget
    u = r[:, None] - np.asarray(prices)[None, :] + rng.gumbel(0, 40, (n, len(prices)))
    best = u.argmax(1)
    return np.bincount(best[u[np.arange(n), best] > 0], minlength=len(prices))


def month(idx, rng, n=2000):
    """One month: profit per shop = customers won x (price - cost)."""
    p = GRID[list(idx)]
    return demand(p, rng, n) * (p - COST)


def _state(last, i):
    """What a shop 'sees' before choosing: its own last price and the cheapest rival's last price."""
    return last[i] * K + min(last[j] for j in range(3) if j != i)


def greedy(Q, i, last):
    """Use what was learned: pick the price with the highest learned value Q for this situation."""
    return int(Q[i, _state(last, i)].argmax())


def train(episodes=3000, seed=0, alpha=.1, gamma=.9):
    """Q-LEARNING. Q[shop, situation, price] = how good that price is in that situation.
    Each simulated year has 12 months. Every month all 3 shops pick a price, see their profit,
    and nudge Q towards:  reward + gamma * best future value.
      alpha = learning speed, gamma = how much the future matters,
      eps   = chance of trying a random price (starts at 100%, falls to 5% = explore, then exploit)."""
    rng, Q = np.random.default_rng(seed), np.zeros((3, K * K, K))
    for ep in range(episodes):
        eps, last = max(.05, 1 - ep / (.7 * episodes)), [3, 3, 3]  # everyone starts at Rs 499
        for _ in range(12):
            s = [_state(last, i) for i in range(3)]
            a = [int(rng.integers(K)) if rng.random() < eps else int(Q[i, s[i]].argmax()) for i in range(3)]
            r = month(a, rng, 400) / 1000  # reward = profit (scaled down)
            for i in range(3):
                s2 = _state(a, i)
                Q[i, s[i], a[i]] += alpha * (r[i] + gamma * Q[i, s2].max() - Q[i, s[i], a[i]])
            last = a
    return Q


# The four strategies Rithu can follow in the tournament (each returns a price index)
POLICIES = {
    "Learned agent": lambda Q, last, t: greedy(Q, 0, last),
    "Hold ₹499": lambda Q, last, t: 3,
    "Always undercut": lambda Q, last, t: max(0, min(last[1], last[2]) - 1),
    "Cut 3 months, then recover": lambda Q, last, t: 1 if t < 3 else 3,
}


def play(policy, Q, seed, months=12):
    """Play one 12-month game: Rithu uses 'policy', the other two shops use what they learned."""
    rng, last, hist, profit = np.random.default_rng(seed), [3, 3, 3], [], np.zeros(3)
    for t in range(months):
        a = [policy(Q, last, t), greedy(Q, 1, last), greedy(Q, 2, last)]
        profit += month(a, rng)
        hist.append(a)
        last = a
    return GRID[np.array(hist)], profit


def tournament(Q, games=100):
    """Each strategy plays 100 games. Report average profit and win rate (share of games where Rithu earned the most)."""
    rows = {}
    for name, pol in POLICIES.items():
        res = np.array([play(pol, Q, s)[1] for s in range(games)])
        rows[name] = {"mean profit": res[:, 0].mean(), "win rate": (res[:, 0] > res[:, 1:].max(1)).mean()}
    return pd.DataFrame(rows).T
