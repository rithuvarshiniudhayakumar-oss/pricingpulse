import numpy as np
from engine import arena as ar, market as mk, ml


def test_customers_add_up():
    assert mk.simulate(mk.customers(), **mk.TODAY)["counts"].sum() == 1000


def test_higher_pro_price_loses_pro_buyers():
    c = mk.customers()
    assert mk.simulate(c, 899, 1499)["counts"][1] <= mk.simulate(c, 399, 1499)["counts"][1]


def test_break_even_lift():
    assert round(mk.break_even_lift(500, 300, 20), 2) == 1.0   # 40% margin
    assert round(mk.break_even_lift(500, 250, 20), 3) == .667  # 50% margin


def test_elasticity_recovered_inside_ci():
    e, (lo, hi) = ml.elasticity(ml.sample_sales())
    assert abs(e + 1.6) < .3 and lo < e < hi


def test_q_learning_is_reproducible_and_tournament_runs():
    Q = ar.train(300)
    assert Q.shape == (3, ar.K ** 2, ar.K) and np.array_equal(Q, ar.train(300))
    t = ar.tournament(Q, games=5)
    assert len(t) == len(ar.POLICIES) and t["win rate"].between(0, 1).all()


def test_price_sweep_markers_and_curve():
    df, rev_p, prof_p = mk.price_sweep(mk.customers(), 1499)
    assert df["revenue"].max() == df.set_index("price").loc[rev_p, "revenue"] and prof_p >= rev_p
    sales = ml.sample_sales()
    e, _ = ml.elasticity(sales)
    curve, rp, pp = ml.demand_curve(sales, e, 300)
    assert rp == curve["price"].min() and abs(pp - ml.profit_max_price(e, 300)) < 25
