"""
app.py - THE SCREEN (Streamlit user interface)

This file only draws the screens and reads the sliders. All the maths lives in engine/:
  engine/market.py  tier market, risk test, discount maths
  engine/arena.py   Q-learning price war
  engine/ml.py      elasticity regression, customer groups
Streamlit re-runs this file from top to bottom every time the user moves a slider.
"""
import altair as alt
import numpy as np
import pandas as pd 
import streamlit as st

from engine import arena as ar, market as mk, ml

st.set_page_config("PricingPulse", "📈", layout="wide")
st.title("📈 PricingPulse")
st.markdown("**What price should I charge?** Try prices on 1,000 virtual customers and AI rivals, and see the profit before risking real money.")

# ---------------- Sidebar: every input the user can change (sliders keep their value in st.session_state) ----------------
with st.sidebar:
    st.header("1. Your prices")
    for k, v in dict(pro=499, ent=1499, disc=0, demand=1.0, pro_cost=120).items():
        st.session_state.setdefault(k, v)
    pro = st.slider("Pro plan price (₹/month)", 199, 1499, step=10, key="pro")
    ent = st.slider("Enterprise plan price (₹/month)", 799, 4000, step=50, key="ent")
    disc = st.slider("Discount on paid plans (%)", 0, 50, key="disc")
    st.header("2. Market assumptions")
    st.caption("Change these to test 'what if'.")
    demand = st.slider("Customer demand", 0.7, 1.3, step=0.05, key="demand", help="1.0 = normal. 0.8 = customers are 20% less willing to pay.")
    pro_cost = st.slider("Cost to serve one Pro user (₹/month)", 60, 300, step=10, key="pro_cost")
    st.header("3. Which plan gets each feature?")
    plan = tuple(mk.TIERS.index(st.selectbox(f, mk.TIERS, index=i)) for f, i in zip(mk.FEATURES, (1, 2, 2)))
    st.button("↩ Reset everything to today", on_click=lambda: st.session_state.update(pro=499, ent=1499, disc=0, demand=1.0, pro_cost=120))
    st.divider()
    name = st.text_input("Save these prices as", f"Plan {len(st.session_state.get('sc', {})) + 1}")
    if st.button("💾 Save for comparison"):
        st.session_state.setdefault("sc", {})[name] = dict(pro=pro, ent=ent, disc=disc, plan=plan)
        st.success(f"Saved. See the 'Compare plans' tab.")

# The same 1,000 virtual customers are used everywhere, so results are comparable.
C0 = mk.customers(demand=demand)
# cache_data = remember slow results (risk test, Q-learning) so the app stays fast
mc = st.cache_data(mk.monte_carlo)
trained = st.cache_data(ar.train)
sim = lambda p, e, d, pl: mk.simulate(C0, p, e, d, pl, pro_cost)
# 'now' = the user's prices, 'base' = today's prices; every metric is shown as the difference
now, base = sim(pro, ent, disc, plan), sim(mk.TODAY["pro"], mk.TODAY["ent"], 0, mk.TODAY["plan"])
tab1, tab2, tab3, tab4, tab5 = st.tabs(["🎯 Best price", "🛡 Will it hold up?", "⚔ Price war game", "📊 Compare plans", "🧰 Extra tools"])
# ---------------- Tab 1: Best price. Shows profit, the profit-peak price (price_sweep) and the discount verdict ----------------
with tab1:
    gain = now["profit"] - base["profit"]
    a, b, c = st.columns(3)
    a.metric("Monthly profit", f"₹{now['profit']:,.0f}", f"{gain:+,.0f} vs today", help="Today = Pro ₹499, Enterprise ₹1,499, no discount.")
    b.metric("Monthly revenue", f"₹{now['revenue']:,.0f}", f"{now['revenue'] - base['revenue']:+,.0f} vs today")
    c.metric("Paying customers", int(now["counts"][1:].sum()), int(now["counts"][1:].sum() - base["counts"][1:].sum()))

    sweep, rev_p, prof_p = mk.price_sweep(C0, ent, disc, plan, pro_cost=pro_cost)
    best = sweep.loc[sweep["profit"].idxmax(), "profit"]
    if abs(pro - prof_p) <= 20:
        st.success(f"✅ Your Pro price ₹{pro} is at the profit peak (best price about ₹{prof_p}).")
    else:
        st.info(f"💡 With your other settings, profit is highest at a Pro price of **₹{prof_p}** (about ₹{best:,.0f}/month). You are at ₹{pro}. Drag the Pro slider to see.")

    st.subheader("Profit at every Pro price")
    line = alt.Chart(sweep).mark_line(strokeWidth=3).encode(
        x=alt.X("price:Q", title="Pro price (₹/month)"), y=alt.Y("profit:Q", title="Monthly profit (₹)"))
    marks = pd.DataFrame({"price": [prof_p, pro], "what": ["Best profit price", "Your price"]})
    rules = alt.Chart(marks).mark_rule(strokeWidth=2, strokeDash=[6, 4]).encode(
        x="price:Q", color=alt.Color("what:N", title=None, scale=alt.Scale(range=["#22c55e", "#f97316"])))
    st.altair_chart((line + rules).properties(height=320))
    st.caption(f"Reading it: higher up is better. Green line = best price, orange line = your price. Revenue alone would say ₹{rev_p}, but after costs profit is best at ₹{prof_p}. "
               "This chart changes when you change Enterprise price, discount, features or assumptions; the Pro slider moves the orange line.")

    st.subheader("Should I give a discount?")
    if disc == 0:
        st.write("Move the **Discount** slider in the sidebar to test one.")
    else:
        ref = sim(pro, ent, 0, plan)
        need, got = mk.break_even_lift(pro, pro_cost, disc), now["counts"][1] / max(ref["counts"][1], 1) - 1
        if need is None:
            st.error("❌ This discount is bigger than your profit margin per user, so extra buyers can never pay for it.")
        elif got >= need:
            st.success(f"✅ A {disc}% discount needs {need:.0%} more Pro buyers to break even, and the simulation gives {got:+.0%}. Worth it.")
        else:
            st.error(f"❌ A {disc}% discount needs {need:.0%} more Pro buyers to break even, but the simulation gives only {got:+.0%}. Not worth it.")
    with st.expander("See break-even table for all discounts"):
        st.dataframe(pd.DataFrame({"Discount": [f"{x}%" for x in range(5, 45, 5)], "Extra Pro buyers needed to break even": [
            f"{l:.0%}" if (l := mk.break_even_lift(pro, pro_cost, x)) else "never" for x in range(5, 45, 5)]}), hide_index=True)
        st.caption(f"Uses your Pro price ₹{pro} and cost ₹{pro_cost}, so it changes when you move those sliders.")
    with st.expander("How many customers choose each plan?"):
        st.bar_chart(pd.DataFrame({"Today": base["counts"], "Your plan": now["counts"]}, index=mk.TIERS))

# ---------------- Tab 2: Risk. Monte Carlo: same prices tested in 300 random markets ----------------
with tab2:
    d = mc(pro, ent, disc, plan, 300, pro_cost, demand)
    p = (d > 0).mean()
    (st.success if p >= .7 else st.warning if p >= .4 else st.error)(f"In {p:.0%} of 300 imagined markets, your prices earn more than today's prices.")
    a, b, c = st.columns(3)
    a.metric("Bad luck (worst 5%)", f"₹{d[15]:,.0f}")
    b.metric("Typical", f"₹{d[150]:,.0f}")
    c.metric("Good luck (best 5%)", f"₹{d[285]:,.0f}")
    st.caption("Each number is the change in monthly profit compared with today's pricing. Demand in the real world is uncertain, so we test 300 versions of the market (about ±15%).")
    h, edges = np.histogram(d, 20)
    st.bar_chart(pd.DataFrame({"number of markets": h}, index=edges[:-1].round()))

# ---------------- Tab 3: Price war. Q-learning rivals: live game + 4-strategy tournament ----------------
with tab3:
    st.markdown("**Play against 2 AI rivals.** Each month you pick a price, then the rivals react. They taught themselves by trial and error over 3,000 simulated years (Q-learning). *Model: simulated.*")
    Q = trained()
    live, tour = st.tabs(["Play a game (12 months)", "Which strategy wins?"])
    with live:
        g = st.session_state.setdefault("g", {"last": [3, 3, 3], "hist": [], "profit": [0.0] * 3})
        t = len(g["hist"])
        if t < 12:
            price = st.select_slider(f"Month {t + 1} of 12: choose your price (₹)", list(ar.GRID), 499)
            if st.button("▶ Play this month"):
                a = [int(np.where(ar.GRID == price)[0][0]), ar.greedy(Q, 1, g["last"]), ar.greedy(Q, 2, g["last"])]
                g["profit"] = [x + y for x, y in zip(g["profit"], ar.month(a, np.random.default_rng(1000 + t)))]
                g["hist"].append(ar.GRID[a].tolist())
                g["last"] = a
                st.rerun()
        if g["hist"]:
            h = pd.DataFrame(g["hist"], columns=ar.SHOPS, index=range(1, t + 1))
            st.caption("Prices each shop charged (you are Rithu).")
            st.line_chart(h)
            st.dataframe(pd.DataFrame([g["profit"]], columns=ar.SHOPS, index=["Profit so far (₹)"]).round())
            st.download_button("⬇ Download my game", h.to_csv(), "my_game.csv")
        if t == 12:
            w = ar.SHOPS[int(np.argmax(g["profit"]))]
            (st.success if w == ar.SHOPS[0] else st.error)(f"Game over: {w} earned the most.")
        if st.button("🔄 New game"):
            st.session_state.pop("g", None)
            st.rerun()
    with tour:
        res = st.cache_data(ar.tournament)(Q)
        st.write("Four strategies, 100 simulated years each, against the two learned rivals.")
        st.bar_chart(res["mean profit"])
        st.dataframe(res.assign(**{"win rate": (res["win rate"] * 100).round().astype(int).astype(str) + "%"}))
        st.info("💡 The rivals drifted to ₹399 on their own, so holding ₹499 earns the least. "
                "'Always undercut' wins every game but the learned agent earns more: winning share and winning profit are different goals.")

# ---------------- Tab 4: Compare saved pricing plans against today ----------------
with tab4:
    sc = {"Today": dict(mk.TODAY), **st.session_state.get("sc", {})}
    st.write("Compare different prices side by side. Your market assumptions apply to all.")
    if len(sc) == 1:
        st.info("👈 Nothing to compare yet. Set your prices in the sidebar, click **💾 Save for comparison**, change the prices, save again, and the plans appear here next to today's.")
    rows = {}
    for n, s in sc.items():
        r = sim(s["pro"], s["ent"], s["disc"], s["plan"])
        rows[n] = {"Pro ₹": s["pro"], "Enterprise ₹": s["ent"], "Discount %": s["disc"], "Revenue ₹": round(r["revenue"]),
                   "Profit ₹": round(r["profit"]), "Paying customers": int(r["counts"][1:].sum()),
                   "Chance to beat today": "-" if n == "Today" else f"{(mc(s['pro'], s['ent'], s['disc'], s['plan'], 300, pro_cost, demand) > 0).mean():.0%}"}
    df = pd.DataFrame(rows).T
    st.dataframe(df)
    if len(sc) > 1:
        st.caption("Monthly profit of each plan (higher is better).")
        st.bar_chart(df["Profit ₹"].astype(float))
    st.download_button("⬇ Download comparison", df.to_csv(), "scenarios.csv")
    if len(sc) > 1 and st.button("Clear saved plans"):
        st.session_state.pop("sc", None)
        st.rerun()

# ---------------- Tab 5: Extra tools. Elasticity regression on CSV data and KMeans customer groups ----------------
with tab5:
    st.subheader("Learn demand from your own sales data")
    up = st.file_uploader("Upload a CSV with columns: price, quantity (optional)", type="csv")
    df = pd.read_csv(up) if up else ml.sample_sales()
    if not {"price", "quantity"} <= set(df.columns) or len(df) < 20 or (df[[ "price", "quantity"]] <= 0).any().any():
        st.error("Need at least 20 rows with positive price and quantity columns.")
    else:
        e, (lo, hi) = ml.elasticity(df)
        a, b, c = st.columns(3)
        a.metric("Elasticity", f"{e:.2f}", f"likely between {lo:.2f} and {hi:.2f}", delta_color="off", help="-1.6 means a 10% price rise loses about 16% of buyers.")
        b.metric("Prediction error", f"{ml.backtest(df):.1f}%")
        cost = c.number_input("Cost per unit (₹)", 1, 5000, 300)
        curve, rev_p2, prof_p2 = ml.demand_curve(df, e, cost)
        st.write(f"Best price for profit: **₹{prof_p2:,.0f}**." if ml.profit_max_price(e, cost) else "Demand is not elastic enough to give a best price.")
        if not up:
            st.caption("Showing built-in sample data. Upload your own CSV to replace it.")
        st.line_chart(curve.set_index("price")[["revenue", "profit"]])
        if prof_p2 > df["price"].max():
            st.caption("The best price is outside the prices in your data, so treat it as a rough guess.")
    st.subheader("Customer groups")
    k = st.slider("Number of groups", 2, 3, 3)
    st.dataframe(ml.segments(C0, k))
    st.caption("Customers grouped by how much they are willing to pay and how many features they need.")
