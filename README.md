# PricingPulse

![CI](https://github.com/<your-username>/pricingpulse/actions/workflows/ci.yml/badge.svg)

A pricing decision lab. Instead of guessing, a business tests prices, plans and discounts on **1,000 virtual customers** and **AI competitors**, and sees the profit *and* the risk before touching real money.

## Features
- **Tier simulator:** assign features to Free, Pro and Enterprise; customers pick the plan with the most value for their money.
- **Discount trap:** shows the extra volume a discount needs to break even (`d / (m - d)`).
- **Risk range:** 300 simulated markets show the chance a pricing change beats today's.
- **Price war arena:** you vs two reactive rival shops, with rivals that learn by Q-learning (3,000 simulated years). Live battle plus a 4-strategy tournament. Finding: learning rivals drift to ₹399 and holding ₹499 loses; winning share and winning profit are different goals.
- **Human vs AI:** set your own prices and see who earns more.
- **Elasticity from data:** upload a CSV, get a log-log regression with a bootstrap confidence interval and a backtest error.
- **Best-price curves:** revenue vs profit across prices, showing revenue-max and profit-max differ.
- **Compare scenarios:** save pricing plans and compare profit, customers and risk against today.
- **Customer segments:** KMeans groups virtual customers.

## Run
```bash
pip install -r requirements.txt
pytest -q
streamlit run app.py
```
Docker: `docker build -t pricingpulse . && docker run -p 8501:8501 pricingpulse`

## Deploy free
Push to GitHub, then deploy `app.py` on Streamlit Community Cloud.

## Structure
`engine/` simulation, arena and ML (pure Python) · `app.py` Streamlit UI · `tests/` pytest, run by GitHub Actions

All customer and market numbers are sample assumptions, not real business data.
