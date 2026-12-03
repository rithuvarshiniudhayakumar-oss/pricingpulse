# 📈 PricingPulse

> A pricing decision lab: test prices on virtual customers and learning AI rivals before risking real money.

**Live demo:** https://pricingpulse-4flxftrofmkn6jkqyywv6l.streamlit.app/


## The problem
Small businesses set prices by guessing. A wrong price or discount can quietly lose money, and a competitor's reaction can turn it into a price war.

## Our solution
PricingPulse lets a business try prices, discounts, plan features and competitor reactions on a simulated market first, and shows the profit and the risk before any real money is used.

## Key finding
Learning rivals drift to ₹399 on their own, so holding ₹499 earns the least. Always undercutting wins every game, but the learned agent earns more profit: winning share and winning profit are different goals.

## Limits
Customers and markets are simulated assumptions, not real data. The price war uses 6 price levels and 3 shops.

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

