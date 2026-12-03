# PricingPulse: Code guide for professors and judges

## One-line pitch
A pricing decision lab: test prices, discounts and competitor reactions on virtual customers and learning AI rivals, and see profit **and** risk before touching real money.

## The files (open them in this order in VS Code)
| File | What to say |
|---|---|
| `app.py` | "Only the screen. It reads sliders and draws charts. No maths here." |
| `engine/market.py` | "1,000 virtual customers pick Free, Pro or Enterprise. The risk test repeats this in 300 random markets." |
| `engine/arena.py` | "Three shops learn prices by trial and error (Q-learning) over 3,000 simulated years." |
| `engine/ml.py` | "Elasticity from sales data with a confidence interval, a backtest and KMeans customer groups." |
| `tests/test_engine.py` | "6 automated tests; GitHub Actions runs them on every push." |

## Key ideas (30 seconds each)
1. **Customer choice** (`market.simulate`): each customer picks the tier with the highest *value x willingness - price*.
2. **Discount trap** (`break_even_lift`): extra volume needed = d / (m - d), where m is margin and d is discount.
3. **Risk** (`monte_carlo`): 300 markets with about +-15% demand; we report the share where new prices beat today.
4. **Q-learning** (`arena.train`): Q[shop, situation, price] estimates how good a price is. After each month it moves towards `reward + gamma * best future value`. Exploration falls from 100% to 5%.
5. **Elasticity** (`ml.elasticity`): log-log regression; the slope is the elasticity. Bootstrap (200 resamples) gives the 95% range.

## The finding to highlight
Learning rivals settle at Rs 399 on their own, so **holding Rs 499 earns the least**.

| Strategy | Mean profit | Win rate |
|---|---|---|
| Learned agent | Rs 7.47 lakh | 24% |
| Always undercut | Rs 5.54 lakh | 100% |
| Cut 3 months, then recover | Rs 3.18 lakh | 0% |
| Hold Rs 499 | Rs 1.75 lakh | 0% |

**"Winning share and winning profit are different goals."**

## Likely questions
- **Is the data real?** No. Customers and markets are simulated assumptions; the app says so. The elasticity tab accepts real CSV data.
- **Why Q-learning?** The rivals have no rules; they react to prices, so we learn a policy by trial and error.
- **Limitations?** Small price grid (6 prices), 3 rivals, simple customer model, no real-world validation yet.
- **How do you know it works?** Tests check reproducibility, customer totals, break-even maths and that elasticity is recovered inside its confidence interval.
- **What next?** Rival types (aggressive, loyal), tornado chart for sensitivity, real data.

## Run
```
python -m pip install -r requirements.txt
python -m pytest -q
python -m streamlit run app.py
```
