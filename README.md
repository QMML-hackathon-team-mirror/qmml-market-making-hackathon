# QMML Market Making Hackathon — 🥉 3rd Place

Bronze medal finish out of **38 teams** at the Queen Mary University of London Machine Learning Society (QMML) Market Making Hackathon.

## The Contest

A live trading competition hosted by QMML where teams act as market makers across 9 rounds. Each round corresponds to a different anonymised dataset (stocks 1–9), with row counts ranging from 29 to ~20,000 and 4 to 25 features. Each test set is a **single row with no target** — the job is to predict the hidden stock price and, crucially, quote a two-sided market around it.

**Each round, every team submits:**
- **Bid** — the price they're willing to buy at
- **Ask** — the price they're willing to sell at
- **Spread = Ask − Bid** — tightest spread wins the Market Maker slot

The Market Maker is then forced to trade against every other team. Get the price right → print money. Get it wrong → get picked off on both sides and bleed out fast. Teams start with £100,000; going negative = instant elimination.

Prizes were awarded on **Total P&L**, **Sortino Ratio**, and **Best Undergraduate P&L**.

## Post

[Instagram post](https://www.instagram.com/p/DXJzXtfjTh9/?utm_source=ig_web_copy_link&igsh=MzRlODBiNWFlZA==)

## Approach

Each notebook in [`codes/`](./codes/) tackles one of the 9 stocks in [`codes/hackathon_data/`](./codes/hackathon_data/). The pipeline per stock:

1. **EDA** — `df.shape`, `df.describe()`, missingness, target range, correlation matrix (`df.corr()`) to guide feature selection.
2. **Train/val split** — the test set is a single row with no label, so a local validation split was the only way to measure model quality before the live round.
3. **Forecasting model selection per stock** — no one-size-fits-all: linear regression and polynomial regression as baselines; Ridge and LASSO regularisation to handle multicollinearity and sparsity; MLP (scikit-learn), Keras, and PyTorch networks for non-linear structure. Careful overfitting checks on the small-n stocks (Stock 3 had 29 rows).
4. **Spread calibration from RMSE** — validation RMSE was used as the uncertainty estimate. Spread width was sized off that: tighter when RMSE was low, wider when the model was visibly struggling. This was the core of staying alive as a Market Maker without being adversely selected.
5. **Risk management** — even when confident, sizing was capped. 9 rounds is a marathon, and a single bad Market Maker round can end the competition.

## Results

![Final leaderboard showing 3rd place finish](./screenshots/screenshot01.png)
*Final leaderboard — bronze medal, 3rd of 38 teams on total P&L.*

![P&L trajectory across the 9 rounds](./screenshots/screenshot02.png)
*Cumulative P&L across the 9 trading rounds.*

![Sample round dashboard](./screenshots/screenshot03.png)
*Per-round market view — bid, ask, spread, and revealed true value.*

![Model predictions vs. actuals on validation](./screenshots/screenshot04.png)
*Validation-set predictions vs. actuals for one of the stocks, with RMSE used to size the live spread.*

![Dataset heterogeneity](./screenshots/screenshot05.png)
*The 9 datasets varied wildly in size and dimensionality — model choice had to be tuned per stock.*

## Repo Structure

```
qmml-market-making-hackathon/
├── codes/
│   ├── hackathon_data/      # 9 train + 9 test datasets
│   └── *.ipynb              # one notebook per stock
├── output/                  # plots, screenshots, predictions
└── README.md
```

## Stack

Python · pandas · NumPy · scikit-learn (LinearRegression, Ridge, LASSO, PolynomialFeatures, MLP) · SciPy · Matplotlib · seaborn · TensorFlow/Keras · PyTorch · Jupyter

## Key Takeaways

- **Calibration > raw accuracy.** Knowing how wrong you might be mattered more than any single point prediction. RMSE drove spread width.
- **Don't chase the Market Maker slot.** Winning the spread auction with overconfidence was the fastest way to get eliminated. Several teams went bust doing exactly that.
- **Per-stock modelling.** A 25-feature, 20k-row dataset and a 4-feature, 29-row dataset have nothing in common — using the same model for both was a trap.