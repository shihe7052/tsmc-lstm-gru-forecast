# Do LSTM/GRU beat a naive baseline? Next-day close forecasting on TSMC (2330.TW)

Shihe Cai ([@shihe7052](https://github.com/shihe7052))

**Question.** On a fixed sample of Taiwan Semiconductor Manufacturing Company (Yahoo Finance ticker `2330.TW`, quotes in TWD), do an LSTM and a GRU forecast the next trading day's close more accurately than a naive rule that sets tomorrow's close equal to today's close?

The scored object is the next close in TWD. This is a price-forecast comparison. Close error is the score; a smaller error is not, by itself, tradable alpha. The executed notebook is [`notebooks/stock_prediction.ipynb`](notebooks/stock_prediction.ipynb).

## TL;DR

**No meaningful edge.** On the test window — 803 trading days, 2022-09-08 through 2025-12-31 — both networks stay within about 0.1 TWD of the naive root-mean-square error, and they do not win on every metric.

| Model | RMSE (TWD) | MAE (TWD) | MAPE (%) |
| --- | ---: | ---: | ---: |
| Naive persistence | 17.150 | 11.725 | 1.406 |
| LSTM | 17.075 | 11.724 | 1.407 |
| GRU | 17.059 | 11.726 | 1.407 |

The LSTM RMSE is 0.074 TWD below persistence (-0.43% of the naive RMSE). The GRU RMSE is 0.091 TWD below persistence (-0.53%). MAE differs by about 0.002 TWD. MAPE is slightly higher for both networks (1.407% versus 1.406%). The sign is not the same across the three metrics. The forecasts sit on yesterday's close: a chart that tracks the price level is what a one-day lag already produces.

Figures are the test-set values printed by the notebook, rounded to three decimals. Gaps versus persistence are in [Results](#results).

## Data

- **Source.** Yahoo Finance via `yfinance`, traded `Close`, `auto_adjust=False`. The quote currency checked at download is TWD.
- **Fixed window.** 2015-01-01 through 2025-12-31. `END_DATE` is 2026-01-01 and is exclusive, which is how Yahoo Finance reads the end argument. A later rerun does not append newer sessions. The sample is 2,676 sessions, from 2015-01-05 to 2025-12-31.
- **Chronological split, 70/30.** No shuffle.
  - Train: 1,873 sessions, 2015-01-05 to 2022-09-07. Close range 115.00 to 683.00 TWD.
  - Test: 803 sessions, 2022-09-08 to 2025-12-31. Close range 371.00 to 1,550.00 TWD.
- **Why the level matters.** 56.8% of test closes sit above the training maximum. That is why the network is trained on returns and the close is rebuilt from the previous close, instead of min-max scaling the price level itself.
- Dividends are not added back. This is a close forecast, not a total-return forecast. Over this window the raw close has no split-sized jumps. There is no local price file; each run downloads the window.

![TSMC closing price with the train/test split](figures/price_history.png)

## Method

For each date $t$, the input is the previous 100 daily simple returns $r_{t-100}, \ldots, r_{t-1}$, and the label is $r_t$. Those inputs are known once $C_{t-1}$ has printed. The label uses $C_t$.

$$
r_t = C_t / C_{t-1} - 1, \qquad \hat{C}_t = C_{t-1}(1 + \hat{r}_t).
$$

The close forecast is the previous close times one plus the predicted return. Persistence is the same reconstruction with a predicted return of zero.

**Leak-free scaling.** `MinMaxScaler` is fit on returns realized on training dates only: 1,872 returns, through the session before the first test day. The first test return uses the first test close, so it stays out of the fit. Test returns are transformed with that fit. Predictions are mapped back with `inverse_transform`, which restores the training range and the training minimum offset. Dividing a scaled value by `scaler.scale_` alone drops that offset and would shift the return, and the close built from it. The training return minimum in this fit is -6.762%, and the maximum is 9.974%.

**Validation.** The last 10% of the training windows (2021-12-16 to 2022-09-07, 177 windows) is a chronological validation block. Those rows do not update the weights, and they are not the test set. Both models train for 50 epochs with `shuffle=False`. The weights used for the test forecasts are the weights after epoch 50. The test set is not used to pick a checkpoint or a hyperparameter.

**Identical LSTM and GRU setups.** The recurrent cell is the only structural difference. Each network is built from the same seed, so initialization does not depend on how many random draws the other model consumed.

- Two recurrent layers, 50 units, tanh. The second layer returns the last hidden state. Dropout 0.2 after each recurrent layer, then a linear unit.
- Adam, learning rate 0.001. Loss is mean squared error on the scaled return.
- Batch size 32, 50 epochs.
- Seed 42, set again before each network is built. `PYTHONHASHSEED=0` and `TF_ENABLE_ONEDNN_OPTS=0` are set before TensorFlow loads.

On this run the LSTM has 30,651 parameters and the GRU has 23,301. The gap is the cell, not a different depth or width. TensorFlow 2.22.0.

Test metrics, on the rebuilt close:

- RMSE $= \sqrt{\mathrm{mean}((y - \hat{y})^2)}$, in TWD
- MAE $= \mathrm{mean}(|y - \hat{y}|)$, in TWD
- MAPE $= \mathrm{mean}(|y - \hat{y}| / |y|) \times 100$

## Results

Test window: 803 trading days, 2022-09-08 to 2025-12-31. Levels and gaps are each rounded to three decimals, as printed in the notebook, so a gap can differ by 0.001 from the difference of the rounded levels. "Minus naive" is model error minus persistence error, computed before that rounding. Negative means a lower error than the one-day lag.

| Model | RMSE (TWD) | MAE (TWD) | MAPE (%) | RMSE minus naive | MAE minus naive | MAPE minus naive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive persistence | 17.150 | 11.725 | 1.406 | 0.000 | 0.000 | 0.000 |
| LSTM | 17.075 | 11.724 | 1.407 | -0.074 | -0.002 | +0.001 |
| GRU | 17.059 | 11.726 | 1.407 | -0.091 | +0.001 | +0.002 |

The notebook's own summary of this table: the LSTM is lower than persistence on RMSE (-0.074 TWD) and MAE (-0.002 TWD), and higher on MAPE (+0.001 percentage point). The GRU is lower on RMSE (-0.091 TWD) and higher on MAE (+0.001 TWD) and MAPE (+0.002 percentage point). Relative to the persistence RMSE, those RMSE gaps are -0.43% (LSTM) and -0.53% (GRU).

That is not a meaningful beat of the baseline. Training loss falls over the first few epochs and then flattens. Validation loss barely moves through epoch 50, which matches a test forecast that has little to add to a one-day lag.

![LSTM training and validation loss](figures/lstm_loss.png)

![GRU training and validation loss](figures/gru_loss.png)

![Test set: actual close versus LSTM and persistence](figures/lstm_actual_vs_predicted.png)

![Test set: actual close versus GRU and persistence](figures/gru_actual_vs_predicted.png)

![Test set: actual close versus persistence, LSTM, and GRU](figures/test_forecast_comparison.png)

The full test window hides the lag because the close trends. The last 120 test sessions make it visible: the actual close moves first, and persistence, the LSTM, and the GRU follow.

![Last 120 test sessions](figures/test_forecast_zoom.png)

The test return range is -9.98% to 9.94%, against a training return range of -6.76% to 9.97% (the metrics cell's two-decimal print). None of the test returns exceed the training maximum. 0.4% fall below the training minimum and are still transformed with the training scaler.

## Discussion & Limitations

The metrics do not support a claim that either network beats persistence. The RMSE edge is a small fraction of a one-day move, MAE is essentially tied, and MAPE is slightly worse for both networks.

- **No transaction costs.** Spreads, commissions, market impact, and a position rule are not in the evaluation. Close error is not tradable alpha, and these models do not clear the persistence hurdle in any practical sense anyway.
- **One chronological split.** There is no rolling-origin evaluation and no hyperparameter search. A gap of about 0.5% of the persistence RMSE on a single split is not a result to trade.
- **Univariate returns only.** Inputs are 100 past returns of 2330.TW. Volume, the index, FX, and news are unused.
- **One scaler fit.** The scaler is fit once on the training window. It is not re-fit in a walk-forward loop. A test return outside that range is still transformed with the training minimum and maximum.
- **Fixed epoch budget.** Validation is held out of the weight updates. Reported forecasts use epoch 50 rather than a selected checkpoint.
- **Vendor data.** Yahoo Finance can restate historical prints. The dates are fixed; a later download of the same dates can still differ.
- **Close, not total return.** Dividends are not in the target.
- **Reproducibility is pinned, not bitwise.** The seed is fixed and oneDNN is off. Agreement still depends on the TensorFlow build and the CPU.

A follow-up that could change the conclusion would have to leave this design. Plausible next steps, none of which this repository runs, and none of which is assumed to produce a tradable edge:

- Put spreads and a position rule into the score, so the question is economic value rather than close error.
- Use a rolling-origin evaluation, and test whether a sub-0.1 TWD RMSE gap is distinguishable from noise.
- Re-fit the scaler inside that walk-forward loop.
- Add lagged inputs other than the last 100 returns, still without putting the label in the features.
- Score a total return if the decision depends on dividends.

## How to run

Python 3.12 (this run used 3.12.3). From the repository root:

```bash
python -m pip install -r requirements.txt
```

Pinned packages: `numpy==2.5.5`, `pandas==3.1.2`, `matplotlib==3.11.2`, `scikit-learn==1.10.0`, `tensorflow==2.22.0`, `yfinance==1.8.0`.

The committed notebook already contains the executed outputs, so the table and the charts are visible on GitHub without a local run. Re-execution also needs a Jupyter kernel (`jupyter`, `nbclient`, `ipykernel`), which is not part of the pinned research stack, and it needs network access to Yahoo Finance:

```bash
python -m pip install jupyter nbclient ipykernel
jupyter nbconvert --to notebook --execute --inplace notebooks/stock_prediction.ipynb
```

`nbconvert` starts the kernel in `notebooks/`. The notebook resolves `figures/` from the repository root whether the kernel starts there or in `notebooks/`, and it writes the PNGs to that directory.

## License

MIT. Copyright (c) 2026 Shihe Cai. See [LICENSE](LICENSE).
