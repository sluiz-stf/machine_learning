# Market Signals · Time-series validation lab

**Stênia Luiz Santos · Applied ML Lab**

Can a more complex model improve a forecast once the test period is genuinely unseen? This experiment compares simple baselines, linear models, tree ensembles and a small recurrent network on two generated OHLCV series. The data are fictional. The project makes no claims about real assets or trading performance.

![Interactive report showing held-out direction and high-price forecasts](docs/dashboard.png)

## Explore in a browser

Download the repository and open **demo/index.html**. The report is self-contained and works offline. Choose either scenario, switch between all forecasts and individual folds, and move the pointer across the high-price chart. The HTML includes the precomputed results. No Python installation, market account, API key or live connection is needed to view it.

- [Weekday predictions](demo/business.csv) · [Hourly predictions](demo/continuous.csv)
- [Metrics, confusion matrices and high forecasts](demo/results.json)

## Experimental design

| Question | Baseline | Alternatives | Evaluation |
| --- | --- | --- | --- |
| Will the next close exceed this close? | Most frequent training label, ties resolve to non-up | Logistic regression, AdaBoost, bagged trees | Accuracy and F1 for up |
| What will the next high be? | Current high | Ridge and PyTorch LSTM | MAE and RMSE in scenario price units |

**What is known at prediction time?** Each row represents a completed bar. Features include its log return, range, candle body, five-bar momentum, rolling volatility, volume change and deviations from 20, 50 and 200 bar moving averages. Labels come from the next bar. Regression learns the next high relative to the known close, then converts the estimate back to a price. No trades are placed.

**Where is the test boundary?** Each series has 1,000 bars. The first 199 bars provide history and the last has no future label. Of the remaining 800 rows, four consecutive 100-row test windows yield 400 predictions per scenario. Training expands from 399 to 699 labeled rows. A one-row gap ensures the last training target predates the first test origin. A completed test period can become history for the next fit. Within a test window, models stay fixed and features update after each observation.

**How are models compared?** Each fold fits its own scalers on training data. The LSTM uses 12 observations, 16 hidden units, six epochs and no test-based tuning. The first 11 training rows supply context. Models use the same forecast dates. Overall metrics pool held-out predictions. The confusion matrix uses actual rows and predicted columns, both ordered non-up then up.

## Reading the result

The synthetic generator has changing volatility and no deliberate directional signal. Small differences in accuracy can arise by chance. The model with the lowest price error changes between scenarios. Both the seed and the process differ, so this comparison cannot isolate the effect of sampling frequency. Compare models within each scenario. Results are descriptive and have no external validation.

## Reproduce

Tested on Windows with Python 3.11. From a fresh virtual environment in the project root:

~~~sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m market_lab
~~~

Open **output/index.html**. The command also writes prediction CSVs and results.json. The portfolio snapshot in demo is preserved. To refresh it deliberately run `python -m market_lab --output demo`.

For a smaller installation, install only requirements.txt and run `python -m market_lab --classic`. This omits the LSTM. To run all models without test tools use requirements-lstm.txt. Seeds are 42 for weekdays and 43 for hourly bars. Library versions and CPU kernels may change the final decimals.

Optional screenshot and browser checks require Node.js, Microsoft Edge and playwright-core. Install the latter with `npm install --no-save --package-lock=false playwright-core`, then run `node tests/browser.cjs` against the full demo.

## Origin and scope

This is a reconstruction of three early market-data experiments. The legacy text files in the original repository are historical references only. The new lab separates next-close classification from next-high regression and uses generated series instead of provider connections. It does not reproduce old performance numbers or import the original scripts. The portable package excludes all three historical files.

[Method and migration notes](docs/method.md)
