# From early experiments to a controlled comparison

| Original experiment | Logic retained | Revision |
| --- | --- | --- |
| ML Only Yahoo | Direction classification from bar features | Predict the next close direction. Benchmark the classifier families separately. |
| Neural Net ML Yahoo | Recurrent forecast of the following high | Use a small CPU LSTM, train-only normalization and chronological windows. |
| Binance Multiple AI | Both tasks on continuous observations | Replace the live loop with a reproducible synthetic hourly series. |

### Why the historical scores cannot be compared

In the original classifiers, the sign of the current return supplied the label while other columns still contained that same return. Taking the first fifth for training and the final fifth for testing also left most rows unused. The recurrent scripts scaled the full history, extracted a test suffix from X and then fitted on all of X. The reconstruction makes these boundaries explicit.

### How to audit one prediction

1. Pick a row in either demo CSV. The as_of timestamp is the last available bar. The target_time must be later.
2. Confirm last_label is earlier than the first as_of for this fold. The train_rows field counts eligible labeled rows before sequence construction.
3. Compare up against each classifier prediction. A value of 1 means a strictly higher next close. For example, to recompute accuracy count matching labels and divide by the number of forecasts.
4. Compare next_high to each regressor output. The Persistence column should equal high. Average absolute differences to reproduce MAE.
5. Compare folds before drawing a conclusion. One aggregate can hide an unstable model.

### Boundaries

The generator uses weekdays without an exchange holiday calendar and uninterrupted hourly intervals. These are different simulations. Neither is a provider feed. No market data, portfolio positions, order routing or returns from a trading strategy are part of this lab.
