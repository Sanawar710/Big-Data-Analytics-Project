# Weekly demand forecasting per department_name (test from 2017-04-01 to the regime break)

| model | kind | rmse | mae | r2 | smape | mape | train_seconds |
|---|---|---|---|---|---|---|---|
| naive_lag1 | baseline | 46.7090 | 34.7400 | 0.9729 | 0.1441 | 0.1594 |  |
| seasonal_naive_lag52 | baseline | 57.9506 | 44.5733 | 0.9582 | 0.2140 | 0.3126 |  |
| rolling_mean_4 | baseline | 38.6406 | 28.3733 | 0.9814 | 0.1158 | 0.1361 |  |
| gbt | model | 48.9482 | 38.1044 | 0.9702 | 0.1971 | 0.2838 | 34.8400 |
| random_forest | model | 45.3131 | 35.2501 | 0.9745 | 0.1824 | 0.2566 | 11.9000 |
| glr | model | 41.0501 | 31.5160 | 0.9790 | 0.1526 | 0.2045 | 0.7200 |
