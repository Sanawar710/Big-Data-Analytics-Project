# Late-delivery baselines: time split (test = 2017-07-01 .. 2018-01-31)

| model | accuracy | precision | recall | f1 | roc_auc | pr_auc | train_seconds | tuning_seconds |
|---|---|---|---|---|---|---|---|---|
| majority_class | 0.5511 | 0.5511 | 1.0000 | 0.7106 | 0.5000 | 0.5511 |  |  |
| shipping_mode_rule | 0.6956 | 0.8489 | 0.5445 | 0.6635 | 0.7341 | 0.8187 |  |  |
| logistic_regression | 0.7170 | 0.8575 | 0.5835 | 0.6944 | 0.7523 | 0.8225 | 62.9000 | 112.6000 |
| random_forest | 0.7245 | 0.8575 | 0.5997 | 0.7058 | 0.7826 | 0.8428 | 174.0000 | 211.2000 |
| gbt | 0.7198 | 0.8343 | 0.6135 | 0.7071 | 0.7752 | 0.8389 | 208.7000 | 562.1000 |

## All runs (incl. random split and diagnostics)

| split | model | kind | accuracy | precision | recall | f1 | roc_auc | pr_auc |
|---|---|---|---|---|---|---|---|---|
| time | majority_class | reference | 0.5511 | 0.5511 | 1.0000 | 0.7106 | 0.5000 | 0.5511 |
| time | shipping_mode_rule | reference | 0.6956 | 0.8489 | 0.5445 | 0.6635 | 0.7341 | 0.8187 |
| time | logistic_regression | model | 0.7170 | 0.8575 | 0.5835 | 0.6944 | 0.7523 | 0.8225 |
| time | random_forest | model | 0.7245 | 0.8575 | 0.5997 | 0.7058 | 0.7826 | 0.8428 |
| time | gbt | model | 0.7198 | 0.8343 | 0.6135 | 0.7071 | 0.7752 | 0.8389 |
| time | gbt_LEAKY_do_not_compare | diagnostic | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| time | gbt_plus_profit_columns | diagnostic | 0.7187 | 0.8316 | 0.6138 | 0.7063 | 0.7761 | 0.8385 |
| random | majority_class | reference | 0.5481 | 0.5481 | 1.0000 | 0.7081 | 0.5000 | 0.5481 |
| random | shipping_mode_rule | reference | 0.6884 | 0.8470 | 0.5266 | 0.6494 | 0.7227 | 0.8174 |
| random | logistic_regression | model | 0.7001 | 0.8401 | 0.5595 | 0.6716 | 0.7406 | 0.8149 |
| random | random_forest | model | 0.7120 | 0.8557 | 0.5708 | 0.6848 | 0.7629 | 0.8308 |
| random | gbt | model | 0.7059 | 0.8283 | 0.5847 | 0.6855 | 0.7609 | 0.8245 |
