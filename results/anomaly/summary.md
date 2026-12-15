# Suspected-fraud detection (test set; PR-AUC of a random scorer = prevalence)

| population | model | kind | pr_auc | roc_auc | precision | recall | f1 | positive_rate | threshold_from_val |
|---|---|---|---|---|---|---|---|---|---|
| all_orders | prior_constant | reference | 0.0227 | 0.5000 | 0.0227 | 1.0000 | 0.0444 | 0.0227 | 0.0200 |
| all_orders | payment_type_rate_rule | reference | 0.0821 | 0.8700 | 0.0821 | 1.0000 | 0.1517 | 0.0227 | 0.0800 |
| all_orders | logistic_regression[class_weight] | supervised | 0.0929 | 0.8744 | 0.0860 | 0.6964 | 0.1530 | 0.0227 | 0.7650 |
| all_orders | logistic_regression[undersample] | supervised | 0.0901 | 0.8769 | 0.0824 | 0.8661 | 0.1505 | 0.0227 | 0.4500 |
| all_orders | random_forest[class_weight] | supervised | 0.0919 | 0.8747 | 0.0829 | 0.7679 | 0.1496 | 0.0227 | 0.5150 |
| all_orders | random_forest[undersample] | supervised | 0.0826 | 0.8701 | 0.0820 | 0.9821 | 0.1513 | 0.0227 | 0.3250 |
| all_orders | gbt[class_weight] | supervised | 0.0887 | 0.8735 | 0.0838 | 0.5893 | 0.1467 | 0.0227 | 0.7750 |
| all_orders | gbt[undersample] | supervised | 0.0799 | 0.8657 | 0.0761 | 0.7812 | 0.1386 | 0.0227 | 0.3650 |
| all_orders | kmeans_distance | unsupervised | 0.0205 | 0.4707 | 0.0165 | 0.1562 | 0.0298 | 0.0227 | 0.2100 |
| transfer_only | prior_constant | reference | 0.0826 | 0.5000 | 0.0826 | 1.0000 | 0.1525 | 0.0826 | 0.0800 |
| transfer_only | logistic_regression[class_weight] | supervised | 0.0963 | 0.5298 | 0.0837 | 0.8438 | 0.1524 | 0.0826 | 0.4100 |
| transfer_only | logistic_regression[undersample] | supervised | 0.1007 | 0.5392 | 0.0844 | 0.8884 | 0.1541 | 0.0826 | 0.1700 |
| transfer_only | random_forest[class_weight] | supervised | 0.0950 | 0.5149 | 0.0831 | 0.8170 | 0.1509 | 0.0826 | 0.2750 |
| transfer_only | random_forest[undersample] | supervised | 0.0827 | 0.5078 | 0.0813 | 0.7455 | 0.1466 | 0.0826 | 0.2400 |
| transfer_only | gbt[class_weight] | supervised | 0.0859 | 0.5050 | 0.0831 | 0.6205 | 0.1465 | 0.0826 | 0.3750 |
| transfer_only | gbt[undersample] | supervised | 0.0866 | 0.5113 | 0.0830 | 0.9955 | 0.1533 | 0.0826 | 0.0450 |
| transfer_only | kmeans_distance | unsupervised | 0.0793 | 0.4882 | 0.0827 | 1.0000 | 0.1528 | 0.0826 | 0.0200 |
