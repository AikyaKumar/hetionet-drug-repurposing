|                                                                          | AUROC         | AUPRC         | MRR           | Hits@10       | Hits@50       | Hits@100      |
|:-------------------------------------------------------------------------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|
| ('gradient boosting, all metapaths', 'current', 10)                      | 0.941 ± 0.011 | 0.085 ± 0.029 | 0.248 ± 0.038 | 0.411 ± 0.047 | 0.666 ± 0.046 | 0.742 ± 0.051 |
| ('gradient boosting, all metapaths', 'gene-only (no treats-based)', 7)   | 0.807 ± 0.030 | 0.008 ± 0.007 | 0.032 ± 0.008 | 0.063 ± 0.022 | 0.218 ± 0.056 | 0.324 ± 0.026 |
| ('gradient boosting, all metapaths', 'no self-walk', 10)                 | 0.961 ± 0.009 | 0.101 ± 0.037 | 0.225 ± 0.044 | 0.426 ± 0.070 | 0.724 ± 0.057 | 0.774 ± 0.049 |
| ('gradient boosting, all metapaths', 'no self-walk, no up/down', 6)      | 0.960 ± 0.006 | 0.100 ± 0.030 | 0.232 ± 0.053 | 0.424 ± 0.081 | 0.713 ± 0.058 | 0.766 ± 0.046 |
| ('logistic regression, all metapaths', 'current', 10)                    | 0.968 ± 0.008 | 0.098 ± 0.021 | 0.259 ± 0.035 | 0.482 ± 0.039 | 0.761 ± 0.029 | 0.826 ± 0.025 |
| ('logistic regression, all metapaths', 'gene-only (no treats-based)', 7) | 0.834 ± 0.016 | 0.004 ± 0.001 | 0.023 ± 0.008 | 0.034 ± 0.020 | 0.197 ± 0.021 | 0.326 ± 0.024 |
| ('logistic regression, all metapaths', 'no self-walk', 10)               | 0.968 ± 0.006 | 0.084 ± 0.019 | 0.247 ± 0.029 | 0.455 ± 0.048 | 0.755 ± 0.026 | 0.816 ± 0.029 |
| ('logistic regression, all metapaths', 'no self-walk, no up/down', 6)    | 0.966 ± 0.008 | 0.081 ± 0.018 | 0.250 ± 0.032 | 0.471 ± 0.044 | 0.753 ± 0.020 | 0.816 ± 0.028 |

| variant      |   mean CcSEcCtD, train positives |   mean CcSEcCtD, test positives |   mean CcSEcCtD, all pairs |
|:-------------|---------------------------------:|--------------------------------:|---------------------------:|
| current      |                            1.839 |                           1.33  |                      0.219 |
| no self-walk |                            1.313 |                           1.344 |                      0.221 |