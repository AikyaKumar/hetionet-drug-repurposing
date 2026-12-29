Features that are zero for every held-out compound by design: CtDrD, CtDlAlD, CtDpSpD, CrCtD.

## Macro average over 387 held-out compounds (each compound counts once)
|        |   MRR |   Hits@10 |   Hits@100 |
|:-------|------:|----------:|-----------:|
| rand   | 0.004 |     0.006 |      0.06  |
| degcg  | 0.013 |     0.022 |      0.16  |
| genes7 | 0.049 |     0.088 |      0.343 |
| avail9 | 0.089 |     0.162 |      0.506 |
| m12    | 0.089 |     0.162 |      0.506 |

## Paired differences per compound (bootstrap over compounds)
| comparison      | metric   |   mean diff | 95% CI         |   compounds better |   worse |   tied |
|:----------------|:---------|------------:|:---------------|-------------------:|--------:|-------:|
| degcg - rand    | MRR      |       0.009 | [0.004, 0.016] |                239 |     148 |      0 |
| degcg - rand    | Hits@10  |       0.016 | [0.000, 0.032] |                 11 |       5 |    371 |
| degcg - rand    | Hits@100 |       0.1   | [0.057, 0.141] |                 61 |      34 |    292 |
| genes7 - degcg  | MRR      |       0.036 | [0.022, 0.051] |                256 |     130 |      1 |
| genes7 - degcg  | Hits@10  |       0.066 | [0.039, 0.095] |                 40 |       7 |    340 |
| genes7 - degcg  | Hits@100 |       0.183 | [0.134, 0.233] |                111 |      37 |    239 |
| avail9 - degcg  | MRR      |       0.075 | [0.055, 0.096] |                321 |      66 |      0 |
| avail9 - degcg  | Hits@10  |       0.14  | [0.107, 0.174] |                 79 |       4 |    304 |
| avail9 - degcg  | Hits@100 |       0.346 | [0.293, 0.399] |                175 |      29 |    183 |
| avail9 - genes7 | MRR      |       0.04  | [0.025, 0.055] |                290 |      90 |      7 |
| avail9 - genes7 | Hits@10  |       0.074 | [0.048, 0.101] |                 53 |       5 |    329 |
| avail9 - genes7 | Hits@100 |       0.163 | [0.120, 0.205] |                102 |      18 |    267 |
| m12 - avail9    | MRR      |       0     | [0.000, 0.000] |                  0 |       0 |    387 |
| m12 - avail9    | Hits@10  |       0     | [0.000, 0.000] |                  0 |       0 |    387 |
| m12 - avail9    | Hits@100 |       0     | [0.000, 0.000] |                  0 |       0 |    387 |

## By how many treatments the disease has in training (transfer from other compounds needs these)
| disease training degree   |   positives |   MRR_avail9 |   H10_avail9 |   H100_avail9 |   H100_genes7 |   H100_degcg |
|:--------------------------|------------:|-------------:|-------------:|--------------:|--------------:|-------------:|
| 0                         |          37 |        0.132 |        0.162 |         0.324 |         0.297 |        0.135 |
| 1-4                       |         138 |        0.06  |        0.145 |         0.551 |         0.319 |        0.333 |
| 5-14                      |         353 |        0.07  |        0.161 |         0.541 |         0.385 |        0.3   |
| 15+                       |         227 |        0.066 |        0.123 |         0.458 |         0.322 |        0.233 |

## By number of gene links of the compound
| compound gene links   |   positives |   MRR_avail9 |   H100_avail9 |   H100_genes7 |   H100_degcg |
|:----------------------|------------:|-------------:|--------------:|--------------:|-------------:|
| 0                     |           4 |        0.001 |         0     |         0     |        0     |
| 1-5                   |         107 |        0.055 |         0.318 |         0.168 |        0     |
| 6-20                  |         239 |        0.047 |         0.36  |         0.222 |        0     |
| 21+                   |         405 |        0.088 |         0.649 |         0.477 |        0.519 |

## By fold (largest similarity cluster in the fold's test set)
|   fold |   positives |   MRR_avail9 |   H100_avail9 |   H100_degcg |   largest_cluster |
|-------:|------------:|-------------:|--------------:|-------------:|------------------:|
|      0 |         151 |        0.08  |         0.517 |        0.192 |                15 |
|      1 |         151 |        0.126 |         0.728 |        0.536 |                 5 |
|      2 |         151 |        0.061 |         0.55  |        0.364 |                 9 |
|      3 |         151 |        0.039 |         0.364 |        0.212 |                32 |
|      4 |         151 |        0.044 |         0.377 |        0.086 |                91 |
