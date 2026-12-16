## Macro average over 77 held-out diseases (each disease counts once)
|           |   MRR |   Hits@10 |   Hits@100 |
|:----------|------:|----------:|-----------:|
| pop       | 0.095 |     0.208 |      0.488 |
| m10       | 0.122 |     0.31  |      0.649 |
| m12       | 0.134 |     0.328 |      0.678 |
| transfer  | 0.168 |     0.323 |      0.58  |
| m12d      | 0.139 |     0.336 |      0.669 |
| transferd | 0.177 |     0.332 |      0.601 |
| degonly   | 0.096 |     0.178 |      0.469 |

## Paired differences per disease (bootstrap over diseases)
| comparison           | metric   |   mean diff | 95% CI           |   diseases better |   worse |   tied |
|:---------------------|:---------|------------:|:-----------------|------------------:|--------:|-------:|
| m12 - m10            | MRR      |       0.012 | [-0.002, 0.025]  |                42 |      32 |      3 |
| m12 - m10            | Hits@10  |       0.018 | [-0.022, 0.053]  |                21 |      10 |     46 |
| transfer - m10       | MRR      |       0.045 | [0.009, 0.083]   |                37 |      39 |      1 |
| transfer - m10       | Hits@10  |       0.013 | [-0.064, 0.084]  |                29 |      15 |     33 |
| m12 - pop            | MRR      |       0.04  | [0.002, 0.082]   |                55 |      22 |      0 |
| m12 - pop            | Hits@10  |       0.12  | [0.038, 0.203]   |                37 |      15 |     25 |
| transfer - pop       | MRR      |       0.073 | [0.029, 0.123]   |                57 |      20 |      0 |
| transfer - pop       | Hits@10  |       0.115 | [0.043, 0.191]   |                32 |      12 |     33 |
| m10 - pop            | MRR      |       0.028 | [-0.014, 0.073]  |                48 |      29 |      0 |
| m10 - pop            | Hits@10  |       0.102 | [0.014, 0.192]   |                31 |      17 |     29 |
| m12d - m12           | MRR      |       0.005 | [-0.013, 0.019]  |                40 |      35 |      2 |
| m12d - m12           | Hits@10  |       0.008 | [-0.030, 0.048]  |                10 |      11 |     56 |
| m12d - pop           | MRR      |       0.045 | [0.010, 0.080]   |                59 |      18 |      0 |
| m12d - pop           | Hits@10  |       0.128 | [0.057, 0.206]   |                35 |      13 |     29 |
| transferd - transfer | MRR      |       0.009 | [-0.001, 0.022]  |                26 |      41 |     10 |
| transferd - transfer | Hits@10  |       0.009 | [-0.010, 0.038]  |                 3 |       6 |     68 |
| degonly - pop        | MRR      |       0.001 | [-0.014, 0.016]  |                43 |      34 |      0 |
| degonly - pop        | Hits@10  |      -0.03  | [-0.057, -0.003] |                 9 |      21 |     47 |
| m12d - degonly       | MRR      |       0.044 | [0.007, 0.080]   |                54 |      23 |      0 |
| m12d - degonly       | Hits@10  |       0.158 | [0.092, 0.232]   |                38 |      13 |     26 |

## By support (number of training diseases similar to the held-out disease)
| support bucket   |   diseases |   MRR_m12 |   MRR_pop |   H10_m12 |   H100_m12 |   H100_pop |
|:-----------------|-----------:|----------:|----------:|----------:|-----------:|-----------:|
| (-0.001, 43.0]   |         23 |     0.129 |     0.054 |     0.252 |      0.561 |      0.337 |
| (43.0, 47.0]     |         19 |     0.091 |     0.106 |     0.235 |      0.632 |      0.512 |
| (47.0, 50.0]     |         20 |     0.148 |     0.121 |     0.382 |      0.786 |      0.58  |
| (50.0, 53.0]     |         15 |     0.179 |     0.107 |     0.489 |      0.771 |      0.565 |

Spearman with m12 MRR: support 0.29, number of known treatments 0.34, gene degree 0.26

## By compound training degree (number of treats edges the compound has in training)
| compound degree   |   positives |   MRR_m12 |   MRR_m12d |   MRR_pop |   H10_m12 |   H10_m12d |   H100_m12 |   H100_m12d |   H100_pop |   share |
|:------------------|------------:|----------:|-----------:|----------:|----------:|-----------:|-----------:|------------:|-----------:|--------:|
| 0                 |         290 |     0.017 |      0.016 |     0.001 |     0.045 |      0.045 |      0.241 |       0.241 |          0 |   0.384 |
| 1                 |         136 |     0.165 |      0.151 |     0.005 |     0.346 |      0.265 |      0.721 |       0.64  |          0 |   0.18  |
| 2-4               |         125 |     0.14  |      0.13  |     0.035 |     0.328 |      0.304 |      0.816 |       0.824 |          1 |   0.166 |
| 5+                |         204 |     0.293 |      0.33  |     0.328 |     0.632 |      0.662 |      0.966 |       0.975 |          1 |   0.27  |

## Ten best diseases (m12 MRR)
| name                               |   n_pos_disease |   support |   rr_m12 |   h10_m12 |   h100_m12 |   rr_pop |
|:-----------------------------------|----------------:|----------:|---------:|----------:|-----------:|---------:|
| polycystic ovary syndrome          |               1 |        41 |    1     |     1     |      1     |    0.006 |
| rheumatoid arthritis               |              15 |        52 |    0.553 |     0.8   |      0.933 |    0.147 |
| muscle cancer                      |               6 |        49 |    0.403 |     1     |      1     |    0.369 |
| atopic dermatitis                  |              16 |        43 |    0.372 |     0.5   |      0.812 |    0.085 |
| peripheral nervous system neoplasm |              12 |        41 |    0.366 |     0.417 |      0.667 |    0.121 |
| breast cancer                      |              29 |        52 |    0.359 |     0.448 |      0.655 |    0.121 |
| metabolic syndrome X               |               1 |        43 |    0.333 |     1     |      1     |    0.015 |
| urinary bladder cancer             |              11 |        50 |    0.32  |     0.636 |      0.818 |    0.252 |
| brain cancer                       |               7 |        48 |    0.319 |     0.429 |      0.571 |    0.05  |
| atherosclerosis                    |               6 |        51 |    0.319 |     0.667 |      1     |    0.005 |

## Ten worst diseases (m12 MRR)
| name                               |   n_pos_disease |   support |   rr_m12 |   h10_m12 |   h100_m12 |   rr_pop |
|:-----------------------------------|----------------:|----------:|---------:|----------:|-----------:|---------:|
| pancreatitis                       |               2 |        47 |    0.001 |         0 |      0     |    0.001 |
| amyotrophic lateral sclerosis      |               1 |        44 |    0.001 |         0 |      0     |    0.001 |
| thymus cancer                      |               1 |        48 |    0.002 |         0 |      0     |    0.001 |
| obesity                            |              11 |        43 |    0.003 |         0 |      0.091 |    0.002 |
| gestational diabetes               |               1 |        41 |    0.003 |         0 |      0     |    0.001 |
| Graves' disease                    |               2 |        47 |    0.003 |         0 |      0     |    0.001 |
| azoospermia                        |               1 |        14 |    0.004 |         0 |      0     |    0.001 |
| malaria                            |              11 |        51 |    0.004 |         0 |      0.182 |    0.002 |
| focal segmental glomerulosclerosis |               1 |        24 |    0.006 |         0 |      0     |    0.018 |
| nephrolithiasis                    |               1 |        41 |    0.006 |         0 |      0     |    0.005 |