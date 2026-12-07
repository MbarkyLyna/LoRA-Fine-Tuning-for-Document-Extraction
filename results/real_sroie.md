# Real-data check: SROIE receipts (held-out n=126)

Fields available in SROIE: vendor (company), date, total. Exact match after the same normalisation as the synthetic benchmark; 95% bootstrap CI in brackets. `all3` = all three fields right.

| system | vendor EM | date EM | total EM | all3 | field EM (macro) |
|---|---|---|---|---|---|
| crf-sroie | 64.3 [56-72] | 95.2 [91-98] | 76.2 [68-83] | 49.2 [40-59] | 78.6 |
| crf-synth | 6.3 [2-11] | 69.8 [62-78] | 15.1 [9-21] | 0.8 [0-2] | 30.4 |
| rules-ext | 72.2 [64-79] | 97.6 [94-100] | 61.1 [52-70] | 40.5 [32-49] | 77.0 |
| rules | 50.0 [40-59] | 59.5 [51-68] | 4.8 [2-9] | 4.8 [2-9] | 38.1 |
