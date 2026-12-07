# Seed variance (CPU systems), 5 seeds: [1234, 1, 2, 3, 4]

Each seed regenerates all data, retrains the CRF and re-scores. mean +- std over seeds, in %. n_train=3000, n_test=300, n_ood=200 per seed (smaller than the main run, so means differ slightly).

| test set | system | post-proc | doc EM | field EM (macro) | item F1 (strict) |
|---|---|---|---|---|---|
| test_id_n02 | crf | raw | 31.4 +- 3.2 | 91.2 +- 0.4 | 87.2 +- 0.7 |
| test_id_n02 | crf | repair | 52.8 +- 2.4 | 92.1 +- 0.5 | 96.0 +- 0.9 |
| test_id_n02 | rules | raw | 9.1 +- 1.6 | 83.8 +- 1.4 | 75.1 +- 1.0 |
| test_id_n02 | rules | repair | 15.6 +- 1.1 | 85.5 +- 1.0 | 77.6 +- 0.9 |
| test_id_n02 | rules-ext | raw | 13.3 +- 2.4 | 83.8 +- 1.4 | 82.1 +- 0.7 |
| test_id_n02 | rules-ext | repair | 22.5 +- 1.9 | 85.8 +- 1.1 | 85.6 +- 0.8 |
| test_id_n05 | crf | raw | 5.2 +- 1.3 | 78.4 +- 0.4 | 72.7 +- 1.3 |
| test_id_n05 | crf | repair | 15.9 +- 2.4 | 79.8 +- 0.5 | 84.7 +- 1.8 |
| test_id_n05 | rules | raw | 0.8 +- 0.5 | 63.1 +- 0.6 | 56.2 +- 1.1 |
| test_id_n05 | rules | repair | 1.9 +- 0.8 | 64.7 +- 0.4 | 58.0 +- 1.5 |
| test_id_n05 | rules-ext | raw | 1.1 +- 0.4 | 63.1 +- 0.6 | 62.2 +- 1.3 |
| test_id_n05 | rules-ext | repair | 2.3 +- 0.5 | 64.8 +- 0.4 | 64.8 +- 1.7 |
| test_ood_layout_n02 | crf | raw | 0.0 +- 0.0 | 80.1 +- 3.3 | 1.1 +- 0.7 |
| test_ood_layout_n02 | crf | repair | 2.9 +- 1.4 | 86.4 +- 1.9 | 25.2 +- 19.4 |
| test_ood_layout_n02 | rules | raw | 0.0 +- 0.0 | 60.7 +- 0.3 | 0.1 +- 0.1 |
| test_ood_layout_n02 | rules | repair | 0.0 +- 0.0 | 60.7 +- 0.3 | 0.1 +- 0.1 |
| test_ood_layout_n02 | rules-ext | raw | 13.9 +- 1.5 | 83.7 +- 0.9 | 81.8 +- 1.0 |
| test_ood_layout_n02 | rules-ext | repair | 23.1 +- 2.2 | 85.9 +- 0.9 | 85.3 +- 0.8 |
| test_ood_lang_n02 | crf | raw | 11.5 +- 1.4 | 82.4 +- 0.9 | 88.2 +- 2.1 |
| test_ood_lang_n02 | crf | repair | 20.0 +- 3.4 | 83.6 +- 0.7 | 96.6 +- 0.6 |
| test_ood_lang_n02 | rules | raw | 0.0 +- 0.0 | 53.7 +- 1.0 | 69.0 +- 2.4 |
| test_ood_lang_n02 | rules | repair | 0.0 +- 0.0 | 58.0 +- 1.3 | 70.0 +- 2.5 |
| test_ood_lang_n02 | rules-ext | raw | 9.9 +- 1.6 | 82.0 +- 0.8 | 82.7 +- 1.5 |
| test_ood_lang_n02 | rules-ext | repair | 18.7 +- 1.9 | 84.1 +- 0.8 | 85.8 +- 1.7 |
| test_ood_rate_n02 | crf | raw | 30.4 +- 2.4 | 91.2 +- 0.7 | 87.5 +- 1.0 |
| test_ood_rate_n02 | crf | repair | 49.9 +- 4.3 | 91.9 +- 0.7 | 95.4 +- 1.0 |
| test_ood_rate_n02 | rules | raw | 8.5 +- 2.0 | 83.3 +- 1.7 | 75.1 +- 1.8 |
| test_ood_rate_n02 | rules | repair | 14.3 +- 1.6 | 84.7 +- 1.5 | 77.5 +- 2.1 |
| test_ood_rate_n02 | rules-ext | raw | 12.3 +- 3.1 | 83.3 +- 1.7 | 82.6 +- 1.4 |
| test_ood_rate_n02 | rules-ext | repair | 20.8 +- 2.7 | 85.0 +- 1.5 | 85.8 +- 1.6 |
| test_ood_rounding_n02 | crf | raw | 30.4 +- 4.1 | 90.9 +- 1.0 | 87.6 +- 1.4 |
| test_ood_rounding_n02 | crf | repair | 24.0 +- 1.9 | 85.1 +- 0.3 | 95.4 +- 0.6 |
| test_ood_rounding_n02 | rules | raw | 8.2 +- 1.4 | 83.6 +- 0.9 | 74.6 +- 0.9 |
| test_ood_rounding_n02 | rules | repair | 4.9 +- 0.8 | 81.9 +- 0.5 | 76.8 +- 1.1 |
| test_ood_rounding_n02 | rules-ext | raw | 12.7 +- 2.4 | 83.7 +- 0.9 | 82.6 +- 1.1 |
| test_ood_rounding_n02 | rules-ext | repair | 9.9 +- 1.1 | 81.4 +- 0.4 | 86.1 +- 1.2 |
| test_struct_n02 | crf | raw | 11.0 +- 0.6 | 82.2 +- 0.7 | 75.3 +- 0.5 |
| test_struct_n02 | crf | repair | 16.7 +- 2.3 | 82.8 +- 0.8 | 79.4 +- 1.1 |
| test_struct_n02 | rules | raw | 3.5 +- 0.9 | 73.6 +- 1.1 | 65.2 +- 0.6 |
| test_struct_n02 | rules | repair | 5.3 +- 0.6 | 75.1 +- 1.0 | 66.5 +- 0.6 |
| test_struct_n02 | rules-ext | raw | 5.4 +- 0.8 | 73.6 +- 1.1 | 71.8 +- 0.4 |
| test_struct_n02 | rules-ext | repair | 8.4 +- 1.2 | 75.3 +- 1.0 | 73.7 +- 0.8 |
