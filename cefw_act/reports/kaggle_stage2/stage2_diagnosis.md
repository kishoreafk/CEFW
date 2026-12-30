# Stage 2 Diagnosis (FAIL)

- Elapsed: 116.8s
- Failed checks: ['gate3_acquisition_efficiency', 'gate4_closed_loop_calibration']

## Summary Metrics
```json
{
  "cefw_val_recall10_mean": 0.5022,
  "cefw_oracle_recall10_mean": 0.6156,
  "cefw_val_erank_mean": 64.35,
  "jepa_val_recall10_mean": 0.1778,
  "jepa_oracle_recall10_mean": 0.2311,
  "jepa_val_erank_mean": 74.04,
  "cefw_val_spearman_rho_mean": 0.89,
  "cefw_oracle_spearman_rho_mean": 0.929,
  "jepa_val_spearman_rho_mean": 0.0322,
  "cefw_aussc_j50": 0.7306,
  "entropy_aussc_j50": 0.6608,
  "random_aussc_j50": 0.6326,
  "cefw_final_j50": 0.7969,
  "entropy_final_j50": 0.7164,
  "random_final_j50": 0.6405,
  "cefw_witness_recall": 0.3299,
  "entropy_witness_recall": 0.167,
  "random_witness_recall": 0.1608,
  "cefw_round_to_j90": 11.0,
  "entropy_round_to_j90": 11.0,
  "random_round_to_j90": 11.0,
  "cefw_round_to_kt90": 11.0,
  "entropy_round_to_kt90": 11.0,
  "random_round_to_kt90": 11.0,
  "ratio_j90_vs_entropy": 1.0,
  "ratio_j90_vs_random": 1.0,
  "ratio_kt90_vs_entropy": 1.0,
  "ratio_kt90_vs_random": 1.0,
  "cefw_cov_band_mean": [
    0.9033,
    0.9167
  ],
  "cefw_cov_band_all_seeds": [
    0.87,
    0.93
  ],
  "naive_cov_band_mean": [
    0.885,
    0.9
  ]
}
```

## Policy Comparison (3-seed mean)
| Policy | AUSSC J@50 | Final J@50 | Final KT@50 | rJ90 (cens) | rKT90 (cens) | Wit Recall | Cov [min, max] | Naive Min Cov | Worst-Grp Gap |
|---|---|---|---|---|---|---|---|---|---|
| random | 0.6326 | 0.6405 | 0.4455 | 11.00 | 11.00 | 0.1608 | [0.870, 0.930] | 0.845 | 0.0798 |
| entropy | 0.6608 | 0.7164 | 0.4705 | 11.00 | 11.00 | 0.1670 | [0.850, 0.925] | 0.825 | 0.0831 |
| bald | 0.6719 | 0.7255 | 0.4786 | 11.00 | 11.00 | 0.1858 | [0.865, 0.940] | 0.840 | 0.0756 |
| jepa | 0.6492 | 0.6670 | 0.4993 | 11.00 | 11.00 | 0.2705 | [0.870, 0.925] | 0.845 | 0.0740 |
| go_cbed | 0.6387 | 0.6496 | 0.5418 | 11.00 | 11.00 | 0.2916 | [0.870, 0.945] | 0.845 | 0.0714 |
| cefw_act | 0.7306 | 0.7969 | 0.5848 | 11.00 | 11.00 | 0.3299 | [0.870, 0.930] | 0.845 | 0.0687 |
