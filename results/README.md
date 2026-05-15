# Results

Per-instance numerical results reported in the paper. Each CSV mirrors one of the result tables.

| File | Paper reference | Description |
|---|---|---|
| `table1_berlin_instance_stats.csv` | Table 1 | Number of DPs/PPs, initial inventory, average EV and std of supply/demand for the three Berlin instances. |
| `table3_main_comparison.csv` | Table 3 | Mean and std of MFR, Z, F, 1-G for PBH, RBF-VFA, and the perfect-information (PI) bound across Ber1-Ber3 and the random instances Base, A, B, C, D1, D2. |
| `table4_ber1_DP_level.csv` | Table 4 | DP-level statistics and per-DP allocation / fill rate under PBH and RBF-VFA on Ber1 (10,000 scenarios). |
| `tableE7_scenarios.csv` | Table E.7 | Two illustrative Ber1 realizations showing the characteristic success (Scenario A) and failure (Scenario B) modes of RBF-VFA relative to PBH. |
| `tableG8_noPP_comparison.csv` | Table G.8 | Performance comparison for the special case |P|=0 across empirical (tildeBer1-3) and random (U1, U2, N1, N2) demand distributions. |
| `tableG9_sensitivity.csv` | Table G.9 | Sensitivity analysis for |P|=0 across `|D|` in {5, 10, 15}, multiple initial inventories, and additional demand distributions (LogNormal, Weibull, TruncatedNormal, Uniform). |

All MFR, Z, F, and 1-G figures are averaged over 1,000 simulated realizations per instance (Table 3, G.8, G.9) or 10,000 realizations (Table 4, scenarios analyses), as described in the paper text. Gap (%) follows the same definitions as in the paper:
- For RBF-VFA: (MFR_RBF-VFA - MFR_PBH) / MFR_PBH * 100
- For PI: (MFR_PI - MFR_RBF-VFA) / MFR_RBF-VFA * 100
