# Fair and Effective Dynamic Allocation under Stochastic Supply and Demand

Code and data accompanying the paper *"Fair and Effective Dynamic Allocation under Stochastic Supply and Demand"* (Neria and Tzur), submission EJOR-D-25-02410 to the *European Journal of Operational Research*.

The repository contains the implementation of the proposed **RBF-VFA** policy (an approximate dynamic programming approach using stage-specific radial basis function interpolants in a backward recursion), together with the **PBH** benchmark adapted from Lien et al. (2014), the data used in the computational study, and the per-instance numerical results reported in the paper.

## Repository layout

```
.
├── code.py                  # RBF-VFA training + PBH benchmark + simulation engine
├── data/
│   ├── berlin_instances.json    # Empirical demand/supply distributions for Ber1, Ber2, Ber3
│   ├── random_instances.json    # Configurations for random instances (Base, A, B, C, D1, D2)
│   └── no_PP_instances.json     # Configurations for the |P|=0 special case (Appendix G)
├── results/
│   ├── README.md
│   ├── table1_berlin_instance_stats.csv
│   ├── table3_main_comparison.csv
│   ├── table4_ber1_DP_level.csv
│   ├── tableE7_scenarios.csv
│   ├── tableG8_noPP_comparison.csv
│   └── tableG9_sensitivity.csv
├── requirements.txt
├── LICENSE
└── README.md
```

## Software requirements

- Python 3.9 or newer
- Packages listed in `requirements.txt`:
  - `numpy`
  - `scipy`
  - `matplotlib`

Install with:

```bash
pip install -r requirements.txt
```

## Running the code

`code.py` is self-contained. The Berlin instance distributions are embedded as Python dictionaries at the top of the file (the same content is mirrored in machine-readable form under `data/berlin_instances.json`). To reproduce the Ber1 analysis (the main empirical instance studied in Sections 5.3.2-5.3.3 of the paper):

```bash
python code.py
```

The script will:
1. Train stage-specific RBF interpolants by backward dynamic programming.
2. Generate 10,000 common random scenarios (fixed seed `42`).
3. Run both PBH and RBF-VFA against the same realizations.
4. Print per-DP mean and standard deviation of allocations and fill rates, the mean MFR, the mean collected supply, and a head-to-head head count.

The configuration constants near the top of `code.py` control:
- `I_total` -- initial inventory I0
- `C` -- vehicle capacity
- `NUM_SIMULATIONS` -- number of Monte Carlo realizations
- `ALPHA_GRID_SIZE` -- resolution of the allocation-fraction grid used inside the Bellman maximization

To run the swapped variants (Section 5.3.3), call `run_analysis_for_scenario("Ber1_swap36")` or `run_analysis_for_scenario("Ber1_swap38")` instead of `Ber1`.

The Ber2 and Ber3 instances and the random instances (Base, A, B, C, D1, D2) are documented in `data/`. Numerical results for every instance and table from the paper are stored under `results/`.

## Reproducibility notes (EJOR computational experiments policy)

- **Data**: All empirical distributions used in the computational study are derived from operational data provided by the Berliner Tafel for February 2019 (see Appendix D of the paper for the instance-generation procedure). The full distributions are reproduced in `data/berlin_instances.json` and reused unchanged from Neria and Tzur (2024).
- **Random instances**: Generation parameters for the random configurations (Base, A, B, C, D1, D2) and the no-PP sensitivity analysis are fully specified in `data/random_instances.json` and `data/no_PP_instances.json`.
- **Per-instance results**: Every result table in the paper is available as CSV under `results/` (see `results/README.md` for the mapping).
- **Seeds**: `np.random.seed(42)` and `random.seed(42)` are set at the start of `run_analysis_for_scenario`, so reruns are deterministic given a fixed Python/NumPy build.
- **Compute environment**: The reported timings in Appendix C were obtained on a standard Google Colab single-core CPU; full training for the MFR objective ranged from about 1 minute (smaller instances) to about 60 minutes (larger instances).

## Citation

If you use this code or data, please cite the paper. A BibTeX entry will be added here once the paper is published.

## License

This repository is released under the MIT License -- see `LICENSE`.
