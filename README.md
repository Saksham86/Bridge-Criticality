# Bridge Traffic Load Simulation

This repository contains Python scripts for simulating traffic load effects on a multi-span bridge and performing extreme value analysis on the resulting bending moments.

The main script is `codetest.py`. It follows the core workflow of bridge traffic load simulation studies:

1. Load or generate WIM-style traffic data.
2. Simulate daily heavy-vehicle traffic.
3. Build a continuous-beam influence matrix.
4. Sweep the simulated convoy across the bridge.
5. Compute positive and negative bending-moment envelopes.
6. Extract daily maximum absolute load effects.
7. Fit extreme value distributions and estimate return-period effects.
8. Generate Figure 6 and Figure 7 style plots.

## Repository Contents

- `codetest.py` - Main simulation and extreme value analysis script.
- `code.py` - Additional/alternate version of the simulation code.
- `.gitignore` - Ignores generated figures, local datasets, caches, and environment files.
- `tbl_2021_08.csv` / `tbl_2021_03.csv` - Local WIM datasets, ignored by Git.
- `fig6_test.png`, `fig7_test.png` - Generated output figures, ignored by Git.

## Requirements

Install the Python dependencies:

```bash
pip install numpy pandas scipy matplotlib
```

The code was written for Python 3.10+.

## Running the Simulation

From the repository root:

```bash
python codetest.py
```

By default, `codetest.py` reads:

```python
DB_PATH = "tbl_2021_08.csv"
```

If you do not have a local WIM dataset, set:

```python
DB_PATH = None
```

This enables the built-in synthetic demo dataset.

## Outputs

Running `codetest.py` produces:

- `fig6_test.png` - Bending moment envelope plot.
- `fig7_test.png` - Extreme value exceedance probability plot.

The Figure 6 envelope uses separate positive and negative moment envelopes, so sagging and hogging behavior are plotted independently.

## Notes

Large local datasets and generated figures are intentionally ignored by Git. Keep source code and documentation in version control, but store heavy WIM data separately.
