# Experimental design sufficiency for amine-based biogas upgrading in a rotating packed bed

Code and condition-level data for the manuscript

> S. Parvini, V. Uyak, *Experimental design sufficiency for amine-based biogas upgrading in a rotating packed bed: a machine-learning benchmark against 1944 replicated runs* (submitted to Chemical Engineering Science).

Department of Environmental Engineering, Istanbul Technical University. Corresponding author: Saharsadat Parvini (parvini20@itu.edu.tr).

## Contents

| Folder | What it holds |
|---|---|
| `data/rpb_condition_means.csv` | Replicate means of the 972 experimental conditions (4 absorbents × 3⁵ factorial) |
| `code/` | Python scripts of the retrospective benchmark, the robustness checks and the figures |

### `data/rpb_condition_means.csv`

One row per condition; each value is the mean of the two replicate runs.

| Column | Unit | Description |
|---|---|---|
| `absorbent` | – | MEA30, MEA24/PZ6, MEA18/PZ12 or MDEA24/PZ6 (wt% amine in water, 30 wt% total amine) |
| `lean_loading_mol_per_mol` | mol CO2 / mol amine | 0, 0.2, 0.4 (set point) |
| `gas_flow_m3_per_h` | m³ h⁻¹ | 15, 25, 35 (set point) |
| `liquid_flow_m3_per_h` | m³ h⁻¹ | 0.1, 0.2, 0.3 (set point) |
| `rotor_speed_rpm` | rpm | 400, 700, 1000 (set point) |
| `feed_temperature_C` | °C | Absorbent feed temperature, 40, 50, 60 (set point) |
| `co2_removal_efficiency_pct` | % | CO2 removal efficiency |
| `kga_per_s` | s⁻¹ | Overall volumetric gas-side mass-transfer coefficient; empty for the 24 conditions in which it could not be determined in both runs (efficiency < 5 %) |
| `co2_absorption_rate_mmol_per_s` | mmol s⁻¹ | CO2 absorption rate |
| `outlet_ch4_dry_mol_pct` | mol % | Outlet CH4 content, dry basis |
| `n_runs_at_detection_limit` | – | Number of the two runs whose outlet CO2 was at the analyser detection limit (0.05 vol%); efficiency is then a lower bound |

Feed gas: simulated biogas, about 30 vol% CO2 in CH4, atmospheric pressure. The pooled single-run standard deviation of the efficiency, estimated from the replicate differences, is 1.40 percentage points (noise floor of a replicate mean: 0.99 points).

### Run-level data

The benchmark replays one replicate per selected condition, so a full re-run of `code/run_*.py` needs the run-level file (`RPB_2_runs_EXP_data.xlsx`, both replicates of every condition). It is part of ongoing work by the authors and is available from the corresponding author on reasonable request. Place it in `data/` to run the scripts. With the condition means alone, the reference results (absorbent ranking, temperature-effect reversal, crossover loading, CH4 window, Fig. S2) can be reproduced.

## Running the code

Python ≥ 3.10. Install the packages in `requirements.txt`, then run the scripts from `code/`:

```bash
pip install -r requirements.txt
cd code
python run_full.py eta MEA30 0 100        # benchmark, efficiency, one absorbent, seeds 0–99
python run_full.py lnkga MEA30 0 100      # same for ln KGa
python run_levelset.py MEA30 0 100        # CH4-window identification
python run_extrap.py 0 10                 # extrapolation test
python run_models.py MEA30 0 30           # surrogate comparison
python summarise.py                       # criteria, runs required (Table of runs required)
python rsm_check.py; python sens.py; python table3.py
python fig1.py; python figs2.py           # figures
```

`common.py` holds data loading, the classical designs (OFAT, Box–Behnken, face-centred CCD and its half fraction, D-optimal by point exchange) and the reference quantities (temperature effect, crossover loading). Repeat the benchmark commands for the other three absorbents. Seeds are fixed in the scripts (`1000 + seed`).

## Licence

Code: MIT (see `LICENSE`). Data in `data/`: CC BY 4.0 (see `LICENSE-data`).

## Citation

Please cite the article above and this archive (`CITATION.cff`; DOI from Zenodo).
