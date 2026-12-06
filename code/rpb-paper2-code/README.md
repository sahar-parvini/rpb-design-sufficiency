# RPB biogas upgrading - experimental design sufficiency benchmark (code)

Code for the manuscript "Experimental design sufficiency for amine-based biogas upgrading in a
rotating packed bed: Gaussian-process surrogates and active learning tested on a replicated full factorial".

## Layout
    code/      all scripts (run them from inside this folder)
    data/      put RPB_2_runs_EXP_data.xlsx here (not part of this repository)
    results/   created by the scripts (csv, json, npy)
    figures/   created by the scripts (pdf, png)

## Quick start
    pip install -r requirements.txt
    cd code
    python run_full.py eta MEA30 0 100

`FILES_TO_FIGURES.txt` lists which script produces each figure and table of the paper and the
order in which to run them.

## Data
The experimental dataset is released separately: [DATA DOI / LINK - to be added].

## License
[to be chosen, e.g. MIT]
