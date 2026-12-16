# What Do Exogenous Variables Add to School Enrollment Forecasts?

Code and aggregate results for the manuscript "What Do Exogenous Variables Add to School Enrollment Forecasts? A Layered Evaluation for Brazil's National Textbook Program".

- `supplement/README.md` links each table and figure to its data file and script, and explains how to run them.
- `supplement/sample_keys.csv` has the INEP codes of the sampled schools and stages.
- `supplement/INPUTS.md` describes the files needed for a complete refit.
- `supplement/tables.html` shows all results in a browser.
- `figures/` has the figures of the manuscript.

Quick check without the study data:

    cd supplement
    python -m pip install -r requirements.txt
    python demo.py
    python rebuild.py

A complete refit also needs the school-grade histories and the processed indicator files, which are not in this repository. They can be requested from the corresponding author.
