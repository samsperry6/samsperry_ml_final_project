# Support Vector Machines for Solar Flare Prediction

ML 4340/5340 Final Project, Fall 2026

**Question:** Do class weights do anything that moving the decision threshold doesn't?

## Where to find things

- **Final report (notebook):** `projects/02_svm/theory_and_experiments.ipynb`. It holds the theory, experiments, results and conclusion.
- **PDF of the notebook:** `projects/02_svm/theory_and_experiments.pdf`
- **Data:** `data/` (`p1_swansf.csv` train, `p2_swansf.csv` validation, `p3_swansf.csv` test)

## Where the experiments are implemented

The notebook calls these files:

| File | Purpose |
|---|---|
| `svm_data.py` | Loads data, checks class counts, standardizes features |
| `svm_model.py` | Trains the linear SVM, gets scores, grid searches over C and flare weights |
| `svm_metrics.py` | TSS and the threshold grid search |
| `svm_compare.py` | Compares the rankings of the weighted and unweighted models |
| `svm_plots.py` | Score histograms and TSS bar chart |

