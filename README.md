# regularization-path-explorer

## What this project does

Trains `LogisticRegression` at **20 logarithmically-spaced values of `C`** (0.001 → 100) for both **L1 (Lasso)** and **L2 (Ridge)** penalties, records every coefficient at each step, and produces a publication-quality regularisation-path plot.

---

## Project structure

```
regularization-path-explorer/
├── main.py                        # End-to-end pipeline (run this)
├── requirements.txt
├── data/
│   └── telecom_churn.csv          # Generated on first run
├── src/
│   ├── regularization_path.py     # Core: path computation + data containers
│   └── visualization.py           # Matplotlib two-panel dark-theme plot
└── outputs/
    ├── regularization_paths.png   # Main deliverable
    └── coefficients_l1_l2.csv     # Full coefficient matrix (long form)
```

---

## Quick start

```bash
# 1. Clone
git clone https://github.com/M-Alradi/regularization-path-explorer.git
cd regularization-path-explorer

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run
python main.py
```

The plot is saved to `outputs/regularization_paths.png` and an interpretation is printed to stdout.

---

## Key design choices

- **`solver='saga'`** — supports both L1 and L2, works on large datasets.
- **`StandardScaler`** applied before fitting so coefficient magnitudes are directly comparable across features.
- **`numpy.logspace(-3, 2, 20)`** generates 20 C values evenly on a log scale.
- Top-8 features highlighted by max |coefficient|; remaining features drawn as muted grey lines to reduce clutter.
- L1 zero-crossing events annotated with feature labels and dashed vertical lines.

---

## Interpretation

The regularization-path plots reveal a clear structural split among the features.
Contract type and tenure exhibit the largest, most stable coefficients across the spectrum; 
they are the dataset's robust anchors, persisting even under aggressive regularization. 
By contrast, features like tenure and contract types are actually among the first to be 
eliminated under L1 (Lasso) as regularization strengthens (lower C), suggesting that 
while they are strong, they may carry redundant signals when penalized heavily.

The visual distinction between the two methods is stark. 
Under L1, coefficient curves collapse to exactly zero, 
creating a "sparse" profile that performs implicit feature selection. 
Under L2, coefficients shrink smoothly toward zero but never quite reach it,
confirming that Ridge distributes the penalty across all predictors.

Practical Recommendation: For production, I recommend L2 regularization 
with a moderate C = (0.1 to 1.0). Since most L2 coefficients 
remain non-zero, it’s likely these features provide marginal but cumulative 
predictive power that aids in identifying churned customers. If system 
constraints require a "lightweight" model, L1 at C = 0.1 is the best 
alternative to trim noise while keeping the dominant predictors.
