# TrustX-SDN

Code for **"TrustX-SDN: An Explainable and AutoML-Driven Intrusion Detection Framework for Software-Defined Networks"**.

The repository reproduces every number in the paper: the duplication analysis of
the InSDN benchmark, the leakage-free cross-validated detection results, the
significance tests, and the quantitative evaluation of the SHAP and LIME
explanations.

---

## What the code does

**Leakage control.** Every operation that estimates a parameter from data —
median imputation, min-max scaling, mutual-information feature selection and
SMOTE — lives inside an `imblearn` pipeline. `cross_validate` therefore refits
each of them on every training fold and only *applies* them to the test fold.
Operations that estimate nothing — column alignment, identifier removal,
deduplication — run once, before the split.

`imblearn.pipeline.Pipeline` is used rather than scikit-learn's, because it
skips the resampling step at predict time. With scikit-learn's pipeline the test
fold would be resampled too.

**Two partitions.** Model and hyperparameter search runs on a 30% development
partition. The results are reported on the disjoint remaining 70%. The selected
configurations are therefore chosen without ever seeing the data they are scored
on.

**Blending, not stacking.** Base learners are fitted on 75% of each training
fold; their predicted probabilities on the disjoint 25% form the meta-features
for a logistic-regression meta-learner. No sample contributes to both.
`BlendingClassifier.blend_weights_` exposes the learned weights.

---

## Layout

| File | Purpose |
|---|---|
| `trustx_common.py` | Configuration, data preparation, the blending ensemble, the pipeline, and the statistical tests. Imported by all three notebooks. |
| `1_automl_search.ipynb` | H2O AutoML search on the development partition. Produces the base learners. |
| `2_evaluation.ipynb` | Cross-validated results, significance tests, ablation, alternative splits, timing, figures. |
| `3_xai.ipynb` | SHAP and LIME, the deletion test, cross-method agreement, LIME stability. |

Everything is written to `./results/` as CSV, JSON and PDF.

---

## Data

InSDN is not redistributed here. Download it from the authors and place the
three capture files in `./InSDN/`:

```
InSDN/
├── Normal_data.csv
├── OVS.csv
└── metasploitable-2.csv
```

The three files are concatenated on the **intersection** of their columns. This
matters: a column present in only one capture is NaN for every row of the
others, which encodes the source file and acts as a near-perfect proxy for the
class label. `load_and_align()` reports any column it drops for this reason.

---

## Install

```bash
pip install -r requirements.txt
```

H2O needs a Java runtime, version 8 to 17:

```bash
conda install -c conda-forge openjdk=17
```

`1_automl_search.ipynb` is the only notebook that needs H2O or Java. Notebooks 2
and 3 run on scikit-learn alone.

---

## Run

```
1_automl_search.ipynb     # ~2 hours; optional, see below
2_evaluation.ipynb        # the main results
3_xai.ipynb               # explanations
```

The base learners the search returned (random forest, extra trees, gradient
boosting) are hard-coded in `trustx_common.make_base()`, so **notebook 1 does
not have to be rerun**. It is included so the selection can be reproduced and
audited.

For a fast trial run, set `CFG["SUBSAMPLE"] = 50000` in `trustx_common.py`.
Results from a subsampled run are not the paper's results.

---

## Configuration

All settings are in `CFG` at the top of `trustx_common.py`.

| Key | Value | Meaning |
|---|---|---|
| `SEED` | 42 | Seeds every split, estimator and sampler |
| `N_SPLITS`, `N_REPEATS` | 5, 2 | Repeated stratified CV: 5 × 2 = **10 fits** per model |
| `SEARCH_FRAC` | 0.30 | Development partition for the AutoML search |
| `K_FEATURES` | 30 | Features retained by mutual information, selected inside each fold |
| `BLEND_SIZE` | 0.25 | Holdout carved from each training fold for the meta-learner |
| `RARE_MIN` | 20 | Classes below this are excluded from scoring and reported descriptively |
| `H2O_SORT_METRIC` | `mean_per_class_error` | Not accuracy: under a 7000:1 imbalance accuracy selects models that ignore the minority classes |

---

## Output

Written to `./results/`:

```
table_duplicates.csv              per-class duplicate feature vectors
table_distribution.csv            class distribution after deduplication
table_cv_results.csv              headline results, mean ± 95% CI
table_significance.csv            Nadeau-Bengio corrected paired t-test
table_mcnemar.csv                 McNemar on pooled out-of-fold predictions
table_per_class.csv               per-class metrics with support counts
table_fpr_fnr.csv                 per-class false positive / negative rates
table_mcc.csv                     Matthews correlation coefficient
table_ablation.csv                feature selection, balancing, each learner
table_diversity.csv               agreement, Q-statistic, kappa between learners
table_alternative_splits.csv      random, temporal and host-based protocols
table_complexity.csv              training time, per-flow latency, model size
blend_weights.json                the learned alpha, beta, gamma
confusion_matrix.csv

selected_features.csv             the 30 features retained
shap_values.npz                   raw SHAP array
shap_importance_by_class.csv      mean |SHAP| per feature per class
table_deletion_curve.csv          faithfulness test
table_shap_lime_agreement.csv     cross-method agreement
table_lime_stability.csv          LIME run-to-run variation
table_bfa_probe_shap.csv          attributions behind the brute-force confusion
table_explanation_cost.csv        seconds per explanation

fig_*.pdf                         all figures
```

---

## Notes on reproducing the numbers

**The duplication finding comes first.** Before any model is fitted,
`prepare()` reports the per-class count of exact duplicate feature vectors. On
InSDN this is 46.3% overall and 98.8% for the DDoS class. Under a random split
those duplicates straddle the partition, which is what produces the near-perfect
DDoS results widely reported on this benchmark. Deduplication is on by default;
pass `dedup=False` to `prepare()` to reproduce the inflated numbers.

**Read the `gap` column** in `table_cv_results.csv`. It is the difference
between the mean training and test accuracy. A healthy tree ensemble shows a
visible positive gap. A gap near zero alongside accuracy near one means leakage
is still present somewhere.

**Host-based validation is not feasible on InSDN.** The attacker host has a
fixed address, so source IP is confounded with attack class by testbed design.
`StratifiedGroupKFold` leaves most folds with classes absent from training.
The notebook reports which folds it skipped rather than silently averaging over
the usable ones.

**LIME is not deterministic.** It samples a local neighbourhood, so repeated
runs on the same instance give different explanations. `table_lime_stability.csv`
quantifies this. SHAP is deterministic given a fixed background and seed.

---

## Environment

Developed on Python 3.11 with the versions pinned in `requirements.txt`.

Two version-sensitive points, both handled in the code: `numpy` 2 renamed
`trapz` to `trapezoid`, and `matplotlib` 3.9 renamed the `boxplot` argument
`labels` to `tick_labels`.

---

## Citation

```bibtex
@article{trustxsdn,
  title   = {TrustX-SDN: An Explainable and AutoML-Driven Intrusion Detection
             Framework for Software-Defined Networks},
  author  = {Abbas, Khizar and Dandoush, Abdulhalim and Afaq, Muhammad and
             Khan, Prince Waqas and Cho, Yeongpil},
  journal = {Scientific Reports},
  year    = {2026}
}
```
