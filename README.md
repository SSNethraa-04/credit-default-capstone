# Credit Card Default Prediction: End-to-End Model

Predicts whether a credit card customer will default next month using six months of
payment history. Dataset: UCI "Default of Credit Card Clients" (30,000 customers,
about 22% default).

## Quick start

| Goal | Command |
|---|---|
| Easiest: run in the cloud | Open `Credit_Default_Capstone.ipynb` in Google Colab, then Runtime > Restart session and run all |
| Re-run the full pipeline locally | `pip install -r requirements.txt` then `python run_all.py` (about 10-15 min) |
| Score new customers | `python predict.py sample_input.csv` |

The data downloads automatically, so no manual download is needed.

## Repository structure

    Credit_Default_Capstone.ipynb   main notebook with saved outputs
    features.py                     feature engineering (used by notebook and predict.py)
    predict.py                      raw rows -> default probability + high-risk flag
    run_all.py                      re-executes the notebook end to end
    models/credit_model.joblib      saved model and decision threshold
    reports/                        figures and result tables
    sample_input.csv                example input for predict.py
    requirements.txt

## Problem and metric

Missing a defaulter costs more than a false alarm, and only about 22% of customers
default. Accuracy is misleading here: always predicting "no default" scores about 78%.
The main metric is **PR-AUC** (average precision), supported by recall, precision, ROC-AUC,
Brier score and a cost-based decision threshold.

## Pipeline

1. Stratified 80/20 split done before anything else. The test set (6,000 rows) was used once, at the end.
2. Eight engineered features (credit utilisation, payment-to-bill ratios, months late,
   maximum delay, delay trend, bill trend), built inside the pipeline so nothing leaks.
3. Five setups compared with 5-fold cross-validation on training data only
   (Dummy, Logistic Regression, HistGradientBoosting, each with and without features).
4. Randomized hyperparameter search (20 iterations, 5-fold CV, PR-AUC). Best settings:
   learning rate 0.062, 36 max leaf nodes, min 34 samples per leaf, L2 regularization
   22.7, 140 iterations. The selection score was 0.5644, which is slightly optimistic
   because the same folds chose the settings. On different folds the search never saw,
   the tuned model scored PR-AUC 0.5640 ± 0.0140 versus 0.5624 ± 0.0140 for default
   settings. That difference is far smaller than the fold-to-fold spread, so tuning
   gave no meaningful gain. The tuned settings were kept because they were not worse.
5. Isotonic calibration was kept because it gave a slightly lower out-of-fold Brier
   score, but the uncalibrated model was already well calibrated
   (see `reports/calibration.png`), so the effect was small.
6. Decision threshold chosen from an assumed cost (missed defaulter = 5x false alarm)
   using out-of-fold training predictions only. The baseline model got the same
   treatment, so the comparison is fair.

## Results

### Cross-validation (5-fold, training data, mean ± std)

| Setup | PR-AUC | ROC-AUC |
|---|---|---|
| 0. Dummy (prior) | 0.2212 ± 0.0001 | 0.5000 ± 0.0000 |
| 1. Logistic Regression, raw features | 0.5061 ± 0.0117 | 0.7261 ± 0.0111 |
| 2. Logistic Regression + engineered features | 0.5100 ± 0.0151 | 0.7571 ± 0.0072 |
| 3. HistGradientBoosting, raw features | 0.5622 ± 0.0068 | 0.7805 ± 0.0059 |
| 4. HistGradientBoosting + engineered features | 0.5574 ± 0.0060 | 0.7831 ± 0.0038 |

**Key finding:** Switching from Logistic Regression to gradient boosting gave the only
clear improvement (about +0.05 PR-AUC). Feature engineering, hyperparameter tuning and
calibration each changed PR-AUC by less than one standard deviation. The engineered
features raised Logistic Regression's ROC-AUC by about 0.03.

### Held-out test set (6,000 rows, evaluated once)

| Model | Threshold | PR-AUC | ROC-AUC | Brier | Recall | Precision | Missed (FN) | False alarms (FP) | Cost (5:1) |
|---|---|---|---|---|---|---|---|---|---|
| Before: Logistic Regression, raw features | 0.225 | 0.4939 | 0.7076 | 0.1467 | 0.613 | 0.374 | 513 | 1,361 | 3,926 |
| After: final model | 0.160 | 0.5582 | 0.7822 | 0.1342 | 0.779 | 0.357 | 293 | 1,860 | 3,325 |

- Final model test PR-AUC 95% bootstrap CI: [0.529, 0.587].
- PR-AUC gain over the baseline, paired bootstrap 95% CI: [0.047, 0.080]. The interval excludes 0, so the gain is real.
- Test PR-AUC (0.558) matches cross-validation (about 0.557), so there is no sign of overfitting to the test set.
- Total cost fell by about 15% (3,926 to 3,325) and missed defaulters fell from 513 to 293.
  The price is more false alarms (1,361 to 1,860).

![PR curve](reports/pr_curve.png)

### Threshold sensitivity (out-of-fold, training data)

| FN:FP cost ratio | Threshold | Missed defaulters | False alarms |
|---|---|---|---|
| 1:1 | 0.535 | 3,473 | 795 |
| 2:1 | 0.350 | 2,684 | 1,870 |
| 3:1 | 0.225 | 1,945 | 3,676 |
| 5:1 | 0.160 | 1,194 | 7,085 |
| 10:1 | 0.090 | 342 | 12,850 |

The threshold depends strongly on the assumed cost ratio. At 5:1 the final model flags
about 48% of test customers, so a real lender would need to confirm the true cost
ratio and review capacity before using it.

## Error analysis

**Where it fails.** 274 of the 293 missed defaulters (94%) had no late payment in the
last six months. For that group (4,035 customers, 12.5% default rate) recall is only
0.46, compared with 0.93 or higher for customers with at least one late month. The
model has largely learned "any late payment means risk", so defaulters with a clean
payment history are almost invisible to it.

**Who the missed defaulters are.** Compared with caught defaulters, they look like good
customers: higher credit limits (mean 201k vs 119k), lower utilisation (0.31 vs 0.48),
no recent delay (mean PAY_0 of -0.5 vs +0.95) and larger last payments (5,316 vs 2,846).
Recall also falls as credit limit rises, from 0.94 in the lowest limit quartile to 0.61
in the highest. The most confident misses have limits of 120k-500k, no late payments
and low utilisation, so their data contains little warning of a sudden default.

**False alarms.** The mirror image: customers with late payments are flagged almost
automatically. The false-alarm rate is 0.83 with one late month and 0.99-1.0 with two
or more. The most confident false alarms were late in 4-6 of 6 months and paid very
little relative to their bills (payment-to-bill ratio under 0.1), yet did not default.
The model cannot separate chronically late payers who stay afloat from true defaulters.
False alarms are also concentrated in the lowest credit-limit quartile (784 of 1,860, 42%).

**Subgroup check (basic, not a full audit).** By sex, recall is 0.81 for men and 0.76
for women, and the false-alarm rate is 0.44 vs 0.37. Men are flagged more often and
women's defaults are missed slightly more, partly in line with different base default
rates (23.4% vs 21.3%). By age, recall ranges from 0.75 to 0.84 and the false-alarm
rate from 0.37 to 0.48, with customers over 50 flagged most. The education group coded
4 has only 82 customers, so it is too small to interpret.

![Feature importance](reports/importance.png)

## Assumptions and limits

- The 5:1 cost ratio is an assumption, not a measured business cost.
- Data comes from one bank in Taiwan in 2005, so it may not generalize to other
  countries or to current customers.
- The fairness check is basic, not a full audit. Sex and age are in the data; using
  them in real lending would raise legal and ethical issues.
- Hyperparameters were selected on the same folds used for model comparison, so those
  CV scores are slightly optimistic. The re-check on new folds and the test set are cleaner.
- The model misses defaulters with clean payment histories, so it should not be the
  only signal in any real decision.
- No time-based validation, so drift over time is not tested.
- Educational project, not a production credit-scoring model.

## Next steps

Features that capture sudden changes in spending or bill size for customers with clean
histories, time-based validation, SHAP explanations, group-level threshold review, and
drift monitoring.
