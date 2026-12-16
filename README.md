# AI-Based Network Intrusion Detection and Security Monitoring System

Information Security semester project.

- **Group members:** Daniyal Saeed (SAP ID 53937) and Daniyal Asghar (SAP ID 53731)
- **Teacher:** Muhammad Saddam
- **Programme:** BS Data Science, Faculty of Computing, Riphah International
  University, Islamabad
- **Deadline:** Monday, 14 December 2026

The system classifies network connections as **Normal**, **DoS**, **Probe**,
**R2L** or **U2R** using a machine-learning model trained on the NSL-KDD
benchmark, and presents the results in a Streamlit security monitoring
dashboard with KPIs, charts, simulated live monitoring, CSV upload
prediction, an alerts log, and a model performance page.

## How to run on Windows (exact steps)

You need **Python 3.11 or 3.12** installed (tick **"Add python.exe to
PATH"** during installation from https://www.python.org/downloads/).
Python 3.14 is not supported by the pinned pandas version. No GPU is
needed. A virtual environment is recommended:

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

> **Note for GitHub clones:** the trained model binary, the large
> NSL-KDD data files, chart images and the report/presentation files are
> not stored in this repository. Run `python train_model.py` once after
> installing the requirements: it downloads the NSL-KDD files if they
> are missing, retrains the model, and regenerates the metrics and
> charts. The complete submission ZIP contains the trained model, data,
> report and presentation.

1. Extract the project ZIP to a folder, for example
   `C:\Users\<you>\Desktop\AI-Based-Network-Intrusion-Detection-System`.
2. Open that folder in File Explorer. Click the address bar, type `cmd`,
   and press Enter — a Command Prompt opens in the project folder.
   (In VS Code: **File → Open Folder**, then **Terminal → New Terminal**.)
3. Create a virtual environment with Python 3.12 and install the
   required packages into it (one time, needs internet). In PowerShell:

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

4. Start the dashboard:

   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app.py
   ```

5. Your browser should open automatically. If not, open
   **http://localhost:8501** manually.
6. To stop the dashboard, press **Ctrl+C** in the terminal.

The trained model is already included (`model\ids_model.joblib`, a bundle
containing the fitted pipeline and the tuned alert threshold), so the
dashboard works immediately after step 3. To retrain the model from the
dataset and regenerate every metric and chart (the full improvement
search takes roughly 20-30 minutes on a normal laptop):

```bat
python train_model.py
```

## Using the dashboard

- **Overview & Live Monitoring** — KPIs and charts for the bundled sample
  traffic, plus a simulated live monitoring batch drawn from held-out test
  connections.
- **Upload & Predict** — upload your network traffic as CSV. The full
  41-column format of `sample_traffic.csv` gives the best results, but
  partial files also work: recognised columns are used, extra columns
  (IPs, timestamps, labels) are ignored, common alternative names
  (`protocol`, `orig_bytes`, `conn_state`, ...) are understood, missing
  features are filled with defaults, and headerless NSL-KDD .txt exports
  are accepted. The dashboard always warns which columns were ignored or
  filled, because predictions with filled values are less reliable.
  Predictions, confidence scores, charts and a downloadable results CSV
  are produced.
  `sample_traffic_expected.csv` lists the true category of each sample row
  so predictions can be checked by hand.
- **Alerts & Logs** — every detected attack from uploads and simulated
  batches, with a downloadable alerts CSV.
- **Model Performance** — model comparison and final test metrics, read
  directly from `outputs\metrics.json`.
- **About This System** — project details, method summary and limitations.

## Kali Linux lab demo

See `docs\KALI_LAB_GUIDE.md` for the VirtualBox host-only lab setup: the
Windows host runs the dashboard while the Kali VM generates and captures
normal and port-scan-type traffic against your own lab host only. The guide
also explains honestly why raw pcap captures do not directly match the
model's 41-feature input schema.

## Dataset

**NSL-KDD** (`KDDTrain+` for training, `KDDTest+` for final evaluation),
Canadian Institute for Cybersecurity (CIC), University of New Brunswick:
https://www.unb.ca/cic/datasets/nsl.html

The copies in `data\` were downloaded from a public GitHub mirror of the
same files (`defcom17/NSL_KDD`); `train_model.py` re-downloads them from
that mirror only if the local copies are missing. Please cite the original
dataset paper:

> M. Tavallaee, E. Bagheri, W. Lu and A. A. Ghorbani, "A detailed analysis
> of the KDD CUP 99 data set," *2009 IEEE Symposium on Computational
> Intelligence for Security and Defense Applications (CISDA)*, Ottawa,
> Canada, 2009.

Attack labels are grouped into the standard NSL-KDD categories: Normal,
DoS, Probe, R2L and U2R. `KDDTest+` deliberately contains attack types
that do not appear in training, so final test scores are lower than the
internal validation scores. Both are reported in `outputs\metrics.json`;
nothing in this project presents simulated or inflated results as
real-world performance.

## Method summary

The improvement protocol below uses **only** a stratified 20% validation
split of `KDDTrain+` (seed 42) for every selection decision. `KDDTest+`
is evaluated once at the end for the final model (plus once for the
original baseline, for comparison only).

1. **Confusion-matrix analysis** of the original baseline showed most
   missed attacks — especially R2L and U2R — were predicted as Normal.
2. **Preprocessing audit**: missing values and duplicate records were
   counted (see `outputs/metrics.json`); `protocol_type`, `service` and
   `flag` are one-hot encoded, numeric features are median-imputed and
   standardised, with all preprocessing fitted on training folds only.
3. **Class imbalance**: no balancing, class weights, custom weights
   (R2L x5, U2R x20) and capped random oversampling of R2L/U2R up to the
   Probe class count (training fold only) were compared.
4. **Feature selection**: Random Forest importance and mutual
   information rankings (training fold only); all 41 features were
   compared with the top 30/20/15/10. The dashboard still accepts the
   full 41-column CSV either way.
5. **Hyperparameter tuning**: bounded randomized search for Random
   Forest, XGBoost and LightGBM (learning rate and boosting iterations
   apply to XGBoost/LightGBM; Random Forest has no learning rate, batch
   size or epochs).
6. **Model selection**: highest validation macro F1-score wins; ties
   within 0.10 percentage points prefer the lighter Windows
   installation (Random Forest, then LightGBM, then XGBoost).
7. **Threshold tuning**: the alert threshold on P(attack) maximises the
   validation F2 score (recall weighted twice precision). The dashboard
   flags a connection when P(attack) reaches this threshold and reports
   the most probable attack category.
8. **Final testing**: the improved XGBoost candidate configuration and
   alert threshold are frozen based only on validation / 5-fold CV
   results (recorded in `outputs/frozen_config.json`) before final
   testing. The frozen configuration is retrained on the full
   `KDDTrain+` and evaluated once on `KDDTest+`. The baseline vs
   improved test comparison is reporting only; no choice is changed
   because of test results. Leakage and feature-selection audits, CV
   results and per-attack-type unseen-attack analysis are saved in
   `outputs/` and `outputs/metrics.json`.

## Training notebook

`IDS_Model_Training.ipynb` is the step-by-step notebook version of the
training pipeline in `train_model.py`: dataset loading and audits,
preprocessing, class-imbalance handling, feature selection,
hyperparameter tuning, model comparison, cross-validation, threshold
tuning, and the final `KDDTest+` evaluation. Run the cells in order from
inside the project folder; the notebook reads from `data/` and writes
results to `outputs/`, the same as `train_model.py`.

## Folder structure

```text
AI-Based-Network-Intrusion-Detection-System/
├── app.py                        Streamlit dashboard
├── ids_core.py                   Shared 41-feature schema + prediction code
├── train_model.py                Training, model comparison, evaluation
├── IDS_Model_Training.ipynb       Step-by-step notebook version of the training pipeline
├── requirements.txt              Python packages (no GPU needed)
├── README.md                     This file
├── sample_traffic.csv            120 held-out test connections (dashboard-ready)
├── sample_traffic_expected.csv   True category for each sample row
├── data/
│   ├── KDDTrain+.txt             NSL-KDD training set (125,973 rows)
│   ├── KDDTest+.txt              NSL-KDD test set (22,544 rows)
│   └── demo_pool.csv             Held-out connections for simulated monitoring
├── model/
│   └── ids_model.joblib          Trained model + preprocessing pipeline
├── outputs/
│   ├── metrics.json              All verified metrics (single source of truth)
│   ├── model_comparison.csv      Validation comparison of the models
│   ├── classification_report.csv Per-class test results
│   ├── confusion_matrix.csv      Confusion matrix counts
│   ├── model_comparison.png      Chart used in report/presentation
│   ├── confusion_matrix.png      Chart used in report/presentation
│   ├── class_distribution.png    Chart used in report/presentation
│   ├── feature_importance.png    Top-15 feature importance chart
│   ├── threshold_tuning.png      Threshold precision/recall/F2 chart
│   ├── balancing_experiments.csv Class-imbalance comparison
│   ├── feature_selection.csv     Feature-set comparison
│   ├── feature_ranking.csv       RF importance + mutual information
│   ├── tuning_results.csv        Every tuning configuration tried
│   ├── threshold_analysis.csv    Validation threshold sweep
│   ├── baseline_vs_improved.csv  Baseline vs improved test metrics
│   ├── cv_results.csv            Stratified 5-fold CV results
│   ├── unseen_attack_analysis.csv Per-attack-type test analysis
│   └── frozen_config.json        Candidate config frozen before testing
└── docs/
    └── KALI_LAB_GUIDE.md         VirtualBox/Kali lab demo guide
```

## Troubleshooting

- **`pip` or `python` is not recognised** — Python was installed without
  PATH. Reinstall Python and tick "Add python.exe to PATH", or use the
  `py` launcher: `py -m pip install -r requirements.txt` and
  `py -m streamlit run app.py`.
- **`streamlit` is not recognised** — run it through Python instead:
  `python -m streamlit run app.py`.
- **Port 8501 already in use** — another dashboard is running. Stop it with
  Ctrl+C, or start on a different port:
  `streamlit run app.py --server.port 8502` and open
  http://localhost:8502.
- **"Trained model not found"** — run `python train_model.py` once from the
  project folder to regenerate `model\ids_model.joblib`.
- **Upload error about missing/unexpected columns** — the CSV must have
  exactly the 41 columns of `sample_traffic.csv`, in any order, with the
  same header names.
- **Slow first install** — `pip install` downloads Streamlit,
  scikit-learn, XGBoost and LightGBM once; later runs start in a few seconds.
- **Windows firewall prompt** — allow Python on private networks only if
  you want to open the dashboard from another device; it is not needed for
  `http://localhost:8501` on the same laptop.
