# Information Security Project — Viva & Demo Prep
**AI-Based Network Intrusion Detection and Security Monitoring System**
Daniyal Saeed (53937) · Daniyal Asghar (53731) · Teacher: Muhammad Saddam
Deadline: Monday 14 December 2026 (time not yet confirmed)

> Final verified numbers from `outputs/metrics.json` (2026-12-13):
> improved XGBoost, alert threshold P(attack) >= 0.09. KDDTest+:
> accuracy 75.87%, macro F1 51.75%, attack precision 96.49%, attack
> recall 66.33%. Old Random Forest baseline for comparison only:
> accuracy 73.63%, macro F1 47.15%, attack recall 57.38%.

## Tonight (Sunday) checklist — do not leave this to Monday morning
- [x] On your own laptop: ZIP extracted, Python 3.12.10 installed,
      `.venv` created and requirements installed (2026-12-13). To run
      the dashboard again from the project folder, always use the venv:
      `.venv\Scripts\python.exe -m streamlit run app.py`, then open
      http://localhost:8501. Do NOT use plain `pip`/`streamlit` — the
      default Python 3.14 cannot install the pinned pandas.
- [ ] Click through every dashboard page once: Overview & Live
      Monitoring, Upload & Predict (upload `sample_traffic.csv`),
      Alerts & Logs, Model Performance, About This System
- [ ] If port 8501 is busy:
      `.venv\Scripts\python.exe -m streamlit run app.py --server.port 8502`
- [ ] Keep a second copy of the ZIP + report PDF + presentation on a
      USB / phone, in case the laptop or one file fails
- [ ] Charge the laptop; bring the charger
- [x] Kali lab executed 13 Dec 2026: Kali VM (192.168.56.101) and Windows
      host (192.168.56.102) on the VirtualBox host-only network; ping
      10/10 replies; nmap scan of own host, 1,000 ports all filtered;
      tcpdump capture `lab_capture.pcap` = 2,040 packets (20 ICMP vs
      2,000 TCP SYN). Keep the terminal screenshot / capture numbers as
      evidence. A live Kali demo on Monday remains optional — the
      dashboard demo stands on its own
- [ ] Decide with Daniyal Saeed who presents which slides / who runs
      the dashboard, so you are not deciding in front of the teacher
- [ ] Confirm Monday's submission/presentation time if you can

## Demo sequence (about 3–4 minutes, in this order)
1. **Overview & Live Monitoring** — "This is the security monitoring
   dashboard. These KPIs and charts summarise the traffic the model
   has classified, and this simulated live batch is drawn from
   held-out test connections."
2. **Upload & Predict** — upload `sample_traffic.csv` (120 held-out
   connections). Show predictions with confidence scores and the
   downloadable results CSV. Mention `sample_traffic_expected.csv`
   holds the true labels so results can be checked by hand.
3. **Alerts & Logs** — every detected attack becomes an alert here,
   downloadable as CSV.
4. **Model Performance** — model comparison and final test metrics,
   read directly from `outputs/metrics.json`.
5. **Kali lab (executed 13 Dec 2026; live rerun optional)** — Kali VM
   (192.168.56.101) on an isolated host-only network generated normal
   ping traffic (10/10 replies) and an nmap port scan against our own
   Windows host (192.168.56.102; 1,000 ports, all filtered by Windows
   Firewall). The tcpdump capture `lab_capture.pcap` contains 2,040
   packets: only 20 ICMP (normal) versus 2,000 TCP SYN connection
   attempts (scan) — a 100x burst, the Probe signature. State the
   honest limitation (Q9 below).

Fallback if anything fails live: report PDF + presentation slides
contain the same verified numbers and charts; present from those.

## Likely viva questions — short first-person answers (English)
**Q1. What does your system do?**
"We built an AI-based intrusion detection and security monitoring
system. It classifies each network connection as Normal, DoS, Probe,
R2L or U2R using a machine-learning model, and shows the results,
alerts and model performance in a Streamlit dashboard."

**Q2. Which dataset did you use, and why?**
"We used NSL-KDD, a standard benchmark from the Canadian Institute
for Cybersecurity: KDDTrain+ with 125,973 connections for training
and KDDTest+ with 22,544 for final evaluation. Each connection has
41 features, such as duration, protocol type, service, flag, and
source and destination bytes."

**Q3. Which models did you compare? How did you select the best?**
"We tuned Random Forest, XGBoost and LightGBM on a stratified 20%
validation split of the training data, after comparing imbalance
handling and feature sets on the same split, and selected by macro
F1-score because accuracy alone hides the rare attack classes.
XGBoost was best with a validation macro F1 of 97.89% (Random Forest
97.56%, LightGBM 96.99%), and 5-fold cross-validation confirmed it:
XGBoost 93.51% ± 2.83 macro F1 versus Random Forest 91.85% ± 3.77.
We froze the XGBoost configuration and alert threshold from
validation/CV only, retrained on the full training set, and
evaluated once on KDDTest+."

**Q4. What are your final results?**
"On the official KDDTest+ set the improved XGBoost achieved 75.87%
accuracy, 51.75% macro F1, and 66.33% binary attack recall with
96.49% attack precision — when the system raises an attack alert it
is usually right, but it still misses some attacks, mainly unseen
R2L variants. The old Random Forest baseline was 73.63% accuracy,
47.15% macro F1 and 57.38% attack recall, so attack recall improved
by about 9 percentage points."

**Q5. Why is test accuracy much lower than validation accuracy? (*)**
"Because KDDTest+ deliberately contains attack types that never
appear in training, so the model faces unseen attacks. Also, R2L and
U2R are extremely rare in training — only 995 and 52 rows — so the
final XGBoost still mostly predicts them as Normal: 2,673 of 2,887
R2L test connections (92.6%, recall only 1.39%) and 51 of 67 U2R
connections (76.1%) were classified Normal. We report this honestly
instead of only showing the high validation score."

**Q6. What do DoS, Probe, R2L and U2R mean?**
"DoS is denial of service — flooding a service so legitimate users
cannot use it. Probe is scanning/reconnaissance to find open ports
and vulnerabilities. R2L is remote-to-local — an outsider gaining
local access, for example by password guessing. U2R is
user-to-root — a normal user escalating to administrator/root
privileges."

**Q7. How did you handle preprocessing and class imbalance?**
"Our audit found no missing values and no exact duplicate rows in
KDDTrain+. The pipeline imputes missing values (median for numeric,
mode for categorical), one-hot encodes protocol, service and flag,
and scales numeric features. For class imbalance we compared class
weights with capped oversampling of R2L/U2R on the training fold
only; oversampling won on validation. Feature selection kept the
top 10 of 41 features, and the alert threshold P(attack) >= 0.09 was
tuned on validation probabilities by maximising the F2 score."

**Q8. Why macro F1 and not just accuracy?**
"Because the classes are imbalanced. A model that predicts almost
everything as Normal or DoS can still get high accuracy while
missing every rare attack. Macro F1 averages performance across all
five classes equally, so weak rare classes pull the score down and
cannot be hidden."

**Q9. Does the dashboard analyse live Kali traffic directly?**
"Not directly from raw packets, and we state this as a limitation.
The model expects the 41 NSL-KDD connection features, while a raw
pcap capture does not contain those aggregated features. In our lab,
Kali generates and captures traffic on an isolated host-only network
to demonstrate attack behaviour safely; the dashboard itself
classifies connection records in the 41-feature format, including
uploaded CSVs and held-out test connections. We measured the lab
traffic ourselves: 20 ICMP packets for normal ping traffic versus
2,000 TCP SYN attempts during the scan (2,040 packets captured in
total)."

**Q10. Is the Kali activity safe/legal?**
"Yes. It runs only inside our own VirtualBox host-only network,
against our own lab host. No external system is scanned or attacked."

**Q11. What are the limitations and future work?**
"Three main limitations: rare R2L/U2R attacks are mostly missed;
NSL-KDD is an older benchmark, so results do not directly transfer
to modern encrypted traffic; and raw pcap needs a feature-extraction
step before prediction. Future work: a modern dataset such as
CICIDS2017, more rare-attack data instead of replication, calibrated
probabilities, and live feature extraction from captured traffic."

**Q12. How do we run it?**
"Extract the ZIP and use Python 3.11 or 3.12 — Python 3.14 cannot
install the pinned pandas version. On Windows: `py -3.12 -m venv
.venv`, then `.venv\Scripts\python.exe -m pip install -r
requirements.txt` once, then `.venv\Scripts\python.exe -m streamlit
run app.py`, and open http://localhost:8501. The trained model is
included in the ZIP, so it works immediately;
`.venv\Scripts\python.exe train_model.py` retrains it and
regenerates all metrics and charts."

---

## Update 2026-12-13 evening — audits & locked protocol (use these over Q3/Q7)

> Final numbers are filled in below from `outputs/metrics.json`.

**Q13. Why is there such a big validation–test gap? Did you check for leakage?**
"We investigated it instead of guessing. First, a leakage audit:
oversampling was applied only after the train–validation split and
only to training-fold rows — index overlap between train and
validation was zero, and the number of validation rows whose exact
feature tuple appears in training was identical (6) before and after
oversampling, so oversampling introduced no validation rows into
training. Second, a feature-selection audit: the top-10 features were
ranked by Random Forest importance and mutual information computed
on the training fold only; validation and KDDTest+ were never used
for ranking. So the gap is not explained by leakage in our pipeline.
The evidence points to distribution shift: KDDTest+ contains unseen
attack types, and the class distribution differs sharply — for
example R2L is about 0.8% of training but about 12.8% of the test
set. We report that as the investigated explanation, not as a proven
single cause."

**Q14. How did you improve the model, and how was the final model chosen?**
"We compared imbalance handling first: capped oversampling of the
rare R2L/U2R classes was best on validation (macro F1 96.75%),
better than class weights. Then feature selection: the top 10 of 41
features gave 97.47% validation macro F1, better than all 41. Then
we tuned Random Forest, XGBoost and LightGBM on validation only;
XGBoost led at 97.89% validation macro F1 (Random Forest 97.56%,
LightGBM 96.99%), so XGBoost — 400 trees, learning rate 0.08,
max_depth 6, subsample 0.9, colsample_bytree 0.9 — became the final
candidate. A stratified 5-fold cross-validation on the training data
was run as an additional check: XGBoost macro F1 93.51% ± 2.83 and attack recall 99.88% ± 0.04, versus Random Forest 91.85% ± 3.77 and 99.83% ± 0.03."

**Q15. Did you tune anything on the test set?**
"No. Our protocol was locked before final testing: model and
threshold selection used validation/cross-validation only, then the
frozen XGBoost was evaluated once on KDDTest+ and compared with the
old Random Forest baseline (47.15% test macro F1). Whatever the test
result was, we report it exactly — accuracy 75.87%, macro F1
51.75%, attack precision 96.49%, attack recall 66.33% at threshold
0.09 — and discuss unseen attacks,
class distribution and distribution shift with evidence. Tuning on
the test set would make the evaluation biased, so we did not do it,
even if another model happened to score higher on the test set."
