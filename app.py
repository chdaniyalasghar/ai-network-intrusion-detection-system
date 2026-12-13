"""Streamlit security monitoring dashboard.

Run from this folder:
    pip install -r requirements.txt
    streamlit run app.py
Then open http://localhost:8501 in a browser.
"""

import json
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

from ids_core import (
    BASE_DIR,
    CLASSES,
    METRICS_PATH,
    SchemaError,
    load_model,
    predict_dataframe,
)

st.set_page_config(
    page_title="AI Network Intrusion Detection",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_resource
def get_model():
    return load_model()


@st.cache_data
def load_metrics() -> dict:
    if METRICS_PATH.exists():
        with open(METRICS_PATH, encoding="utf-8") as fh:
            return json.load(fh)
    return {}


@st.cache_data
def load_demo_pool() -> pd.DataFrame:
    path = BASE_DIR / "data" / "demo_pool.csv"
    if path.exists():
        return pd.read_csv(path)
    return pd.read_csv(BASE_DIR / "sample_traffic.csv")


def record_alerts(results: pd.DataFrame, source: str) -> None:
    attacks = results[results["is_attack"]].copy()
    if attacks.empty:
        return
    now = datetime.now()
    attacks.insert(
        0, "timestamp",
        [now - timedelta(seconds=int(i)) for i in range(len(attacks))][::-1],
    )
    attacks["source"] = source
    keep = ["timestamp", "source", "prediction", "severity", "confidence",
            "protocol_type", "service", "flag", "src_bytes", "dst_bytes"]
    new_alerts = attacks[keep]
    if "alerts" in st.session_state and not st.session_state["alerts"].empty:
        st.session_state["alerts"] = pd.concat(
            [st.session_state["alerts"], new_alerts], ignore_index=True
        )
    else:
        st.session_state["alerts"] = new_alerts.reset_index(drop=True)


def show_kpis(results: pd.DataFrame) -> None:
    total = len(results)
    attacks = int(results["is_attack"].sum())
    normal = total - attacks
    attack_rate = (attacks / total * 100) if total else 0
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total connections analysed", f"{total:,}")
    col2.metric("Normal traffic", f"{normal:,}")
    col3.metric("Attacks detected", f"{attacks:,}")
    col4.metric("Attack rate", f"{attack_rate:.1f}%")


def show_charts(results: pd.DataFrame) -> None:
    left, right = st.columns(2)
    with left:
        st.subheader("Prediction distribution")
        counts = (
            results["prediction"].value_counts()
            .reindex(CLASSES).fillna(0).astype(int)
        )
        st.bar_chart(counts)
    with right:
        st.subheader("Traffic by protocol")
        st.bar_chart(results["protocol_type"].value_counts())
    st.subheader("Connections over the analysed sequence")
    sequence = results.copy()
    sequence["attack_flag"] = sequence["is_attack"].astype(int)
    window = max(5, len(sequence) // 20)
    sequence["rolling_attack_rate"] = (
        sequence["attack_flag"].rolling(window, min_periods=1).mean()
    )
    st.line_chart(sequence.set_index("row_id")["rolling_attack_rate"])


def show_results_table(results: pd.DataFrame) -> None:
    display = results.copy()
    display["confidence"] = (display["confidence"] * 100).round(1)
    st.dataframe(
        display[
            ["row_id", "prediction", "severity", "confidence",
             "protocol_type", "service", "flag", "duration",
             "src_bytes", "dst_bytes", "count", "srv_count"]
        ].rename(columns={"confidence": "confidence (%)"}),
        use_container_width=True,
        hide_index=True,
    )
    st.download_button(
        "Download full results as CSV",
        data=results.to_csv(index=False).encode("utf-8"),
        file_name="ids_prediction_results.csv",
        mime="text/csv",
    )


def main() -> None:
    st.title("🛡️ AI-Based Network Intrusion Detection")
    st.caption(
        "Security Monitoring System — Information Security semester project | "
        "Daniyal Saeed (SAP ID 53937) & Daniyal Asghar (SAP ID 53731) | "
        "BS Data Science, Riphah International University, Islamabad"
    )

    try:
        model = get_model()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    metrics = load_metrics()
    page = st.sidebar.radio(
        "Dashboard sections",
        ["Overview & Live Monitoring", "Upload & Predict",
         "Alerts & Logs", "Model Performance", "About This System"],
    )
    st.sidebar.markdown("---")
    if st.session_state.get("upload_name"):
        st.sidebar.write(
            f"**📄 Working file:** {st.session_state['upload_name']}"
        )
        uploaded_results = st.session_state.get("upload_results")
        if uploaded_results is not None:
            st.sidebar.write(
                f"{len(uploaded_results):,} connections analysed from this file"
            )
    else:
        st.sidebar.write("**📄 Working file:** sample_traffic.csv (bundled)")
    if metrics:
        st.sidebar.markdown("---")
        st.sidebar.write(f"**Model:** {metrics.get('best_model', '-')}")
        if metrics.get("alert_threshold") is not None:
            st.sidebar.write(
                f"**Alert threshold:** P(attack) ≥ {metrics['alert_threshold']:.2f}"
            )
        st.sidebar.write("**Dataset:** NSL-KDD (KDDTrain+ / KDDTest+)")
        test = metrics.get("official_test", {})
        if test:
            st.sidebar.write(
                f"**KDDTest+ accuracy:** {test['accuracy'] * 100:.2f}%"
            )
            st.sidebar.write(
                f"**KDDTest+ macro F1:** {test['macro_f1'] * 100:.2f}%"
            )

    if page == "Overview & Live Monitoring":
        st.header("Overview")
        st.caption(
            "Working file: "
            + st.session_state.get("upload_name", "sample_traffic.csv (bundled)")
        )
        st.write(
            "The figures below are produced by running the trained model on "
            "the bundled sample traffic. Use the simulated live monitoring "
            "button to stream further connections through the detector."
        )
        sample = pd.read_csv(BASE_DIR / "sample_traffic.csv")
        results = predict_dataframe(model, sample)
        show_kpis(results)
        show_charts(results)

        st.header("Simulated live monitoring")
        st.write(
            "Each batch draws real held-out NSL-KDD test connections and "
            "classifies them one batch at a time, the way a monitoring "
            "console would process a live feed. Attack rows are added to "
            "the Alerts & Logs page. Results accumulate across batches "
            "until you clear them."
        )
        sources = ["Demo pool (held-out test connections)", "Sample traffic"]
        if st.session_state.get("upload_results") is not None:
            sources.append("My uploaded file")
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            source = st.selectbox("Data source", sources)
        with col_b:
            batch_size = st.slider("Connections per batch", 10, 200, 60, step=10)
        with col_c:
            auto_run = st.checkbox("Auto-run batches")
            interval = st.slider("Seconds between batches", 2, 30, 5)

        def run_batch():
            if source.startswith("Demo pool"):
                pool = load_demo_pool()
            elif source == "Sample traffic":
                pool = pd.read_csv(BASE_DIR / "sample_traffic.csv")
            else:
                pool = st.session_state["upload_results"]
            batch = pool.sample(
                n=min(batch_size, len(pool)),
                random_state=int(datetime.now().timestamp() * 1000) % 1_000_000,
            )
            new_results = predict_dataframe(model, batch)
            record_alerts(new_results, f"Live monitoring ({source})")
            previous = st.session_state.get("live_results")
            if previous is not None and not previous.empty:
                combined = pd.concat([previous, new_results], ignore_index=True)
            else:
                combined = new_results
            combined["row_id"] = range(1, len(combined) + 1)
            st.session_state["live_results"] = combined
            st.session_state["live_batches"] = (
                st.session_state.get("live_batches", 0) + 1
            )

        btn_a, btn_b, btn_c = st.columns(3)
        with btn_a:
            if st.button("▶ Run one batch", type="primary"):
                run_batch()
        with btn_b:
            if st.button("▶▶ Run 5 batches"):
                for _ in range(5):
                    run_batch()
        with btn_c:
            if st.button("Clear live results"):
                st.session_state.pop("live_results", None)
                st.session_state["live_batches"] = 0
                st.rerun()

        live_results = st.session_state.get("live_results")
        if live_results is not None and not live_results.empty:
            st.caption(
                "Live monitoring source: "
                + (
                    st.session_state.get("upload_name", "uploaded file")
                    if source == "My uploaded file"
                    else source
                )
            )
            st.success(
                f"{st.session_state.get('live_batches', 0)} batch(es) run — "
                f"{len(live_results)} connections monitored: "
                f"{int(live_results['is_attack'].sum())} attack(s) detected, "
                f"{int((~live_results['is_attack']).sum())} normal."
            )
            show_kpis(live_results)
            show_charts(live_results)
            st.subheader("Monitored connections")
            show_results_table(live_results)

        if auto_run:
            import time
            time.sleep(interval)
            run_batch()
            st.rerun()

    elif page == "Upload & Predict":
        st.header("Upload network traffic CSV")
        st.write(
            "Upload your network traffic as CSV. The full 41-column format "
            "of **sample_traffic.csv** gives the best results, but partial "
            "files also work: recognised columns are used, extra columns "
            "are ignored, and missing features are filled with defaults "
            "(you will see a warning). Common alternative names such as "
            "`protocol`, `orig_bytes` and `conn_state` are understood, and "
            "headerless NSL-KDD .txt exports are accepted too."
        )
        uploaded = st.file_uploader(
            "Choose a CSV or TXT file", type=["csv", "txt"], key="traffic_upload"
        )
        if uploaded is not None:
            # Process each uploaded file only once. Results are kept in
            # session state so they survive switching to other dashboard
            # sections and coming back, without re-uploading the file or
            # recording duplicate alerts.
            file_id = getattr(uploaded, "file_id", None) or (
                uploaded.name, uploaded.size
            )
            if st.session_state.get("upload_file_id") != file_id:
                try:
                    raw = uploaded.getvalue().decode("utf-8", errors="replace")
                    first_line = raw.lstrip().splitlines()[0] if raw.strip() else ""
                    headerless = first_line[:1].isdigit()
                    from io import StringIO
                    uploaded_df = pd.read_csv(
                        StringIO(raw), header=None if headerless else 0
                    )
                except Exception as exc:  # unreadable file
                    st.error(f"Could not read this file as CSV: {exc}")
                    return
                try:
                    results = predict_dataframe(model, uploaded_df)
                except SchemaError as exc:
                    st.error(str(exc))
                    return
                record_alerts(results, f"Upload: {uploaded.name}")
                st.session_state["upload_file_id"] = file_id
                st.session_state["upload_results"] = results
                st.session_state["upload_name"] = uploaded.name
                st.session_state["upload_warnings"] = results.attrs.get(
                    "warnings", []
                )

        results = st.session_state.get("upload_results")
        if results is not None:
            st.success(
                f"Analysed {len(results)} connection(s) from "
                f"{st.session_state.get('upload_name', 'uploaded file')}."
            )
            for warning in st.session_state.get("upload_warnings", []):
                st.warning(warning)
            show_kpis(results)
            show_charts(results)
            st.subheader("Predictions")
            show_results_table(results)
            if st.button("Clear uploaded results"):
                for key in ("upload_file_id", "upload_results",
                            "upload_name", "upload_warnings"):
                    st.session_state.pop(key, None)
                st.rerun()

    elif page == "Alerts & Logs":
        st.header("Security alerts log")
        if st.session_state.get("upload_name"):
            st.caption(
                f"Working file: {st.session_state['upload_name']} "
                "(alerts below also include live monitoring batches)"
            )
        alerts = st.session_state.get("alerts")
        if alerts is None or alerts.empty:
            st.info(
                "No alerts yet in this session. Run a simulated monitoring "
                "batch or upload a traffic CSV and detected attacks will "
                "appear here."
            )
        else:
            display = alerts.copy()
            display["confidence"] = (display["confidence"] * 100).round(1)
            st.metric("Total alerts this session", len(display))
            st.bar_chart(display["prediction"].value_counts())
            st.dataframe(
                display.sort_values("timestamp", ascending=False)
                .rename(columns={"confidence": "confidence (%)"}),
                use_container_width=True,
                hide_index=True,
            )
            st.download_button(
                "Download alerts log as CSV",
                data=alerts.to_csv(index=False).encode("utf-8"),
                file_name="ids_alerts_log.csv",
                mime="text/csv",
            )
            if st.button("Clear alerts log"):
                st.session_state["alerts"] = pd.DataFrame()
                st.rerun()

    elif page == "Model Performance":
        st.header("Model performance")
        if not metrics:
            st.warning("outputs/metrics.json not found. Run: python train_model.py")
            return
        st.write(
            "Random Forest, XGBoost and LightGBM were tuned with a bounded "
            "randomized search on a stratified 20% validation split of "
            "KDDTrain+ (Decision Tree and Logistic Regression are shown as "
            "context baselines). Before tuning, class-imbalance handling "
            "and feature-set size were compared on the same split. The "
            "selected model by **validation macro F1-score** was retrained "
            "on the full training set, its alert threshold was tuned on "
            "validation probabilities, and it was evaluated once on the "
            "official KDDTest+ set, which contains attack types never seen "
            "in training — so the test scores are lower and more realistic. "
            "KDDTest+ was not used for any tuning or selection decision."
        )
        if metrics.get("alert_threshold") is not None:
            st.info(
                f"Alert rule: a connection is flagged when P(attack) ≥ "
                f"{metrics['alert_threshold']:.2f} (threshold chosen on "
                f"validation data by maximising the F2 score). "
                f"Imbalance handling: {metrics.get('chosen_balancing', '-')}."
            )
        comparison = pd.DataFrame(
            [
                {
                    "Model": name,
                    "Validation accuracy (%)": round(m["accuracy"] * 100, 2),
                    "Validation macro precision (%)": round(m["macro_precision"] * 100, 2),
                    "Validation macro recall (%)": round(m["macro_recall"] * 100, 2),
                    "Validation macro F1 (%)": round(m["macro_f1"] * 100, 2),
                }
                for name, m in metrics["validation"].items()
            ]
        ).sort_values("Validation macro F1 (%)", ascending=False)
        st.subheader("Model comparison (validation split)")
        st.dataframe(comparison, use_container_width=True, hide_index=True)
        st.success(f"Selected model: {metrics['best_model']}")

        test = metrics["official_test"]
        st.subheader("Final evaluation on official KDDTest+ set")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Accuracy", f"{test['accuracy'] * 100:.2f}%")
        col2.metric("Macro precision", f"{test['macro_precision'] * 100:.2f}%")
        col3.metric("Macro recall", f"{test['macro_recall'] * 100:.2f}%")
        col4.metric("Macro F1-score", f"{test['macro_f1'] * 100:.2f}%")
        col5, col6, col7 = st.columns(3)
        col5.metric("Binary accuracy (Normal vs Attack)",
                    f"{test['binary_accuracy'] * 100:.2f}%")
        col6.metric("Attack recall", f"{test['binary_attack_recall'] * 100:.2f}%")
        col7.metric("Attack precision",
                    f"{test['binary_attack_precision'] * 100:.2f}%")

        st.subheader("Per-class results (KDDTest+)")
        per_class = pd.DataFrame(test["per_class"]).T
        per_class = per_class.reindex(CLASSES)
        for col in ("precision", "recall", "f1"):
            per_class[col] = (per_class[col] * 100).round(2)
        st.dataframe(
            per_class.rename(
                columns={"precision": "Precision (%)", "recall": "Recall (%)",
                         "f1": "F1-score (%)", "support": "Support"}
            ),
            use_container_width=True,
        )

        baseline = metrics.get("baseline_official_test")
        if baseline:
            st.subheader("Baseline vs improved model (KDDTest+)")
            rows = []
            for label, key in [
                ("Accuracy", "accuracy"), ("Macro F1", "macro_f1"),
                ("Attack precision", "binary_attack_precision"),
                ("Attack recall", "binary_attack_recall"),
            ]:
                rows.append({
                    "Metric": label,
                    "Original baseline (%)": round(baseline[key] * 100, 2),
                    "Improved model (%)": round(test[key] * 100, 2),
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True,
                         hide_index=True)

        st.subheader("Confusion matrix (KDDTest+)")
        cm_path = BASE_DIR / "outputs" / "confusion_matrix.png"
        if cm_path.exists():
            st.image(str(cm_path), width=560)
        st.dataframe(
            pd.DataFrame(test["confusion_matrix"], index=CLASSES, columns=CLASSES),
            use_container_width=True,
        )

    else:  # About
        st.header("About this system")
        st.markdown(
            """
**Project:** AI-Based Network Intrusion Detection and Security Monitoring System

**Course:** Information Security
**Teacher:** Muhammad Saddam
**Group members:** Daniyal Saeed (SAP ID 53937) and Daniyal Asghar (SAP ID 53731)
**Programme:** BS Data Science, Faculty of Computing, Riphah International
University, Islamabad

**How it works**

1. Each network connection is described by 41 features (duration, protocol,
   service, byte counts, error rates, host statistics, and so on).
2. A machine-learning pipeline cleans the data, one-hot encodes the
   categorical features, scales the numeric features, and classifies the
   connection as **Normal**, **DoS**, **Probe**, **R2L** or **U2R**.
   Random Forest, XGBoost and LightGBM were compared after
   class-imbalance handling, feature-selection experiments and
   hyperparameter tuning on validation data only.
3. A connection is flagged as an attack when P(attack) reaches the tuned
   alert threshold shown in the sidebar; the dashboard summarises
   traffic, raises alerts for detected attacks, and keeps a downloadable
   alerts log.

**Dataset:** NSL-KDD (KDDTrain+ / KDDTest+), Canadian Institute for
Cybersecurity, University of New Brunswick —
https://www.unb.ca/cic/datasets/nsl.html

**Honest limitations:** NSL-KDD is an older benchmark derived from 1999
traffic, so it does not represent modern encrypted traffic. The KDDTest+
set deliberately contains unseen attack types, which lowers the measured
scores. Raw packet captures (pcap) from Wireshark/tcpdump do not directly
match the 41-feature schema; see `docs/KALI_LAB_GUIDE.md` for the lab demo
and this limitation.
            """
        )


if __name__ == "__main__":
    main()
