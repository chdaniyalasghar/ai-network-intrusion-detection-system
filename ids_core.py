"""Shared schema and prediction code for the AI-Based Network Intrusion
Detection and Security Monitoring System.

The dashboard (app.py), the training script (train_model.py) and the tests all
use this module so that the CSV schema can never drift between them.
"""

from pathlib import Path

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "ids_model.joblib"
METRICS_PATH = BASE_DIR / "outputs" / "metrics.json"

# The 41 NSL-KDD connection features, in dataset order.
FEATURE_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins",
    "logged_in", "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
]

CATEGORICAL_COLUMNS = ["protocol_type", "service", "flag"]
NUMERIC_COLUMNS = [c for c in FEATURE_COLUMNS if c not in CATEGORICAL_COLUMNS]

CLASSES = ["Normal", "DoS", "Probe", "R2L", "U2R"]

# NSL-KDD attack name -> attack category (standard NSL-KDD grouping).
ATTACK_CATEGORY = {
    "normal": "Normal",
    # Denial of Service
    "apache2": "DoS", "back": "DoS", "land": "DoS", "mailbomb": "DoS",
    "neptune": "DoS", "pod": "DoS", "processtable": "DoS", "smurf": "DoS",
    "teardrop": "DoS", "udpstorm": "DoS",
    # Probe / surveillance
    "ipsweep": "Probe", "mscan": "Probe", "nmap": "Probe", "portsweep": "Probe",
    "saint": "Probe", "satan": "Probe",
    # Remote to Local
    "ftp_write": "R2L", "guess_passwd": "R2L", "httptunnel": "R2L",
    "imap": "R2L", "multihop": "R2L", "named": "R2L", "phf": "R2L",
    "sendmail": "R2L", "snmpgetattack": "R2L", "snmpguess": "R2L", "spy": "R2L",
    "warezclient": "R2L", "warezmaster": "R2L", "worm": "R2L",
    "xlock": "R2L", "xsnoop": "R2L",
    # User to Root
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R",
    "ps": "U2R", "rootkit": "U2R", "sqlattack": "U2R", "xterm": "U2R",
}

SEVERITY = {
    "Normal": "None",
    "Probe": "Medium",
    "DoS": "High",
    "R2L": "High",
    "U2R": "Critical",
}


class SchemaError(ValueError):
    """Raised when an uploaded CSV does not match the model schema."""


def validate_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Check an uploaded dataframe against the model schema.

    Extra columns named 'label' or 'difficulty' are dropped so that raw
    NSL-KDD exports also work. Any other mismatch raises SchemaError with a
    message that names the missing / unexpected columns.
    """
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    for optional in ("label", "difficulty"):
        if optional in df.columns:
            df = df.drop(columns=[optional])

    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    extra = [c for c in df.columns if c not in FEATURE_COLUMNS]
    if missing or extra:
        parts = []
        if missing:
            parts.append("Missing column(s): " + ", ".join(missing))
        if extra:
            parts.append("Unexpected column(s): " + ", ".join(extra))
        raise SchemaError(
            "This CSV does not match the model schema. "
            + ". ".join(parts)
            + ". Please upload a file with the same 41 columns as sample_traffic.csv."
        )
    if len(df) == 0:
        raise SchemaError("The uploaded CSV contains no data rows.")

    df = df[FEATURE_COLUMNS]
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    bad_numeric = [c for c in NUMERIC_COLUMNS if df[c].isna().any()]
    if bad_numeric:
        raise SchemaError(
            "Non-numeric value(s) found in numeric column(s): "
            + ", ".join(bad_numeric)
            + ". Please check the CSV and try again."
        )
    for col in CATEGORICAL_COLUMNS:
        df[col] = df[col].astype(str).str.strip()
    return df


def load_model(path: Path = MODEL_PATH):
    """Load the saved model bundle.

    The bundle is a dict with the fitted pipeline, the tuned alert
    threshold and metadata. A bare pipeline (older format) is also
    accepted and wrapped with the default 0.50 threshold.
    """
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Trained model not found at {path}. Run: python train_model.py"
        )
    bundle = joblib.load(path)
    if isinstance(bundle, dict) and "pipeline" in bundle:
        return bundle
    return {"pipeline": bundle, "threshold": 0.50, "model_name": "Unknown"}


def predict_dataframe(model, df: pd.DataFrame, threshold: float = None) -> pd.DataFrame:
    """Predict categories for a schema-valid dataframe.

    Alert rule (threshold tuned on validation data, see train_model.py):
    a connection is flagged as an attack when P(attack) >= threshold,
    where P(attack) = 1 - P(Normal). The predicted attack category is
    then the most probable attack class; otherwise the prediction is
    Normal. Returns the input rows plus prediction, is_attack,
    attack_probability, confidence (probability of the predicted
    category) and severity columns.
    """
    if isinstance(model, dict) and "pipeline" in model:
        pipeline = model["pipeline"]
        if threshold is None:
            threshold = float(model.get("threshold", 0.50))
    else:
        pipeline = model
        if threshold is None:
            threshold = 0.50

    clean = validate_dataframe(df)
    probabilities = pipeline.predict_proba(clean)
    if isinstance(model, dict) and model.get("classes"):
        classes = [str(c) for c in model["classes"]]
    else:
        classes = [
            CLASSES[int(c)] if str(c).isdigit() and int(c) < len(CLASSES)
            else str(c)
            for c in pipeline.classes_
        ]
    # Align probability columns to the canonical CLASSES order.
    aligned = pd.DataFrame(0.0, index=range(len(clean)), columns=CLASSES)
    for j, cls in enumerate(classes):
        if cls in aligned.columns:
            aligned[cls] = probabilities[:, j]
    proba = aligned.values
    normal_idx = CLASSES.index("Normal")
    attack_probability = 1.0 - proba[:, normal_idx]
    attack_classes = [c for c in CLASSES if c != "Normal"]
    attack_idx = [CLASSES.index(c) for c in attack_classes]
    best_attack = proba[:, attack_idx].argmax(axis=1)
    is_attack = attack_probability >= threshold
    predictions = [
        attack_classes[best_attack[i]] if is_attack[i] else "Normal"
        for i in range(len(clean))
    ]
    confidence = [
        proba[i, CLASSES.index(predictions[i])] for i in range(len(clean))
    ]

    result = clean.copy()
    result.insert(0, "row_id", range(1, len(clean) + 1))
    result["prediction"] = predictions
    result["is_attack"] = is_attack
    result["attack_probability"] = attack_probability
    result["confidence"] = confidence
    result["severity"] = result["prediction"].map(SEVERITY)
    return result
