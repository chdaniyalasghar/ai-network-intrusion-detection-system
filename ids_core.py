"""Shared schema and prediction code for the AI-Based Network Intrusion
Detection and Security Monitoring System.

The dashboard (app.py), the training script (train_model.py) and the tests all
use this module so that the CSV schema can never drift between them.
"""

from difflib import SequenceMatcher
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


# Common alternative header names (Zeek / CICFlowMeter / hand-made CSVs)
# mapped onto the NSL-KDD schema, so users are not forced into one exact
# 41-column layout.
COLUMN_ALIASES = {
    "protocol": "protocol_type",
    "proto": "protocol_type",
    "conn_state": "flag",
    "connection_state": "flag",
    "state": "flag",
    "orig_bytes": "src_bytes",
    "source_bytes": "src_bytes",
    "bytes_sent": "src_bytes",
    "resp_bytes": "dst_bytes",
    "destination_bytes": "dst_bytes",
    "bytes_received": "dst_bytes",
    "dur": "duration",
    "connection_duration": "duration",
    "service_name": "service",
    "dst_service": "service",
}

# Values used when an uploaded file does not provide a feature. Filled
# features are always reported back to the user as a warning, because
# predictions made with filled values are less reliable.
DEFAULT_VALUES = {c: 0 for c in NUMERIC_COLUMNS}
DEFAULT_VALUES.update({"protocol_type": "tcp", "service": "other", "flag": "SF"})

# Destination port -> NSL-KDD service name, for log-style CSVs that give
# ports instead of service names (e.g. firewall / web-server logs).
PORT_TO_SERVICE = {
    21: "ftp", 22: "ssh", 23: "telnet", 25: "smtp", 53: "domain_u",
    80: "http", 110: "pop_3", 143: "imap4", 443: "http_443",
    445: "microsoft_ds", 993: "imap4", 995: "pop_3", 1433: "sql_net",
    3306: "sql_net", 3389: "other", 5432: "sql_net", 8080: "http",
}

# A file must provide at least this many recognisable features before a
# prediction is meaningful at all.
MIN_RECOGNISED_FEATURES = 4


def _normalise_header(name) -> str:
    return str(name).strip().lower().replace(" ", "_").replace("-", "_")


def validate_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare an uploaded dataframe for the model, flexibly.

    Accepted inputs:
    - the exact 41-column NSL-KDD layout (sample_traffic.csv), any order;
    - the same columns with different case/spacing, or common alternative
      names (protocol, orig_bytes, conn_state, ...);
    - a partial CSV: recognised features are used, missing features are
      filled with defaults and reported in ``df.attrs["warnings"]``;
    - extra columns (IPs, timestamps, label, difficulty, ...) are ignored
      and reported as a warning instead of causing an error;
    - headerless raw NSL-KDD rows with 41, 42 or 43 columns.

    SchemaError is raised only when the file has no data rows or too few
    recognisable features for a meaningful prediction.
    """
    df = df.copy()
    warnings = []

    # Headerless raw NSL-KDD export: columns are 0..n and there are
    # 41 (features), 42 (+label) or 43 (+label+difficulty) of them.
    if all(str(c).strip().isdigit() for c in df.columns) and len(df.columns) in (41, 42, 43):
        df = df.iloc[:, :41]
        df.columns = FEATURE_COLUMNS
        warnings.append("Headerless NSL-KDD file detected; standard 41-feature order assumed.")
    else:
        rename = {}
        for col in df.columns:
            key = _normalise_header(col)
            target = COLUMN_ALIASES.get(key, key)
            if target in FEATURE_COLUMNS and target not in rename.values():
                rename[col] = target
        # Fuzzy pass: headers that are close to a feature name (relative /
        # similar words, e.g. "source byte count", "protocoltype",
        # "same service rate") are matched automatically when the match
        # is strong and unambiguous.
        for col in df.columns:
            if col in rename:
                continue
            key = _normalise_header(col)
            scored = []
            for feature in FEATURE_COLUMNS:
                if feature in rename.values():
                    continue
                ratio = SequenceMatcher(None, key, feature).ratio()
                key_tokens = set(key.split("_"))
                feat_tokens = set(feature.split("_"))
                overlap = len(key_tokens & feat_tokens) / max(len(feat_tokens), 1)
                scored.append((max(ratio, overlap if overlap == 1 else 0), feature))
            scored.sort(reverse=True)
            if scored and scored[0][0] >= 0.85 and (
                len(scored) == 1 or scored[0][0] - scored[1][0] >= 0.05
            ):
                rename[col] = scored[0][1]
                warnings.append(
                    f"Column '{col}' was matched to feature '{scored[0][1]}'."
                )
        df = df.rename(columns=rename)

    if len(df) == 0:
        raise SchemaError("The uploaded file contains no data rows.")

    # Log-style files often give a destination port instead of a service
    # name; derive the NSL-KDD service from the port when possible.
    if "service" not in df.columns:
        for port_col in ("dst_port", "destination_port", "dest_port", "dport"):
            if port_col in df.columns:
                ports = pd.to_numeric(df[port_col], errors="coerce")
                df["service"] = ports.map(PORT_TO_SERVICE).fillna("other")
                warnings.append(
                    f"Service names were derived from the '{port_col}' column."
                )
                break

    recognised = [c for c in FEATURE_COLUMNS if c in df.columns]
    if len(recognised) < MIN_RECOGNISED_FEATURES:
        raise SchemaError(
            "Too few recognisable traffic features in this file "
            f"(found: {', '.join(recognised) if recognised else 'none'}). "
            "Please include at least a few of: duration, protocol_type, "
            "service, flag, src_bytes, dst_bytes, count, srv_count. "
            "sample_traffic.csv in the project folder shows the full format."
        )

    extra = [str(c) for c in df.columns if c not in FEATURE_COLUMNS]
    if extra:
        warnings.append("Ignored extra column(s): " + ", ".join(extra))

    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    for col in missing:
        df[col] = DEFAULT_VALUES[col]
    if missing:
        warnings.append(
            f"{len(missing)} feature(s) were missing and filled with default "
            "values, so predictions are less reliable: " + ", ".join(missing)
        )

    df = df[FEATURE_COLUMNS]
    for col in NUMERIC_COLUMNS:
        converted = pd.to_numeric(df[col], errors="coerce")
        if converted.isna().any():
            warnings.append(f"Non-numeric value(s) in '{col}' were replaced with 0.")
            converted = converted.fillna(0)
        df[col] = converted
    for col in CATEGORICAL_COLUMNS:
        df[col] = df[col].astype(str).str.strip()
    df["protocol_type"] = df["protocol_type"].str.lower()
    df["service"] = df["service"].str.lower()
    df["flag"] = df["flag"].str.upper()
    df.attrs["warnings"] = warnings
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
    result.attrs["warnings"] = clean.attrs.get("warnings", [])
    return result
