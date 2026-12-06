"""Load MedIoT-Flow packet data, remove leaking columns, build feature sets and day-based splits.

Usage: python prepare_data.py <path to MedIoT_Flow_packet_level.csv> <output folder>
"""
import sys
import json
import numpy as np
import pandas as pd

CLASSES = ["normal", "recon", "spoof", "exfil", "inject"]

# Columns that describe the label itself or identify a session; never used as inputs.
LEAK_COLUMNS = ["attack_chain_id", "attack_stage", "stealth_level", "is_attack"]
ID_COLUMNS = ["timestamp", "src_ip", "dst_ip", "session_id", "flow_id", "device_name"]

# Fields that separate some attacks only because of how the simulator generated them.
SHORTCUT_COLUMNS = ["protocol", "traffic_type", "latency_ms", "hop_count", "src_port", "dst_port", "has_ports"]


def load(path):
    df = pd.read_csv(path, low_memory=False)
    df["label"] = df["attack_stage"].fillna("normal")
    df["payload_len"] = df["payload"].fillna("").str.len()
    df["has_ports"] = df["src_port"].notna().astype(int)
    df["has_seq"] = df["seq_num"].notna().astype(int)
    for c in ["src_port", "dst_port", "seq_num", "ack_num"]:
        df[c] = df[c].fillna(-1)
    df["tcp_flags"] = df["tcp_flags"].fillna("none")
    return df


def build_features(df):
    numeric = ["packet_length", "payload_len", "src_port", "dst_port", "seq_num", "ack_num",
               "has_ports", "has_seq", "latency_ms", "hop_count"]
    cats = pd.get_dummies(df[["protocol", "tcp_flags", "device_type", "traffic_type"]], dtype=np.int8)
    X = pd.concat([df[numeric].astype(float), cats], axis=1)
    full_cols = list(X.columns)
    reduced_cols = [c for c in full_cols
                    if not any(c == s or c.startswith(s + "_") for s in SHORTCUT_COLUMNS)]
    return X, full_cols, reduced_cols


def split(df):
    day = df["day"]
    return {"train": day.isin([1, 2, 3]), "val": day == 4, "test": day == 5, "benign_days": day.isin([6, 7])}


if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]
    df = load(src)
    X, full_cols, reduced_cols = build_features(df)
    y = df["label"].map({c: i for i, c in enumerate(CLASSES)}).astype(int)
    parts = split(df)
    X.to_parquet(f"{out}/features.parquet")
    pd.DataFrame({"y": y, "day": df["day"]}).to_parquet(f"{out}/labels.parquet")
    json.dump({"full": full_cols, "reduced": reduced_cols, "classes": CLASSES}, open(f"{out}/feature_sets.json", "w"), indent=1)
    counts = pd.crosstab(df["day"], df["label"])[CLASSES]
    counts.to_csv(f"{out}/class_counts_by_day.csv")
    print(counts)
    print("full features:", len(full_cols), "reduced features:", len(reduced_cols))
