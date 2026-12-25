"""Load a leakage-aware tabular view of the public Elliptic Bitcoin dataset.

This is for local research experiments. It does not turn the current Render app
into a real multi-institution federated system. The data files are intentionally
kept outside Git (see .gitignore).
"""

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np


# Elliptic's CSV has txId followed by f1..f166. Kaggle's current data card says
# f23..f94 and f131..f166 include future activity. Use f1..f22 and f95..f130.
SAFE_FEATURES = tuple(range(1, 23)) + tuple(range(95, 131))
FEATURE_COUNT = len(SAFE_FEATURES)


@dataclass(frozen=True)
class EllipticData:
    transaction_ids: np.ndarray
    time_steps: np.ndarray
    features: np.ndarray
    labels: np.ndarray
    edge_index: np.ndarray


def load_elliptic_data(dataset_dir: str | Path) -> EllipticData:
    """Load labeled rows, excluding unknown labels and known future-leaking columns.

    Labels are encoded as 1=illicit and 0=licit. The feature file is headerless:
    transaction ID followed by the 166 feature values (f1 is the time step).
    """
    root = Path(dataset_dir)
    classes_path = root / "elliptic_txs_classes.csv"
    features_path = root / "elliptic_txs_features.csv"
    edges_path = root / "elliptic_txs_edgelist.csv"
    missing = [str(path) for path in (classes_path, features_path, edges_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing Elliptic dataset file(s): " + ", ".join(missing))

    labels_by_id: Dict[str, int] = {}
    with classes_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not {"txId", "class"}.issubset(reader.fieldnames or []):
            raise ValueError("Elliptic classes file must have txId,class columns")
        for row in reader:
            label = row["class"].strip().lower()
            if label == "1":
                labels_by_id[row["txId"].strip()] = 1
            elif label == "2":
                labels_by_id[row["txId"].strip()] = 0

    ids, times, features, labels = [], [], [], []
    with features_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        for line_number, row in enumerate(reader, start=1):
            if not row:
                continue
            if len(row) != 167:
                raise ValueError(
                    f"Expected transaction ID plus 166 features on line {line_number}; "
                    f"found {len(row)} columns"
                )
            label = labels_by_id.get(row[0].strip())
            if label is None:
                continue
            try:
                values = [float(row[index]) for index in SAFE_FEATURES]
                time_step = int(float(row[1]))
                transaction_id = int(row[0])
            except (ValueError, IndexError) as exc:
                raise ValueError(f"Invalid numeric value on feature line {line_number}") from exc
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite feature value on line {line_number}")
            ids.append(transaction_id)
            times.append(time_step)
            features.append(values)
            labels.append(label)

    if not features:
        raise ValueError("No labeled Elliptic transactions were found")
    transaction_ids = np.asarray(ids, dtype=np.int64)
    node_by_id = {int(transaction_id): i for i, transaction_id in enumerate(transaction_ids)}
    edges = []
    with edges_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not {"txId1", "txId2"}.issubset(reader.fieldnames or []):
            raise ValueError("Elliptic edge file must have txId1,txId2 columns")
        for row in reader:
            source = node_by_id.get(int(row["txId1"]))
            target = node_by_id.get(int(row["txId2"]))
            if source is not None and target is not None:
                edges.append((source, target))
                edges.append((target, source))
    edge_index = np.asarray(edges, dtype=np.int64).T if edges else np.empty((2, 0), dtype=np.int64)

    return EllipticData(
        transaction_ids=transaction_ids,
        time_steps=np.asarray(times, dtype=np.int16),
        features=np.asarray(features, dtype=np.float32),
        labels=np.asarray(labels, dtype=np.int64),
        edge_index=edge_index,
    )


def temporal_split_masks(time_steps: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chronological split: steps 1-34 train, 35-39 validation, 40-49 test."""
    train = (time_steps >= 1) & (time_steps <= 34)
    validation = (time_steps >= 35) & (time_steps <= 39)
    test = (time_steps >= 40) & (time_steps <= 49)
    if not (train.any() and validation.any() and test.any()):
        raise ValueError("Elliptic dataset is missing rows for the configured temporal split")
    return train, validation, test
