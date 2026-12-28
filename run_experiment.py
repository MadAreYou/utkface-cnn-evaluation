"""Reproduce the selected CNN experiment on a trusted, authorised local UTKFace copy.

This research runner is separate from the historical results. Its pinned legacy
dependencies are for isolated research reproduction, not production use. It does
not fetch or redistribute images, expose an inference service, or publish weights.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parent
FILE_PATTERN = re.compile(r"\d+_[01]_[0-4]_\d{17}\.jpg\.chip\.jpg")
SEED = 1
IMAGE_SHAPE = (200, 200, 3)
BATCH_SIZE = 32
PER_CLASS = 500
POOL_SIZES = {"training": 375, "validation": 50, "final_evaluation": 60,
              "unseen_analysis": 6, "cloud_testing": 9}


@dataclass(frozen=True)
class Record:
    path: Path
    age: int
    label: int


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_dataset(root: Path) -> tuple[list[Record], dict]:
    """Apply the original filename filter and exclude every exact duplicate group."""
    if not root.is_dir():
        raise ValueError("Data must be an existing directory containing aligned and cropped JPEG files.")
    files = sorted(path for path in root.glob("*.jpg") if path.is_file())
    valid = [path for path in files if FILE_PATTERN.fullmatch(path.name)]
    candidates = []
    for path in valid:
        age, label, race = map(int, path.name.split("_")[:3])
        if 20 <= age <= 40 and race == 3:
            candidates.append(Record(path, age, label))
    groups = defaultdict(list)
    for row in candidates:
        groups[file_digest(row.path)].append(row)
    duplicates = [group for group in groups.values() if len(group) > 1]
    excluded = {row.path for group in duplicates for row in group}
    clean = [row for row in candidates if row.path not in excluded]
    before = Counter(row.label for row in candidates)
    after = Counter(row.label for row in clean)
    summary = {
        "files_scanned": len(files),
        "valid_filename_format": len(valid),
        "other_filenames_excluded": len(files) - len(valid),
        "candidates_before_duplicate_exclusion": {str(label): before[label] for label in (0, 1)},
        "exact_duplicate_groups": len(duplicates),
        "excluded_duplicate_images": len(excluded),
        "duplicate_groups_with_conflicting_labels": sum(len({row.label for row in group}) > 1 for group in duplicates),
        "clean_candidates": {str(label): after[label] for label in (0, 1)},
    }
    return clean, summary


def check_candidate_counts(records: list[Record]) -> None:
    counts = Counter(row.label for row in records)
    if any(counts[label] < PER_CLASS for label in (0, 1)):
        raise ValueError(f"Need {PER_CLASS} clean candidates per class; found class 0={counts[0]}, class 1={counts[1]}. Check the cropped dataset release and filename format.")


def select_and_split(records: list[Record]) -> dict[str, list[Record]]:
    """Reuse seed-1 legacy NumPy shuffling and the original five pool sizes."""
    import numpy as np

    check_candidate_counts(records)
    rng = np.random.RandomState(SEED)
    pools = {name: [] for name in POOL_SIZES}
    selected = []
    for label in (0, 1):
        candidates = [row for row in records if row.label == label]
        rng.shuffle(candidates)
        subset = candidates[:PER_CLASS]
        selected.extend(subset)
        start = 0
        for name, size in POOL_SIZES.items():
            pools[name].extend(subset[start:start + size])
            start += size
        if start != PER_CLASS:
            raise RuntimeError("Invalid pool sizes.")
    assigned = [row for rows in pools.values() for row in rows]
    if len(assigned) != 2 * PER_CLASS or len({row.path.name for row in assigned}) != len(assigned):
        raise RuntimeError("The pool assignments contain duplicate filenames or incorrect totals.")
    if {row.path for row in assigned} != {row.path for row in selected}:
        raise RuntimeError("Selected and assigned records differ.")
    for name, size in POOL_SIZES.items():
        if Counter(row.label for row in pools[name]) != {0: size, 1: size}:
            raise RuntimeError(f"Unexpected class counts in {name}.")
    return pools


def load_batch(rows: list[Record], rng=None):
    """Decode native RGB JPEGs, scale pixels and optionally mirror training images."""
    import numpy as np
    from PIL import Image

    if not rows:
        raise ValueError("Cannot load an empty batch.")
    images = np.empty((len(rows), *IMAGE_SHAPE), dtype=np.float32)
    labels = np.empty(len(rows), dtype=np.int32)
    for index, row in enumerate(rows):
        if row.label != int(row.path.name.split("_")[1]):
            raise ValueError("Filename label does not match the record.")
        with Image.open(row.path, formats=["JPEG"]) as image:
            if image.format != "JPEG" or image.mode != "RGB" or image.size != (200, 200):
                raise ValueError("Expected a 200 × 200 RGB JPEG in the cropped dataset; no resizing or colour conversion is applied.")
            images[index] = np.asarray(image)
        labels[index] = row.label
    images /= 255.0
    if rng is not None:
        mask = rng.random(len(rows)) < 0.5
        images[mask] = np.flip(images[mask], axis=2)
    return images, labels


def make_batches(rows: list[Record], *, training: bool, tf):
    import numpy as np

    class ModelImageBatches(tf.keras.utils.Sequence):
        def __init__(self):
            self.epoch = 0
            self.shuffle_rng = np.random.default_rng(SEED)
            self.order = np.arange(len(rows))
            if training:
                self.shuffle_rng.shuffle(self.order)

        def __len__(self):
            return (len(rows) + BATCH_SIZE - 1) // BATCH_SIZE

        def __getitem__(self, index):
            if not 0 <= index < len(self):
                raise IndexError(index)
            start = index * BATCH_SIZE
            batch_rows = [rows[i] for i in self.order[start:start + BATCH_SIZE]]
            rng = None
            if training:
                batch_seed = np.random.SeedSequence(SEED, spawn_key=(self.epoch, index))
                rng = np.random.default_rng(batch_seed)
            images, labels = load_batch(batch_rows, rng)
            return images, tf.keras.utils.to_categorical(labels, num_classes=2)

        def on_epoch_end(self):
            if training:
                self.epoch += 1
                self.order = self.shuffle_rng.permutation(len(rows))

    return ModelImageBatches()


def build_model(tf):
    """Selected architecture from the original study; no pretrained weights."""
    layers = tf.keras.layers
    model = tf.keras.Sequential([
        layers.Conv2D(32, (5, 5), padding="same", activation="relu", input_shape=IMAGE_SHAPE),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        layers.MaxPooling2D(pool_size=(4, 4)),
        layers.Flatten(),
        layers.Dense(16, activation="relu"),
        layers.Dense(2, activation="softmax"),
    ], name="wider_first_convolution_5x5")
    if model.count_params() != 331_730:
        raise RuntimeError("Model parameter count differs from the original architecture.")
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def confusion_matrix(actual, predicted) -> list[list[int]]:
    if len(actual) != len(predicted):
        raise ValueError("Actual and predicted label counts differ.")
    matrix = [[0, 0], [0, 0]]
    for a, p in zip(actual, predicted):
        if int(a) not in (0, 1) or int(p) not in (0, 1):
            raise ValueError("Unexpected label in evaluation.")
        matrix[int(a)][int(p)] += 1
    return matrix


def save_local_manifest(path: Path, pools: dict[str, list[Record]]) -> None:
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["filename", "age", "label", "pool"])
        for name, rows in pools.items():
            writer.writerows((row.path.name, row.age, row.label, name) for row in rows)


def run_training(pools: dict[str, list[Record]], summary: dict, epochs: int, device: str) -> Path:
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import numpy as np
    import PIL
    import tensorflow as tf

    if device == "auto":
        for gpu in tf.config.list_physical_devices("GPU"):
            tf.config.experimental.set_memory_growth(gpu, True)
    tf.keras.utils.set_random_seed(SEED)
    model = build_model(tf)
    training = make_batches(pools["training"], training=True, tf=tf)
    validation = make_batches(pools["validation"], training=False, tf=tf)
    # Check the training and validation image format before creating run artifacts.
    for pool in ("training", "validation"):
        rows = pools[pool]
        for start in range(0, len(rows), BATCH_SIZE):
            images, _ = load_batch(rows[start:start + BATCH_SIZE])
            if not 0.0 <= float(images.min()) <= float(images.max()) <= 1.0:
                raise ValueError("Image preprocessing produced pixels outside [0, 1].")
    output_root = ROOT / "outputs"
    output_root.mkdir(exist_ok=True)
    run_dir = Path(mkdtemp(prefix="reproduction-", dir=output_root))
    checkpoint = run_dir / "best.weights.h5"
    save_local_manifest(run_dir / "local_split_manifest.csv", pools)
    history = model.fit(
        training, validation_data=validation, epochs=epochs, shuffle=False, verbose=2,
        callbacks=[tf.keras.callbacks.ModelCheckpoint(
            str(checkpoint), monitor="val_loss", mode="min", save_best_only=True, save_weights_only=True,
        ), tf.keras.callbacks.CSVLogger(str(run_dir / "history.csv"))],
    ).history
    losses = history["val_loss"]
    if len(losses) != epochs or not all(map(math.isfinite, losses)) or not checkpoint.is_file():
        raise RuntimeError("Training did not finish with valid checkpoint and history artifacts.")
    best = min(range(len(losses)), key=losses.__getitem__)
    restored = build_model(tf)
    restored.load_weights(str(checkpoint))
    validation_metrics = restored.evaluate(validation, return_dict=True, verbose=0)
    if not math.isclose(float(validation_metrics["loss"]), float(losses[best]), abs_tol=0.001) or not math.isclose(float(validation_metrics["accuracy"]), float(history["val_accuracy"][best]), abs_tol=0.001):
        raise RuntimeError("Restored validation metrics do not match the selected checkpoint.")
    # Only now open the reserved final evaluation pool. The other holdouts remain unused.
    final_rows = pools["final_evaluation"]
    final = make_batches(final_rows, training=False, tf=tf)
    final_metrics = restored.evaluate(final, return_dict=True, verbose=0)
    predicted = np.argmax(restored.predict(final, verbose=0), axis=1)
    matrix = confusion_matrix([row.label for row in final_rows], predicted)
    accuracy = (matrix[0][0] + matrix[1][1]) / len(final_rows)
    if not math.isfinite(float(final_metrics["loss"])) or not math.isclose(accuracy, float(final_metrics["accuracy"]), abs_tol=1e-6):
        raise RuntimeError("Final evaluation and independently recomputed accuracy disagree.")
    result = {
        "provenance": "New local research reproduction, not the historical experiment.",
        "runtime": {"python": platform.python_version(), "tensorflow": tf.__version__, "numpy": np.__version__, "pillow": PIL.__version__, "requested_device": device},
        "dataset_summary": summary,
        "seed": SEED, "epochs": epochs, "selected_epoch": best + 1,
        "model_parameters": model.count_params(), "validation_loss": float(validation_metrics["loss"]),
        "validation_accuracy": float(validation_metrics["accuracy"]),
        "held_out_loss": float(final_metrics["loss"]), "held_out_accuracy": accuracy,
        "held_out_images": len(final_rows), "confusion_matrix_order": ["male_label", "female_label"],
        "confusion_matrix": matrix,
    }
    (run_dir / "reproduction_results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Selected epoch {best + 1} | validation loss {result['validation_loss']:.4f}")
    print(f"Held-out accuracy: {accuracy:.2%} ({len(final_rows)} images)")
    return run_dir


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Local directory of authorised UTKFace aligned and cropped files (*.jpg.chip.jpg).")
    parser.add_argument("--inspect-data", action="store_true", help="Print aggregate filename and exact-duplicate counts only; no training or image decoding.")
    parser.add_argument("--epochs", type=int, choices=range(1, 11), default=10, metavar="1-10", help="Train for 10 epochs by default (use 1 or 2 for a smoke run).")
    parser.add_argument("--device", choices=("cpu", "auto"), default="cpu", help="CPU by default; auto permits TensorFlow to use available GPUs.")
    args = parser.parse_args(argv)
    try:
        if not args.inspect_data and sys.version_info[:2] != (3, 10):
            raise ValueError("The pinned TensorFlow 2.12 reproduction uses Python 3.10. Use --inspect-data without ML dependencies on newer Python.")
        if sys.version_info < (3, 10):
            raise ValueError("Python 3.10 or later is required.")
        clean, summary = inspect_dataset(args.data)
        print(json.dumps(summary, indent=2))
        check_candidate_counts(clean)
        if args.inspect_data:
            print("Candidate-count check passed. Pixel format and model training have not been tested by inspection mode.")
            return 0
        pools = select_and_split(clean)
        run_dir = run_training(pools, summary, args.epochs, args.device)
        print(f"Local outputs: {run_dir}")
    except (ValueError, OSError, ImportError, RuntimeError) as error:
        print(f"Reproduction stopped: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
