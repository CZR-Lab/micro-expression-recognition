"""Train and evaluate the six-class short-clip baseline."""
import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np
import sklearn
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.impute import SimpleImputer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from summarize_clip import EXTENDED_COLUMNS, FEATURE_COLUMNS


RESULTS = Path(__file__).resolve().parent / "results"
LABELS = ["anger", "disgust", "fear", "happy", "sad", "surprise"]


def load_split(rows, split, columns=FEATURE_COLUMNS):
    samples = [row for row in rows if row["split"] == split]
    labels = np.array([row["label"] for row in samples])
    if set(labels) != set(LABELS):
        raise ValueError(f"Expected all six classes in {split}")
    values = np.array([[float(row[col] or "nan") for col in columns] for row in samples])
    return values, labels, [row["sample_id"] for row in samples]


def save_matrix(matrix, path):
    fig = Figure(figsize=(7, 5.6), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.imshow(matrix, cmap="Blues", vmin=0)
    for i, row in enumerate(matrix):
        for j, count in enumerate(row):
            ax.text(j, i, str(count), ha="center", va="center",
                    color="white" if count > matrix.max() / 2 else "black")
    ax.set(xticks=range(len(LABELS)), xticklabels=LABELS, yticks=range(len(LABELS)),
           yticklabels=LABELS, xlabel="Predicted class", ylabel="True class",
           title=f"Short-clip classification on {matrix.sum()} test clips")
    fig.savefig(path, dpi=160)


def train(table, output, extended=False):
    with table.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    columns = EXTENDED_COLUMNS if extended else FEATURE_COLUMNS
    x_train, y_train, _ = load_split(rows, "train", columns)
    x_val, y_val, _ = load_split(rows, "val", columns)
    validation = {}
    best_score = -1
    candidates = {
        str(c): make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              LogisticRegression(C=c, class_weight="balanced", max_iter=3000))
        for c in (0.001, 0.01, 0.1, 1.0, 10.0)
    }
    if extended:
        for leaf in (2, 6, 12):
            candidates[f"extra_trees_leaf_{leaf}"] = make_pipeline(
                SimpleImputer(strategy="median"),
                ExtraTreesClassifier(n_estimators=350, min_samples_leaf=leaf,
                                     class_weight="balanced", random_state=42, n_jobs=2))
    for name, candidate in candidates.items():
        candidate.fit(x_train, y_train)
        score = f1_score(y_val, candidate.predict(x_val), labels=LABELS, average="macro", zero_division=0)
        validation[name] = float(score)
        if score > best_score:
            best_score, best_name, model = score, name, candidate

    x_test, y_test, sample_ids = load_split(rows, "test", columns)
    probabilities = model.predict_proba(x_test)
    predicted = model.classes_[probabilities.argmax(axis=1)]
    matrix = confusion_matrix(y_test, predicted, labels=LABELS)
    majority_class = max(LABELS, key=lambda label: np.count_nonzero(y_train == label))
    majority_predictions = [majority_class] * len(y_test)
    metrics = dict(sklearn_version=sklearn.__version__, selected_model=best_name,
                   validation_macro_f1=validation, train_count=len(y_train),
                   val_count=len(y_val), test_count=len(y_test), labels=LABELS,
                   correct=int(np.trace(matrix)), accuracy=accuracy_score(y_test, predicted),
                   macro_f1=f1_score(y_test, predicted, average="macro"),
                   confusion_matrix=matrix.tolist(),
                   majority_baseline=dict(label=majority_class, accuracy=accuracy_score(y_test, majority_predictions),
                                          macro_f1=f1_score(y_test, majority_predictions, average="macro", zero_division=0)),
                   per_class=classification_report(y_test, predicted, labels=LABELS, output_dict=True, zero_division=0))

    output.mkdir(parents=True, exist_ok=True)
    if not extended:
        metrics.update(selected_C=float(best_name), validation_macro_f1_by_C=validation)
    joblib.dump(dict(model=model, feature_columns=columns), output / "classifier.joblib", compress=3)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with (output / "test_predictions.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample_id", "label", "predicted", "confidence", *["p_" + c for c in model.classes_]])
        for sample_id, label, result, probs in zip(sample_ids, y_test, predicted, probabilities):
            writer.writerow([sample_id, label, result, probs.max(), *probs])
    save_matrix(matrix, output / "confusion_matrix.png")
    print(f"Test accuracy {metrics['accuracy']:.2%}, macro F1 {metrics['macro_f1']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--extended", action="store_true", help="使用扩展特征，并在验证集比较逻辑回归与极端随机树")
    args = parser.parse_args()
    table_dir = RESULTS / "classification_extended" if args.extended else RESULTS
    output_dir = RESULTS / ("classification_extended" if args.extended else "classification")
    train(args.table or table_dir / "short_clip_features.csv", args.output or output_dir, args.extended)
