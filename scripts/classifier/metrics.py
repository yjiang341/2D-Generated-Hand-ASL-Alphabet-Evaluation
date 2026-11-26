"""A-Z classification metrics, confusion plots, deterministic inference and paired statistics."""
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from scripts.data.io_utils import write_json

TRANSITIONS = ("correct_to_correct", "correct_to_incorrect", "incorrect_to_correct", "incorrect_to_incorrect")


def compute_metrics(y_true, y_pred, classes):
    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError("Expected nonempty paired predictions and labels.")
    labels = list(range(len(classes)))
    if any(int(value) not in labels for value in list(y_true) + list(y_pred)):
        raise ValueError("A-Z predictions must use the saved class mapping.")
    return {"sample_count": len(y_true), "classes": list(classes),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
            "classification_report": classification_report(y_true, y_pred, labels=labels, target_names=classes,
                                                         output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
            "confusion_matrix_normalized_true": confusion_matrix(y_true, y_pred, labels=labels, normalize="true").tolist()}


def write_confusion_matrices(directory, metrics):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for key, filename, title in (("confusion_matrix", "confusion_matrix.png", "Confusion matrix: counts"),
                                  ("confusion_matrix_normalized_true", "confusion_matrix_normalized.png", "Confusion matrix: recall per true class")):
        figure = Figure(figsize=(11, 10), dpi=130)
        FigureCanvasAgg(figure)
        ax = figure.add_subplot(111)
        values = np.asarray(metrics[key])
        heatmap = ax.imshow(values, cmap="Blues", vmin=0, vmax=1 if "normalized" in key else None)
        ax.set(xticks=range(len(metrics["classes"])), yticks=range(len(metrics["classes"])),
               xticklabels=metrics["classes"], yticklabels=metrics["classes"],
               xlabel="Predicted label", ylabel="True label", title=title)
        threshold = values.max() / 2
        for row in range(len(values)):
            for column in range(len(values)):
                if values[row, column]:
                    value = f"{values[row, column]:.2f}" if "normalized" in key else str(values[row, column])
                    ax.text(column, row, value, ha="center", va="center", fontsize=6,
                            color="white" if values[row, column] > threshold else "black")
        figure.colorbar(heatmap, ax=ax)
        figure.tight_layout()
        figure.savefig(directory / filename)


@torch.inference_mode()
def evaluate_classifier(model, loader, preprocessor, device, classes, amp=False, *, include_scores=False):
    model.eval()
    y_true, y_pred, predictions = [], [], []
    loss_sum = 0.0
    for images, labels, indices in loader:
        images = preprocessor(images.to(device, non_blocking=True), augment=False)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast(device_type=torch.device(device).type, enabled=amp):
            logits = model(images)
            loss = torch.nn.functional.cross_entropy(logits, labels, reduction="sum")
        if not torch.isfinite(logits).all() or not torch.isfinite(loss):
            raise RuntimeError("Classifier produced non-finite validation/test output.")
        probabilities = logits.float().softmax(dim=1)
        confidence, predicted = probabilities.max(dim=1)
        loss_sum += loss.item()
        true_values, predicted_values = labels.cpu().tolist(), predicted.cpu().tolist()
        y_true.extend(true_values)
        y_pred.extend(predicted_values)
        all_scores = probabilities.cpu().tolist() if include_scores else None
        for position, (index, actual, prediction, score) in enumerate(zip(indices.tolist(), true_values, predicted_values, confidence.cpu().tolist())):
            item = loader.dataset.records[index]
            row = {"sample_id": item["sample_id"], "path": item["path"],
                   "true_label": classes[actual], "predicted_label": classes[prediction],
                   "confidence": score, "correct": actual == prediction,
                   "is_reference": item["is_reference"]}
            if include_scores:
                values = all_scores[position]
                top = sorted(range(len(classes)), key=lambda k: values[k], reverse=True)[:3]
                row.update(class_probabilities=values,
                           top3=[{"label": classes[k], "probability": values[k]} for k in top])
            predictions.append(row)
    metrics = compute_metrics(y_true, y_pred, classes)
    metrics["loss"] = loss_sum / len(y_true)
    return metrics, predictions


def write_evaluation(directory, metrics, predictions, *, context=None):
    """metrics.json, predictions.json and confusion-matrix PNGs."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "metrics.json", dict(metrics, context=context or {}))
    write_json(directory / "predictions.json", predictions)
    write_confusion_matrices(directory, metrics)


def compute_paired_metrics(pairs, classes, generation_state):
    """Compare original and generated predictions for identical target images."""
    if not pairs or len({r["sample_id"] for r in pairs}) != len(pairs):
        raise ValueError("Paired metrics require nonempty unique target identities.")
    indices = {c: i for i, c in enumerate(classes)}
    truth = [indices[r["true_label"]] for r in pairs]
    real = compute_metrics(truth, [indices[r["real_predicted_label"]] for r in pairs], classes)
    generated = compute_metrics(truth, [indices[r["generated_predicted_label"]] for r in pairs], classes)
    for row in pairs:
        a = row["real_predicted_label"] == row["true_label"]
        b = row["generated_predicted_label"] == row["true_label"]
        group = ("correct" if a else "incorrect") + "_to_" + ("correct" if b else "incorrect")
        if row["real_correct"] != a or row["generated_correct"] != b or row["transition"] != group:
            raise ValueError("Paired correctness/transition disagrees with labels.")
        if row["prediction_changed"] != (row["real_predicted_label"] != row["generated_predicted_label"]):
            raise ValueError("Paired prediction-change flag disagrees with labels.")
    transitions = {key: sum(r["transition"] == key for r in pairs) for key in TRANSITIONS}
    per_class = []
    for label in classes:
        subset = [r for r in pairs if r["true_label"] == label]
        planned = sum(r["class_label"] == label and r["class_label"] in generation_state["classes"] for r in generation_state["targets"])
        a, b = real["classification_report"][label], generated["classification_report"][label]
        row = {"class_label": label, "paired_count": len(subset), "planned_target_count": planned,
               "generation_coverage": len(subset)/planned if planned else None,
               "generated_label_matches": sum(r["generated_correct"] for r in subset),
               "end_to_end_correct_fraction": sum(r["generated_correct"] for r in subset)/planned if planned else None}
        for name, key in (("precision", "precision"), ("recall", "recall"), ("f1", "f1-score")):
            row.update({"real_"+name: a[key], "generated_"+name: b[key], name+"_delta": b[key]-a[key]})
        row.update({key: sum(r["transition"] == key for r in subset) for key in TRANSITIONS})
        per_class.append(row)
    return {"real_paired": real, "generated": generated, "transition_counts": transitions,
            "transition_matrix": [[transitions["correct_to_correct"], transitions["correct_to_incorrect"]],
                                  [transitions["incorrect_to_correct"], transitions["incorrect_to_incorrect"]]],
            "deltas": {key: generated[key]-real[key] for key in ("accuracy", "macro_f1", "weighted_f1")},
            "accuracy_delta_percentage_points": 100*(generated["accuracy"]-real["accuracy"]),
            "prediction_changed_count": sum(r["prediction_changed"] for r in pairs),
            "mean_target_probability_delta": sum(r["target_probability_delta"] for r in pairs)/len(pairs),
            "per_class": per_class}
