"""Paired comparison of reference sets on the same target identities.

Only targets that are a reference in no set and generated successfully in every set enter the
accuracy comparison, so each set is scored on identical images of identical people. Generation
success is reported separately from classifier accuracy.
"""
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.data.io_utils import natural_key, read_json
from scripts.generated_test.manifest import restore_journal


# ---------------------------------------------------------------- loading
def load_set(name, kind, generation_run, evaluation_dir):
    generation_run, evaluation_dir = Path(generation_run).resolve(), Path(evaluation_dir).resolve()
    state = restore_journal(generation_run, read_json(generation_run / "generation_manifest.json"))
    summary = read_json(evaluation_dir / "evaluation_summary.json")
    if summary["status"] != "completed" or summary["evaluation_role"] != "Generated":
        raise ValueError(f"{name}: generated evaluation is not completed.")
    if Path(summary["generation_run"]).resolve() != generation_run:
        raise ValueError(f"{name}: evaluation belongs to another generation run.")
    if summary["role_fingerprint"] != state["reference_selection"]["role_fingerprint"]:
        raise ValueError(f"{name}: evaluation reference roles differ from the generation run.")
    rows = read_json(evaluation_dir / "predictions.json")
    probabilities = np.load(evaluation_dir / "class_probabilities.npy", allow_pickle=False)
    if probabilities.shape[0] != len(rows):
        raise ValueError(f"{name}: probabilities and predictions differ in length.")
    classes = read_json(evaluation_dir / "metrics.json")["classes"]
    index = {c: i for i, c in enumerate(classes)}
    predictions = {r["sample_id"]: {"correct": bool(r["correct"]), "predicted_label": r["predicted_label"],
                                    "target_probability": float(probabilities[i, index[r["true_label"]]])}
                   for i, r in enumerate(rows)}
    success = {r["sample_id"] for r in state["targets"] if r["status"] == "success"}
    if set(predictions) != success:
        raise ValueError(f"{name}: predictions do not match the successful generated identities.")
    return {"name": name, "kind": kind, "generation_run": str(generation_run), "evaluation_dir": str(evaluation_dir),
            "state": state, "classes": list(state["classes"]), "checkpoint_sha256": summary["checkpoint_sha256"],
            "seed": state["settings"]["seed"], "steps": state["settings"]["steps"], "cfg_scale": state["settings"]["cfg_scale"],
            "references": {c: state["references"][c]["sample_id"] for c in state["classes"]},
            "status": {r["sample_id"]: r["status"] for r in state["targets"]},
            "labels": {r["sample_id"]: r["class_label"] for r in state["targets"]},
            "predictions": predictions, "evaluation_accuracy": summary["accuracy"]}


# ---------------------------------------------------------------- statistics
def cochran_q(correct):
    """Cochran's Q for k related binary outcomes (rows: targets, columns: sets)."""
    from scipy.stats import chi2
    x = np.asarray(correct, dtype=float)
    n, k = x.shape
    columns, rows = x.sum(axis=0), x.sum(axis=1)
    total = x.sum()
    denominator = k*total - np.sum(rows**2)
    if n == 0 or k < 2 or denominator == 0:
        return {"q": 0.0, "df": k - 1, "p_value": 1.0}
    q = (k - 1) * (k*np.sum(columns**2) - total**2) / denominator
    return {"q": float(q), "df": k - 1, "p_value": float(chi2.sf(q, k - 1))}


def mcnemar_exact(first, second):
    from scipy.stats import binomtest
    first, second = np.asarray(first, bool), np.asarray(second, bool)
    only_first, only_second = int(np.sum(first & ~second)), int(np.sum(~first & second))
    discordant = only_first + only_second
    p_value = 1.0 if discordant == 0 else float(binomtest(min(only_first, only_second), discordant, 0.5).pvalue)
    return {"only_first_correct": only_first, "only_second_correct": only_second, "p_value": p_value}


def holm(p_values):
    order = np.argsort(p_values)
    adjusted, running = np.empty(len(p_values)), 0.0
    for rank, position in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[position]))
        adjusted[position] = running
    return adjusted.tolist()


def paired_bootstrap(correct, reps, seed, chunk=200):
    """Resample targets (rows) once per replicate and score every set on the same resample."""
    rng = np.random.default_rng(seed)
    x = np.asarray(correct, dtype=np.float32)
    n = x.shape[0]
    accuracies = []
    for start in range(0, reps, chunk):
        index = rng.integers(0, n, size=(min(chunk, reps - start), n))
        accuracies.append(x[index].mean(axis=1))
    return np.concatenate(accuracies)  # (reps, k)


def interval(values):
    low, high = np.percentile(values, [2.5, 97.5])
    return [float(low), float(high)]


# ---------------------------------------------------------------- analysis
def analyze(sets, reps, seed):
    names = [s["name"] for s in sets]
    checkpoints = {s["checkpoint_sha256"] for s in sets}
    settings = {(s["seed"], s["steps"], s["cfg_scale"]) for s in sets}
    if len(checkpoints) != 1:
        raise ValueError("Reference sets were evaluated by different classifier checkpoints.")
    if len(settings) != 1:
        raise ValueError("Reference sets differ in diffusion seed, steps or CFG; only the reference may change.")
    classes = [c for c in sets[0]["classes"] if all(c in s["classes"] for s in sets)]
    excluded = {s["references"][c] for s in sets for c in classes}
    universe = sorted({sid for s in sets for sid, label in s["labels"].items() if label in classes} - excluded)
    if any(set(universe) - set(s["status"]) for s in sets):
        raise ValueError("Reference sets do not share the same frozen target identities.")
    label = sets[0]["labels"]
    succeeded = {s["name"]: {sid for sid in universe if s["status"][sid] == "success"} for s in sets}
    common = sorted(set.intersection(*succeeded.values()))
    if not common:
        raise ValueError("No target generated successfully in every reference set.")
    correct = np.array([[s["predictions"][sid]["correct"] for s in sets] for sid in common], dtype=bool)
    predicted = [[s["predictions"][sid]["predicted_label"] for s in sets] for sid in common]
    target_probability = np.array([[s["predictions"][sid]["target_probability"] for s in sets] for sid in common])
    letters = np.array([label[sid] for sid in common])

    boot = paired_bootstrap(correct, reps, seed)
    accuracy = correct.mean(axis=0)
    random_columns = [i for i, s in enumerate(sets) if s["kind"] != "existing_hand_picked_brighter"]
    baseline_column = next((i for i, s in enumerate(sets) if s["kind"] == "existing_hand_picked_brighter"), None)

    def spread(columns):
        if len(columns) < 2:
            return None
        values, sampled = accuracy[columns], boot[:, columns]
        return {"sets": [names[i] for i in columns], "mean_accuracy": float(values.mean()),
                "sd_accuracy": float(values.std(ddof=1)), "min_accuracy": float(values.min()),
                "max_accuracy": float(values.max()), "range_percentage_points": float(100*(values.max() - values.min())),
                "range_ci95_percentage_points": [100*v for v in interval(sampled.max(axis=1) - sampled.min(axis=1))],
                "sd_ci95": interval(sampled.std(axis=1, ddof=1))}

    per_set = []
    for i, s in enumerate(sets):
        generated = len(succeeded[s["name"]])
        row = {"set": s["name"], "kind": s["kind"], "generation_run": s["generation_run"], "evaluation_dir": s["evaluation_dir"],
               "references": s["references"], "compared_count": len(common), "correct_count": int(correct[:, i].sum()),
               "accuracy": float(accuracy[i]), "accuracy_ci95": interval(boot[:, i]),
               "mean_target_probability": float(target_probability[:, i].mean()),
               "generation_success_count": generated, "generation_attempted_count": len(universe),
               "generation_success_rate": generated/len(universe),
               "full_evaluation_accuracy": s["evaluation_accuracy"]}
        if baseline_column is not None and i != baseline_column:
            difference = boot[:, i] - boot[:, baseline_column]
            row["difference_vs_set_0_percentage_points"] = float(100*(accuracy[i] - accuracy[baseline_column]))
            row["difference_vs_set_0_ci95_percentage_points"] = [100*v for v in interval(difference)]
        per_set.append(row)

    pairs = []
    for a in range(len(sets)):
        for b in range(a + 1, len(sets)):
            pairs.append(dict(mcnemar_exact(correct[:, a], correct[:, b]), first=names[a], second=names[b],
                              difference_percentage_points=float(100*(accuracy[a] - accuracy[b]))))
    for row, adjusted in zip(pairs, holm([r["p_value"] for r in pairs])):
        row["p_value_holm"] = adjusted

    per_letter = []
    for letter in classes:
        rows = letters == letter
        values = correct[rows]
        per_letter.append({"letter": letter, "compared_count": int(rows.sum()),
                           "accuracy_by_set": {names[i]: float(values[:, i].mean()) for i in range(len(sets))},
                           "range_percentage_points": float(100*(values.mean(axis=0).max() - values.mean(axis=0).min())),
                           "cochran_q": cochran_q(values),
                           "all_sets_correct": int(values.all(axis=1).sum()), "no_set_correct": int((~values).all(axis=1).sum()),
                           "reference_sensitive": int((values.any(axis=1) & ~values.all(axis=1)).sum()),
                           "references": {s["name"]: s["references"][letter] for s in sets}})
    for row, adjusted in zip(per_letter, holm([r["cochran_q"]["p_value"] for r in per_letter])):
        row["cochran_q"]["p_value_holm"] = adjusted

    hits = correct.sum(axis=1)
    same_prediction = sum(len(set(values)) == 1 for values in predicted)
    generation_mismatch = [sid for sid in universe if len({s["status"][sid] == "success" for s in sets}) > 1]
    targets = [{"sample_id": sid, "class_label": label[sid], "correct_set_count": int(hits[j]),
                "outcomes": {names[i]: {"correct": bool(correct[j, i]), "predicted_label": predicted[j][i],
                                        "target_probability": float(target_probability[j, i])} for i in range(len(sets))}}
               for j, sid in enumerate(common)]
    summary = {"status": "completed", "sets": names, "set_kinds": {s["name"]: s["kind"] for s in sets}, "classes": classes,
               "frozen_target_count": len(universe) + len(excluded), "excluded_reference_identities": len(excluded),
               "attempted_target_count": len(universe), "compared_target_count": len(common),
               "generation_success_differs_count": len(generation_mismatch),
               "checkpoint_sha256": checkpoints.pop(), "generation_seed": sets[0]["seed"], "sampling_steps": sets[0]["steps"],
               "cfg_scale": sets[0]["cfg_scale"], "bootstrap_replicates": reps, "bootstrap_seed": seed,
               "accuracy_by_set": {names[i]: float(accuracy[i]) for i in range(len(sets))},
               "all_sets": spread(list(range(len(sets)))), "random_sets_only": spread(random_columns),
               "cochran_q": cochran_q(correct),
               "target_agreement": {"all_sets_correct": int((hits == len(sets)).sum()), "no_set_correct": int((hits == 0).sum()),
                                    "reference_sensitive": int(((hits > 0) & (hits < len(sets))).sum()),
                                    "correct_set_count_histogram": {str(k): int(v) for k, v in sorted(Counter(hits.tolist()).items())},
                                    "identical_prediction_in_all_sets": int(same_prediction)},
               "letters_significant_after_holm": [r["letter"] for r in per_letter if r["cochran_q"]["p_value_holm"] < 0.05]}
    return {"summary": summary, "per_set": per_set, "pairwise": pairs, "per_letter": per_letter, "targets": targets,
            "excluded": {"reference_identities": sorted(excluded, key=natural_key), "generation_success_differs": generation_mismatch},
            "matrix": {"correct": correct, "letters": letters, "names": names}}
