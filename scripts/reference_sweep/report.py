"""Reference-sweep figures (PNG) and English PDF report."""
from pathlib import Path

import numpy as np
from reportlab.platypus import PageBreak

from scripts.report.pdf_utils import WIDTH, build, heading, image, p, plain, table

BASELINE_COLOR, RANDOM_COLOR = "#C0392B", "#087E8B"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _color(kind):
    return BASELINE_COLOR if kind == "existing_hand_picked_brighter" else RANDOM_COLOR


def save_figures(result, directory):
    plt = _plt()
    directory = Path(directory)
    summary, per_set, per_letter = result["summary"], result["per_set"], result["per_letter"]
    names = summary["sets"]
    paths = {}

    figure, axis = plt.subplots(figsize=(8, 4.2), dpi=150)
    for i, row in enumerate(per_set):
        low, high = row["accuracy_ci95"]
        axis.errorbar(i, 100*row["accuracy"], yerr=[[100*(row["accuracy"] - low)], [100*(high - row["accuracy"])]],
                      fmt="o", color=_color(row["kind"]), capsize=5, markersize=8)
        axis.annotate(f"{100*row['accuracy']:.2f}%", (i, 100*high), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
    if summary["random_sets_only"]:
        axis.axhline(100*summary["random_sets_only"]["mean_accuracy"], color=RANDOM_COLOR, linestyle="--", linewidth=1,
                     label="mean of random sets")
        axis.legend(loc="lower right", fontsize=8)
    axis.set_xticks(range(len(names)), [n + ("\n(hand-picked)" if r["kind"] == "existing_hand_picked_brighter" else "\n(random)")
                                        for n, r in zip(names, per_set)], fontsize=8)
    axis.set_ylabel("Accuracy on shared targets (%)")
    axis.set_title(f"Frozen ResNet18 accuracy per reference set (n = {summary['compared_target_count']} paired targets, 95% bootstrap CI)", fontsize=9)
    axis.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    paths["accuracy_by_set"] = directory / "accuracy_by_set.png"
    figure.savefig(paths["accuracy_by_set"])
    plt.close(figure)

    letters = [r["letter"] for r in per_letter]
    values = np.array([[100*r["accuracy_by_set"][n] for n in names] for r in per_letter])
    figure, axis = plt.subplots(figsize=(1.6 + 1.05*len(names), 9.5), dpi=150)
    shown = axis.imshow(values, cmap="RdYlGn", vmin=max(0, values.min() - 2), vmax=100, aspect="auto")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            axis.text(j, i, f"{values[i, j]:.1f}", ha="center", va="center", fontsize=7)
    axis.set_xticks(range(len(names)), names, fontsize=8)
    axis.set_yticks(range(len(letters)), letters, fontsize=8)
    axis.set_title("Per-letter accuracy (%) by reference set", fontsize=9)
    figure.colorbar(shown, ax=axis, fraction=0.05, pad=0.03)
    figure.tight_layout()
    paths["per_letter_accuracy"] = directory / "per_letter_accuracy.png"
    figure.savefig(paths["per_letter_accuracy"])
    plt.close(figure)

    order = sorted(range(len(per_letter)), key=lambda i: per_letter[i]["range_percentage_points"])
    figure, axis = plt.subplots(figsize=(8, 8.5), dpi=150)
    for y, i in enumerate(order):
        row = values[i]
        axis.plot([row.min(), row.max()], [y, y], color="#AAB7C4", linewidth=2, zorder=1)
        for j, value in enumerate(row):
            axis.scatter(value, y, color=_color(per_set[j]["kind"]), s=22, zorder=2)
    axis.set_yticks(range(len(order)), [f"{letters[i]}  ({per_letter[i]['range_percentage_points']:.1f} pp)" for i in order], fontsize=7.5)
    axis.set_xlabel("Accuracy (%)")
    axis.set_title("Spread of each letter's accuracy across reference sets (red: hand-picked set_0)", fontsize=9)
    axis.grid(axis="x", alpha=0.3)
    figure.tight_layout()
    paths["per_letter_range"] = directory / "per_letter_range.png"
    figure.savefig(paths["per_letter_range"])
    plt.close(figure)

    counts = np.array([[r["all_sets_correct"], r["reference_sensitive"], r["no_set_correct"]] for r in per_letter], dtype=float)
    fractions = counts / counts.sum(axis=1, keepdims=True)
    figure, axis = plt.subplots(figsize=(8, 7.5), dpi=150)
    left = np.zeros(len(letters))
    for k, (label, color) in enumerate((("correct in every set", "#2E8B57"), ("depends on reference", "#F0A30A"),
                                         ("wrong in every set", "#C0392B"))):
        axis.barh(range(len(letters)), 100*fractions[:, k], left=100*left, color=color, label=label)
        left += fractions[:, k]
    axis.set_yticks(range(len(letters)), letters, fontsize=8)
    axis.invert_yaxis()
    axis.set_xlabel("Share of the letter's paired targets (%)")
    axis.set_title("Is a target's outcome stable when only the reference changes?", fontsize=9)
    axis.legend(loc="lower center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=8)
    figure.tight_layout()
    paths["target_agreement"] = directory / "target_agreement.png"
    figure.savefig(paths["target_agreement"])
    plt.close(figure)
    return paths


def _pct(value):
    return f"{100*value:.2f}%"


def _p(value):
    return "<0.0001" if value < 1e-4 else f"{value:.4f}"


def write_report(result, figures, directory, reference_sheet=None):
    summary, per_set = result["summary"], result["per_set"]
    names, agreement = summary["sets"], summary["target_agreement"]
    random_spread, all_spread = summary["random_sets_only"], summary["all_sets"]
    q = summary["cochran_q"]
    story = [p("Reference-image robustness of generated-image accuracy", "ReportTitle"),
             p(f"The same {summary['attempted_target_count']} frozen test targets were generated once per reference set with "
               f"FoundHand ({summary['sampling_steps']} steps, CFG {summary['cfg_scale']}, diffusion seed {summary['generation_seed']}) "
               f"and classified by the same frozen ResNet18. Only the fixed reference image per letter changes between sets. "
               f"set_0 is the earlier run's hand-picked brighter references; the other sets are seeded random test images that "
               f"passed MediaPipe and MobileSAM screening. {summary['excluded_reference_identities']} identities that serve as a "
               f"reference in any set are left out everywhere, and only the {summary['compared_target_count']} targets generated "
               f"successfully in every set are compared, so every accuracy below is measured on identical original images.")]
    rows = [["Set", "References", "Accuracy", "95% CI", "Diff. vs set_0", "Generated / attempted"]]
    for row in per_set:
        diff = row.get("difference_vs_set_0_percentage_points")
        ci = row.get("difference_vs_set_0_ci95_percentage_points")
        rows.append([row["set"], "hand-picked" if row["kind"] == "existing_hand_picked_brighter" else "random, screened",
                     _pct(row["accuracy"]), f"{_pct(row['accuracy_ci95'][0])} - {_pct(row['accuracy_ci95'][1])}",
                     "-" if diff is None else f"{diff:+.2f} pp [{ci[0]:+.2f}, {ci[1]:+.2f}]",
                     f"{row['generation_success_count']} / {row['generation_attempted_count']} ({_pct(row['generation_success_rate'])})"])
    story += [heading("Headline"), table(rows, [60, 95, 70, 130, 150, 160])]
    lines = []
    if random_spread:
        lines.append(f"Across the {len(random_spread['sets'])} random sets, accuracy averaged {_pct(random_spread['mean_accuracy'])} "
                     f"(SD {100*random_spread['sd_accuracy']:.2f} pp; range {random_spread['range_percentage_points']:.2f} pp, "
                     f"bootstrap 95% CI of the range {random_spread['range_ci95_percentage_points'][0]:.2f} - "
                     f"{random_spread['range_ci95_percentage_points'][1]:.2f} pp).")
    lines.append(f"Including set_0, the range is {all_spread['range_percentage_points']:.2f} pp. Cochran's Q over all "
                 f"{len(names)} sets is {q['q']:.2f} (df {q['df']}, p = {_p(q['p_value'])}); it asks whether at least one set's "
                 "accuracy differs on the same targets.")
    lines.append(f"{agreement['all_sets_correct']} targets were correct with every reference, {agreement['no_set_correct']} were wrong "
                 f"with every reference, and {agreement['reference_sensitive']} ({_pct(agreement['reference_sensitive']/summary['compared_target_count'])}) "
                 f"changed outcome with the reference. {agreement['identical_prediction_in_all_sets']} targets received the same "
                 "predicted letter in every set.")
    if summary["letters_significant_after_holm"]:
        lines.append("Letters whose accuracy differs between sets after Holm correction (26 tests, alpha 0.05): "
                     + ", ".join(summary["letters_significant_after_holm"]) + ".")
    else:
        lines.append("No single letter's accuracy differs between sets after Holm correction across 26 letters (alpha 0.05).")
    if summary["generation_success_differs_count"]:
        lines.append(f"{summary['generation_success_differs_count']} targets were generated in some sets but not others; "
                     "they are excluded from the paired accuracy.")
    story += [p(" ".join(plain(line) for line in lines)), image(figures["accuracy_by_set"], WIDTH, 250)]
    story += [PageBreak(), heading("Per-letter accuracy"), image(figures["per_letter_accuracy"], WIDTH, 440)]
    story += [PageBreak(), heading("Per-letter spread"), image(figures["per_letter_range"], WIDTH, 440)]
    story += [PageBreak(), heading("Target-level stability"),
              p("Each target is the same original photo in every set. Orange marks targets whose classification depends on "
                "which reference conditioned FoundHand."), image(figures["target_agreement"], WIDTH, 410)]
    pair_rows = [["First", "Second", "Diff. (pp)", "Only first correct", "Only second correct", "Exact McNemar p", "Holm p"]]
    for row in result["pairwise"]:
        pair_rows.append([row["first"], row["second"], f"{row['difference_percentage_points']:+.2f}", row["only_first_correct"],
                          row["only_second_correct"], _p(row["p_value"]), _p(row["p_value_holm"])])
    story += [PageBreak(), heading("Pairwise comparisons"),
              p("Exact McNemar tests use only the discordant targets (correct in one set, wrong in the other). Holm correction "
                "covers all pairs."), table(pair_rows, [70, 70, 70, 110, 110, 110, 90])]
    letter_rows = [["Letter", "n"] + names + ["Range (pp)", "Sensitive", "Q p (Holm)"]]
    for row in result["per_letter"]:
        letter_rows.append([row["letter"], row["compared_count"]] + [f"{100*row['accuracy_by_set'][n]:.1f}" for n in names]
                           + [f"{row['range_percentage_points']:.1f}", row["reference_sensitive"], _p(row["cochran_q"]["p_value_holm"])])
    widths = [42, 36] + [min(62, (WIDTH - 280)/len(names))]*len(names) + [64, 60, 70]
    story += [PageBreak(), heading("Per-letter table"), table(letter_rows, widths, font_size=7.4, row_height=13)]
    if reference_sheet and Path(reference_sheet).is_file():
        story += [PageBreak(), heading("Reference images"),
                  p("White-background reference conditions that FoundHand received, one row per letter."),
                  image(reference_sheet, WIDTH, 440)]
    story += [PageBreak(), heading("What this can and cannot show"),
              p(plain("All sets share one diffusion seed, so the comparison isolates the reference image but does not measure how much "
                      "accuracy would move with a different seed and the same reference. set_0 was chosen by hand for brightness, so it "
                      "is not exchangeable with the random sets; the random-set spread is the better estimate of reference-to-reference "
                      "variation. Targets come from the same source dataset as the training images and do not represent new people. "
                      "Generated labels are inherited from the original photos and were not independently checked by a person. "
                      "Bootstrap intervals resample targets and treat the reference sets as fixed."))]
    return build(Path(directory) / "report.pdf", story, "Reference sweep", "Reference sweep")
