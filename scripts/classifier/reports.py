"""English PDF/PNG reports for frozen, generated and paired evaluations, plus the compact summary slides."""
import math
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw
from reportlab.lib import colors
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import PageBreak, Spacer, Table, TableStyle

from scripts.classifier.metrics import TRANSITIONS, compute_paired_metrics
from scripts.data.io_utils import file_sha256, read_json, write_json
from scripts.generated_test.manifest import asset
from scripts.report.image_report import pil_font
from scripts.report.pdf_utils import (COLUMN, WIDTH, append_records, build, heading, image, matrix_story, p, plain,
                                      slide_image, slide_paragraph, slide_table, slide_text, table)

GROUPS = {"correct_to_correct": "Original match -> generated match", "correct_to_incorrect": "Original match -> generated mismatch",
          "incorrect_to_correct": "Original mismatch -> generated match", "incorrect_to_incorrect": "Original mismatch -> generated mismatch"}


# ---------------------------------------------------------------- shared PDF pieces
def _scores(values):
    return " | ".join(f"{v['label']} {100*v['probability']:.2f}%" for v in values)


def _card(row, root=None, *, paired=False, width=180):
    title = p(f"<b>{plain(row['sample_id'])}</b> | Target: {row.get('true_label')}", "ReportCaption")
    if not paired:
        content = [[title], [image(Path(root)/row["path"], 144, 144)],
                   [p(f"Prediction: <b>{row['predicted_label']}</b> | {100*row['confidence']:.4f}% | " +
                      ("Match" if row["correct"] else "Mismatch"), "ReportCaption")],
                   [p(_scores(row["top3"]), "ReportCaption")]]
    else:
        frames = [[image(row[side+"_path"], 158, 158) for side in ("real", "generated")],
                  [p(f"{'Original' if side == 'real' else 'Generated'}: <b>{row[side+'_predicted_label']}</b> | {100*row[side+'_confidence']:.3f}%", "ReportCaption") for side in ("real", "generated")],
                  [p(_scores(row[side+"_top3"]), "ReportCaption") for side in ("real", "generated")]]
        pair = Table(frames, colWidths=[(width-10)/2]*2)
        pair.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                                  ("LEFTPADDING", (0, 0), (-1, -1), 2), ("RIGHTPADDING", (0, 0), (-1, -1), 2),
                                  ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
        content = [[title], [pair], [p(f"Target-class score change: {100*row['target_probability_delta']:+.3f} percentage points", "ReportCaption")]]
    card = Table(content, colWidths=[width])
    card.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CEDAE5")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"), ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    return card


def _pdf_gallery(story, title, rows, root=None, *, paired=False, note=""):
    story.extend([PageBreak(), heading(title)])
    if note:
        story.append(p(note))
    if not rows:
        story.append(p("No samples in this category. The zero count is retained in the summary."))
        return
    columns = 2 if paired else 4
    cell_width = WIDTH/columns
    cards = [_card(row, root, paired=paired, width=cell_width-10) for row in rows]
    grid = [cards[i:i+columns]+[""]*(columns-len(cards[i:i+columns])) for i in range(0, len(cards), columns)]
    result = Table(grid, colWidths=[cell_width]*columns, hAlign="LEFT")
    result.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10), ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 10)]))
    story.append(result)


# ---------------------------------------------------------------- single-set evaluation
def _preview_sheet(path, rows, root, title):
    cols, width, height = 4, 260, 282
    canvas = Image.new("RGB", (cols*width, 48+math.ceil(len(rows)/cols)*height), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 12), title, fill="black", font=pil_font(19))
    for i, row in enumerate(rows):
        x, y = (i % cols)*width, 48+(i//cols)*height
        with Image.open(Path(root) / row["path"]) as picture:
            canvas.paste(picture.convert("RGB").resize((200, 200), Image.Resampling.LANCZOS), (x+30, y))
        draw.text((x+6, y+204), f"{row['sample_id']} | true {row['true_label']}", fill="black", font=pil_font(13))
        draw.text((x+6, y+225), f"Pred {row['predicted_label']}: {100*row['confidence']:.5f}%",
                  fill="#126633" if row["correct"] else "#a82020", font=pil_font(14))
        text = " / ".join(f"{p['label']} {100*p['probability']:.3f}%" for p in row["top3"][1:])
        draw.text((x+6, y+247), text, fill="black", font=pil_font(12))
    canvas.save(path)


def write_evaluation_report(destination, metrics, predictions, dataset_root, options, *, context=None):
    """PNG previews plus report.pdf for an original-test or generated-image frozen evaluation."""
    destination, root = Path(destination), Path(dataset_root)
    context = context or {}
    generated = context.get("image_kind") == "Generated"
    image_name = "Generated" if generated else "Original"
    ranked = sorted(predictions, key=lambda row: row["confidence"])
    errors = [r for r in ranked if not r["correct"]]
    displayed_errors = sorted(errors, key=lambda r: r["confidence"], reverse=True) if generated else errors
    for filename, subset, title in (
            ("lowest_confidence_8.png", ranked[:8], f"{image_name} images: 8 lowest-confidence predictions"),
            ("errors_preview.png", displayed_errors[:options["max_error_previews"]],
             f"{image_name} prediction errors" + (" (highest confidence)" if generated else ""))):
        if subset:
            _preview_sheet(destination / filename, subset, root, title)
    return _write_evaluation_pdf(destination, metrics, ranked, displayed_errors, root, options, context, generated)


def _write_evaluation_pdf(destination, metrics, ranked, errors, root, options, context, generated):
    correct = sum(r["correct"] for r in ranked)
    if generated:
        planned = context.get("planned_target_count", len(ranked))
        title, kind = "Generated Image Classification", "Generated image evaluation"
        counts = [["Evaluated raw images", "Label matches", "Label mismatches", "Planned targets"],
                  [f"{len(ranked):,}", f"{correct:,}", f"{len(ranked)-correct:,}", f"{planned:,}"]]
        rates = [["Accuracy", "Macro-F1", "Weighted-F1", "Generation coverage"],
                 [f"{metrics['accuracy']:.6%}", f"{metrics['macro_f1']:.9f}", f"{metrics['weighted_f1']:.9f}", f"{len(ranked)/planned:.6%}"]]
        notes = ["All successful raw generated images are evaluated. Detection/generation failures remain in the planned-target denominator and in generation_failures.json; they are not counted as classified images.",
                 "Labels are inherited from the original target letters, without manual relabeling of generated poses. A mismatch may reflect a pose-generation deviation or a classifier judgment. Softmax scores are uncalibrated.",
                 "Full 256x256 RGB is resized to the checkpoint's 224x224 input and normalized using its saved settings. No cropping, masking, background replacement, brightness augmentation, retraining, or generation is performed during evaluation."]
        companions = "metrics.json, predictions.json, class_probabilities.npy, input_manifest.json, evaluation_summary.json, generation_failures.json"
        error_title, error_order = "Mismatch Cases - Highest Classifier Confidence", "highest confidence first"
    else:
        references = sum(r["is_reference"] for r in ranked)
        title, kind = "Original Test Image Classification", "Original image evaluation"
        counts = [["Evaluated images", "Label matches", "Label mismatches", "Reference images included"],
                  [f"{len(ranked):,}", f"{correct:,}", f"{len(ranked)-correct:,}", f"{references:,}"]]
        rates = [["Accuracy", "Macro-F1", "Weighted-F1", "Split"],
                 [f"{metrics['accuracy']:.6%}", f"{metrics['macro_f1']:.9f}", f"{metrics['weighted_f1']:.9f}", plain(context.get("evaluation_split", "test"))]]
        notes = ["The frozen best checkpoint and its saved preprocessing are used. Full 200x200 RGB photos, no segmentation or cropping; no training or generation.",
                 "Every image of the split is counted; reference flags are kept. Softmax scores are uncalibrated and are not a correctness guarantee."]
        companions = "metrics.json, predictions.json, class_probabilities.npy, evaluation_config.json, evaluation_summary.json"
        error_title, error_order = "Mismatch Cases - Lowest Classifier Confidence", "lowest confidence first"
    story = [p(title, "ReportTitle"), p("Frozen ResNet18 evaluation | English report"),
             p(f"Evaluation run: <b>{plain(destination.name)}</b> | Checkpoint epoch: {context.get('epoch', 'saved')} | Classes: A-Z"),
             heading("Summary"), table(counts, [WIDTH/4]*4, font_size=12, row_height=30), Spacer(1, 10),
             table(rates, [WIDTH/4]*4, font_size=11, row_height=30), Spacer(1, 10)]
    story += [p(note) for note in notes]
    story += [p(f"Checkpoint SHA256: <font face='Courier'>{plain(context.get('checkpoint_sha256', 'recorded in metrics.json'))}</font>", "ReportSmall"),
              p(f"Companion files: {companions}. The complete prediction table is included in the appendix.", "ReportSmall")]
    story += [PageBreak(), heading("Per-Class Precision, Recall and F1")]
    rows = [["Class", "Samples", "Precision", "Recall", "F1"]]
    for label in metrics["classes"]:
        values = metrics["classification_report"][label]
        rows.append([label, str(int(values["support"])), f"{values['precision']:.6f}", f"{values['recall']:.6f}", f"{values['f1-score']:.6f}"])
    story.append(table(rows, [70, 100, (WIDTH-170)/3, (WIDTH-170)/3, (WIDTH-170)/3], row_height=15))
    story += matrix_story("Confusion Matrix - Counts", metrics["confusion_matrix"], metrics["classes"])
    story += matrix_story("Confusion Matrix - Recall per Target Class", metrics["confusion_matrix_normalized_true"], metrics["classes"], normalized=True)
    _pdf_gallery(story, error_title, errors[:options["max_error_previews"]], root,
                 note=f"Showing up to {options['max_error_previews']} cases out of {len(errors):,} mismatches, {error_order}. Display selection does not filter the metrics.")
    _pdf_gallery(story, "Lowest-Confidence Predictions", ranked[:options["low_confidence_count"]], root)
    selected = []
    for label in metrics["classes"]:
        selected.extend([r for r in ranked if r["true_label"] == label][:options["preview_per_class"]])
    _pdf_gallery(story, "Examples by Target Class - Lowest Confidence First", selected, root)
    records = [["#", "Sample ID", "Target", "Pred.", "Confidence %", "Match"]]
    records += [[str(i), r["sample_id"], r["true_label"], r["predicted_label"], f"{100*r['confidence']:.6f}", "Yes" if r["correct"] else "No"] for i, r in enumerate(ranked, 1)]
    append_records(story, f"Appendix - All {len(ranked):,} Predictions", records,
        [24, 110, 35, 35, 87, COLUMN-291], "Sorted by classifier confidence, ascending. Match means agreement with the target label. All records are retained.")
    return build(destination/"report.pdf", story, title, kind)


# ---------------------------------------------------------------- paired comparison
def _rank(rows, group):
    return sorted(rows, key=lambda r: ((r["generated_confidence"] if group == "correct_to_correct" else -r["generated_confidence"]), r["sample_id"]))


def _plots(destination, stats, classes):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    figure = Figure(figsize=(5.5, 4.8), dpi=160)
    FigureCanvasAgg(figure)
    ax = figure.add_subplot(111)
    matrix = np.asarray(stats["transition_matrix"])
    ax.imshow(matrix, cmap="Blues", vmin=0)
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Correct", "Incorrect"], yticklabels=["Correct", "Incorrect"],
           xlabel="Generated prediction", ylabel="Original prediction", title="Same-target correctness transitions")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=19,
                    color="white" if matrix[i, j] > matrix.max()/2 else "black")
    figure.tight_layout()
    figure.savefig(destination / "transition_matrix.png")
    figure = Figure(figsize=(15, 5), dpi=150)
    FigureCanvasAgg(figure)
    ax = figure.add_subplot(111)
    x = np.arange(len(classes))
    ax.bar(x-0.18, [r["real_f1"] for r in stats["per_class"]], width=0.36, label="Original paired")
    ax.bar(x+0.18, [r["generated_f1"] for r in stats["per_class"]], width=0.36, label="Generated")
    ax.set(xticks=x, xticklabels=classes, ylim=(0, 1.05), ylabel="F1", title="Per-class F1 on exactly the same target identities")
    ax.legend()
    figure.tight_layout()
    figure.savefig(destination / "per_class_f1.png")


def _gallery(path, rows, title):
    width, row_height = 450, 300
    canvas = Image.new("RGB", (2*width, 48+max(1, math.ceil(len(rows)/2))*row_height), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 12), title, fill="black", font=pil_font(17))
    if not rows:
        draw.text((20, 90), "No displayed pairs in this category.", fill="#555555", font=pil_font(17))
    for i, row in enumerate(rows):
        x, y = (i % 2)*width, 48+(i//2)*row_height
        draw.text((x+8, y), f"{row['sample_id']} | target {row['true_label']}", fill="black", font=pil_font(15))
        for side, prefix in enumerate(("real", "generated")):
            left = x+8+side*220
            with Image.open(row[prefix+"_path"]) as picture:
                canvas.paste(picture.convert("RGB").resize((200, 200), Image.Resampling.LANCZOS), (left, y+27))
            color = "#126633" if row[prefix+"_correct"] else "#a82020"
            text = f"{'Original' if prefix == 'real' else 'Generated'}: {row[prefix+'_predicted_label']} {100*row[prefix+'_confidence']:.3f}%"
            draw.text((left, y+230), text, fill=color, font=pil_font(13))
            top = " | ".join(f"{p['label']} {100*p['probability']:.2f}" for p in row[prefix+"_top3"])
            draw.text((left, y+251), top, fill="black", font=pil_font(11))
        draw.text((x+8, y+273), f"Target-score change: {100*row['target_probability_delta']:+.3f} pp", fill="#555555", font=pil_font(12))
    canvas.save(path)


def select_paired_cases(pairs, classes, options):
    groups = {g: _rank([r for r in pairs if r["transition"] == g], g)[:options["cases_per_group"]] for g in TRANSITIONS}
    selected = {r["sample_id"]: r for rows in groups.values() for r in rows}
    per_class_cases = []
    for label in classes:
        subset = [r for r in pairs if r["true_label"] == label]
        subset.sort(key=lambda r: (r["generated_correct"], -r["generated_confidence"] if not r["generated_correct"] else r["generated_confidence"], r["sample_id"]))
        per_class_cases += subset[:options["preview_per_class"]]
    selected.update({r["sample_id"]: r for r in per_class_cases})
    return groups, per_class_cases, selected


def write_paired_report(destination, bundle, stats, result, options):
    destination = Path(destination)
    pairs, classes = bundle["pairs"], bundle["source"]["original_manifest"]["classes"]
    groups, per_class_cases, selected = select_paired_cases(pairs, classes, options)
    for group in TRANSITIONS:
        _gallery(destination / (group+".png"), groups[group],
                 group + f" | showing {len(groups[group])} / {stats['transition_counts'][group]}")
    _plots(destination, stats, classes)
    _write_paired_pdf(destination, bundle, stats, result, groups, per_class_cases)
    return {"displayed_pair_count": len(selected), "displayed_case_ids": sorted(selected)}


def _write_paired_pdf(destination, bundle, stats, result, groups, per_class_cases):
    pairs = bundle["pairs"]
    classes = bundle["source"]["original_manifest"]["classes"]
    story = [p("Original vs Generated Images", "ReportTitle"), p("Same-Identity Paired Comparison | English report"),
             p(f"Comparison run: <b>{plain(destination.name)}</b> | Paired targets: <b>{len(pairs):,}</b>"), heading("Summary")]
    rows = [["Dataset", "Samples", "Accuracy", "Macro-F1", "Weighted-F1"]]
    for name, values in (("Real_all (context only)", bundle["real_evaluation"]["metrics"]), ("Real_paired", stats["real_paired"]), ("Generated", stats["generated"])):
        rows.append([name, str(values["sample_count"]), f"{values['accuracy']:.6%}", f"{values['macro_f1']:.9f}", f"{values['weighted_f1']:.9f}"])
    story += [table(rows, [WIDTH*.28, WIDTH*.12, WIDTH*.2, WIDTH*.2, WIDTH*.2], row_height=25), Spacer(1, 10),
        p(f"Generated minus Real_paired: Accuracy <b>{stats['accuracy_delta_percentage_points']:+.6f} percentage points</b>; Macro-F1 {stats['deltas']['macro_f1']:+.9f}; Weighted-F1 {stats['deltas']['weighted_f1']:+.9f}."),
        p("The two comparison groups contain exactly the same target identities. Real_all is background context and is not substituted for Real_paired when calculating differences. Saved predictions are reused; no model inference, training, segmentation, or image generation is repeated."),
        p(f"Generation coverage: {result['generation_coverage']:.6%}. Generated-and-label-matched fraction of planned targets: {result['end_to_end_correct_fraction']:.6%}. Unproduced targets retained separately: {result['generation_failed_count']:,}."),
        p("Generated labels are inherited from targets and have not been manually relabeled. Differences may arise from generated-pose changes or classifier judgments; these statistics alone do not establish causality. Softmax scores are uncalibrated."),
        p(f"Checkpoint SHA256: <font face='Courier'>{plain(result['checkpoint_sha256'])}</font>", "ReportSmall"),
        p("Companion files: paired_predictions.json, per_class_comparison.json, comparison_manifest.json, comparison_summary.json, generation_failures.json. Every paired record is included in the appendix.", "ReportSmall")]
    story += [PageBreak(), heading("Four Correctness Transitions"), table([["Original prediction", "Generated match", "Generated mismatch"],
        ["Original match", str(stats["transition_counts"]["correct_to_correct"]), str(stats["transition_counts"]["correct_to_incorrect"])],
        ["Original mismatch", str(stats["transition_counts"]["incorrect_to_correct"]), str(stats["transition_counts"]["incorrect_to_incorrect"])]], [WIDTH/3]*3, row_height=30, font_size=12), Spacer(1, 15),
        p(f"Original-evaluation reference flags retained as current targets: {result.get('paired_original_reference_count', 0)}. Historical flags do not remove identities from the current target set."),
        image(destination/"transition_matrix.png", max_width=420, max_height=300)]
    story += [PageBreak(), heading("Per-Class F1 on the Same Target Identities"), image(destination/"per_class_f1.png", max_height=390)]
    story += [PageBreak(), heading("Per-Class Metrics and Differences")]
    rows = [["Class", "N", "Plan", "Real P", "Real R", "Real F1", "Gen P", "Gen R", "Gen F1", "F1 delta", "Lost", "Gained"]]
    for r in stats["per_class"]:
        rows.append([r["class_label"], str(r["paired_count"]), str(r["planned_target_count"])] + [f"{r[k]:.4f}" for k in ("real_precision", "real_recall", "real_f1", "generated_precision", "generated_recall", "generated_f1")] + [f"{r['f1_delta']:+.4f}", str(r["correct_to_incorrect"]), str(r["incorrect_to_correct"])])
    story += [table(rows, [WIDTH/12]*12, font_size=7.8, row_height=15), p("P: precision; R: recall; N: paired support; Plan: original targets. Lost: original match to generated mismatch; Gained: original mismatch to generated match.", "ReportSmall")]
    for label, title in (("real_paired", "Original Paired"), ("generated", "Generated")):
        for key, suffix, norm in (("confusion_matrix", "Counts", False), ("confusion_matrix_normalized_true", "Recall per Target Class", True)):
            story += matrix_story(f"{title} Confusion Matrix - {suffix}", stats[label][key], classes, normalized=norm)
    for group, rows in groups.items():
        _pdf_gallery(story, GROUPS[group], rows, paired=True, note=f"Showing {len(rows)} of {stats['transition_counts'][group]:,} pairs in this category. All pairs remain in the metrics.")
    _pdf_gallery(story, "Paired Examples by Target Class", per_class_cases, paired=True,
                 note="Mismatch cases are prioritized within each class. Display selection does not alter the comparison set.")
    names = {"correct_to_correct": "CC", "correct_to_incorrect": "CI", "incorrect_to_correct": "IC", "incorrect_to_incorrect": "II"}
    rows = [["#", "Sample ID", "Target", "Real", "Gen", "Real %", "Gen %", "Outcome"]]
    rows += [[str(i), r["sample_id"], r["true_label"], r["real_predicted_label"], r["generated_predicted_label"], f"{100*r['real_confidence']:.4f}", f"{100*r['generated_confidence']:.4f}", names[r["transition"]]] for i, r in enumerate(pairs, 1)]
    append_records(story, f"Appendix - All {len(pairs):,} Paired Predictions", rows,
        [23, 93, 27, 27, 27, 57, 57, COLUMN-311], "Outcome: CC = both match; CI = original only; IC = generated only; II = neither matches. Percentages are classifier confidence, not calibrated correctness probabilities.")
    return build(destination/"report.pdf", story, "Original and Generated Hand Images - Paired Comparison", "Paired evaluation")


# ---------------------------------------------------------------- compact 16:9 summary slides
SLIDE = (1280, 720)
S_NAVY = colors.HexColor("#17344E")
S_TEAL = colors.HexColor("#087F8C")
S_PALE = colors.HexColor("#EEF4F8")
S_INK = colors.HexColor("#263849")


def _s_text(canvas, x, y, value, size=16, *, bold=False, color=S_INK, align="left"):
    slide_text(canvas, x, y, value, size, bold=bold, color=color, align=align)


def _s_table(canvas, rows, widths, top, row_height, size=14):
    slide_table(canvas, rows, widths, top, row_height, size, header=S_NAVY, ink=S_INK, pale=S_PALE,
                center_columns=True, left_padding=12)


def select_examples(pairs, classes, seed, count=10):
    """Reproducible distinct successful targets per class, independent of scores."""
    rng = random.Random(seed)
    selected = []
    for label in classes:
        candidates = sorted((r for r in pairs if r["true_label"] == label), key=lambda r: r["sample_id"])
        if len(candidates) < count:
            raise ValueError(f"Class {label} has {len(candidates)} successful pairs; {count} distinct examples are required.")
        selected.extend(rng.sample(candidates, count))
    return selected


def _start(canvas, title, subtitle, page, total):
    key = "slide_"+str(page)
    canvas.bookmarkPage(key)
    canvas.addOutlineEntry(title, key, 0, False)
    _s_text(canvas, 48, 678, "A-Z HAND GESTURE CLASSIFICATION", 12, bold=True, color=S_TEAL)
    _s_text(canvas, 1232, 678, "ORIGINAL vs GENERATED", 12, align="right", color=S_TEAL)
    _s_text(canvas, 48, 625, title, 30, bold=True, color=S_NAVY)
    _s_text(canvas, 48, 594, subtitle, 14)
    canvas.setStrokeColor(colors.HexColor("#D3DFE7"))
    canvas.line(48, 578, 1232, 578)
    _s_text(canvas, 48, 27, "Frozen ResNet18 | Same target identities | Saved evaluation results", 11, color=colors.HexColor("#586B7C"))
    _s_text(canvas, 1232, 27, f"{page} / {total}", 11, align="right")


def _overview(canvas, real, generated, summary, total):
    _start(canvas, "Original vs Generated Hand Gestures",
           f"Frozen ImageNet-initialized ResNet18 | 26 classes | {real['sample_count']:,} matched target identities", 1, total)
    rows = [["Metric", "Original (paired)", "Generated", "Generated - Original"]]
    rows.append(["Accuracy", f"{real['accuracy']:.2%}", f"{generated['accuracy']:.2%}",
                 f"{100*(generated['accuracy']-real['accuracy']):+.2f} pp"])
    for average, label in (("macro avg", "Macro"), ("weighted avg", "Weighted")):
        for key, name in (("precision", "precision"), ("recall", "recall"), ("f1-score", "F1-score")):
            a = real["classification_report"][average][key]
            b = generated["classification_report"][average][key]
            rows.append([f"{label} {name}", f"{a:.4f}", f"{b:.4f}", f"{b-a:+.4f}"])
    rows.append(["Support (images)", f"{real['sample_count']:,}", f"{generated['sample_count']:,}", "Same identities"])
    _s_table(canvas, rows, [360, 250, 250, 324], 554, 34, size=16)
    slide_paragraph(canvas,
        f"<b>Protocol.</b> 2,000 images/class; 70% train, 15% validation, 15% test. "
        "The checkpoint was selected on validation and then frozen. The full original test baseline "
        f"has {summary['real_all_count']:,} images; headline differences above use only the paired subset.",
        48, 227, 1184, 14, color=S_INK)
    slide_paragraph(canvas,
        f"<b>Generation coverage.</b> {summary['paired_count']:,} / {summary['planned_target_count']:,} targets "
        f"({summary['generation_coverage']:.2%}); {summary['generation_failed_count']:,} unproduced targets "
        "are excluded from classification support and retained in the failure records.", 48, 166, 1184, 14, color=S_INK)
    slide_paragraph(canvas,
        "<b>Interpretation.</b> Generated labels are inherited from targets; prediction mismatches can reflect "
        "generation changes or classifier errors. This within-dataset split does not establish performance on unseen signers.",
        48, 105, 1184, 14, color=S_INK)
    canvas.showPage()


def _per_class_slide(canvas, real, generated, classes, total):
    _start(canvas, "Per-Class Precision, Recall, F1 and Support",
           "Original and generated use exactly the same targets; support is identical for each pair of columns.", 2, total)
    rows = [["Class", "Support", "Original P", "Original R", "Original F1", "Generated P", "Generated R", "Generated F1"]]
    for label in classes:
        a, b = real["classification_report"][label], generated["classification_report"][label]
        rows.append([label, str(int(a["support"]))]+[f"{r[k]:.4f}" for r in (a, b) for k in ("precision", "recall", "f1-score")])
    _s_table(canvas, rows, [64, 100]+[170]*6, 563, 18.5, size=12)
    _s_text(canvas, 48, 49, "P = precision; R = recall. Macro averages weight classes equally; weighted averages use class support.", 12)
    canvas.showPage()


def _matrix(canvas, metrics, classes, x, top, maximum, *, normalized):
    values = np.asarray(metrics["confusion_matrix_normalized_true" if normalized else "confusion_matrix"])
    cell = 17
    _s_text(canvas, x+27*cell/2, top+18, "Predicted class", 12, align="center")
    canvas.saveState()
    canvas.translate(x-19, top-27*cell/2)
    canvas.rotate(90)
    _s_text(canvas, 0, 0, "True / target class", 12, align="center")
    canvas.restoreState()
    for row in range(27):
        for col in range(27):
            left, bottom = x+col*cell, top-(row+1)*cell
            if row == 0 or col == 0:
                canvas.setFillColor(S_NAVY if row == 0 else S_PALE)
                canvas.rect(left, bottom, cell, cell, fill=1, stroke=0)
                if row or col:
                    _s_text(canvas, left+cell/2, bottom+5, classes[(col if row == 0 else row)-1],
                            9, bold=True, color=colors.white if row == 0 else S_INK, align="center")
                continue
            value = float(values[row-1, col-1])
            strength = value/maximum if maximum else 0
            canvas.setFillColor(colors.Color(1-.90*strength, 1-.76*strength, 1-.58*strength))
            canvas.rect(left, bottom, cell, cell, fill=1, stroke=0)
            if value:
                _s_text(canvas, left+cell/2, bottom+5.2, f"{value:.2f}" if normalized else str(int(value)),
                        7.2 if normalized else 8.4, color=colors.white if strength > .58 else S_INK, align="center")


def _confusion(canvas, real, generated, classes, total, *, normalized):
    page = 4 if normalized else 3
    title = "Confusion Matrices - Row-Normalized" if normalized else "Confusion Matrices - Sample Counts"
    _start(canvas, title, "Left: original paired images. Right: raw generated images. Rows are target labels; columns are predictions.", page, total)
    maximum = 1 if normalized else max(np.asarray(real["confusion_matrix"]).max(), np.asarray(generated["confusion_matrix"]).max())
    for x, label, values in ((112, "Original (paired)", real), (718, "Generated", generated)):
        _s_text(canvas, x+229.5, 554, label, 20, bold=True, color=S_NAVY, align="center")
        _matrix(canvas, values, classes, x, 520, maximum, normalized=normalized)
    _s_text(canvas, 48, 49,
            "Fractions within each true class (0-1); two decimals. Blank cells = 0. Same color scale in both panels."
            if normalized else "Cell values are image counts. Blank cells = 0. Same color scale in both panels.", 12)
    canvas.showPage()


def _examples(canvas, examples, start_page, total, per_slide, seed):
    for index in range(0, len(examples), per_slide):
        group = examples[index:index+per_slide]
        letter = group[0]["true_label"]
        if len(group) != per_slide or any(sample["true_label"] != letter for sample in group):
            raise ValueError("Each comparison slide must contain ten distinct targets from one letter.")
        _start(canvas, f"Letter {letter} - Ten Generated Gesture Examples",
               f"Ten random successful {letter} targets (fixed seed {seed}); selected without using classifier scores.",
               start_page+index//per_slide, total)
        step = 107
        left = 154+(per_slide-len(group))*step/2
        for row_y, label in ((470, "Truth"), (320, "Generated"), (170, "Truth +")):
            _s_text(canvas, 48, row_y, label, 14, bold=True)
        _s_text(canvas, 48, 151, "keypoints", 14, bold=True)
        for i, sample in enumerate(group):
            x = left+i*step
            _s_text(canvas, x+50, 549, f"{i+1:02d}", 19, bold=True, color=S_NAVY, align="center")
            _s_text(canvas, x+50, 533, Path(sample["sample_id"]).name, 10, align="center")
            for key, bottom in (("truth_image", 424), ("generated_path", 274), ("keypoints_image", 124)):
                with Image.open(sample[key]) as source:
                    thumbnail = source.convert("RGB").resize((100, 100), Image.Resampling.LANCZOS)
                slide_image(canvas, thumbnail, x, bottom, 100, 100, border=colors.HexColor("#CCD9E3"))
            for side, bottom in (("real", 408), ("generated", 258)):
                _s_text(canvas, x+50, bottom, f"Pred {sample[side+'_predicted_label']} | {sample[side+'_confidence']:.1%}", 9, align="center")
        _s_text(canvas, 48, 75, "Truth retains its original background. Generated images are raw model RGB output; no output mask is applied.", 12)
        _s_text(canvas, 48, 55, "Bottom row reuses saved MediaPipe keypoints. Scores are uncalibrated classifier confidence; examples do not change metrics.", 12)
        canvas.showPage()


def write_summary_pdf(destination, real, generated, summary, examples, seed=9060, per_slide=10):
    """Render four metric pages and one 16:9 slide per class with ten examples."""
    if per_slide != 10 or len(examples) != len(real["classes"])*per_slide:
        raise ValueError("Expected ten examples per class and ten comparison columns per slide.")
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.pdf")
    total = 4+len(real["classes"])
    canvas = Canvas(str(temp), pagesize=SLIDE, pageCompression=1, lang="en-US")
    canvas.setTitle("Original vs Generated A-Z Hand Gestures - Research Summary")
    canvas.setAuthor("hand_test")
    _overview(canvas, real, generated, summary, total)
    _per_class_slide(canvas, real, generated, real["classes"], total)
    _confusion(canvas, real, generated, real["classes"], total, normalized=False)
    _confusion(canvas, real, generated, real["classes"], total, normalized=True)
    _examples(canvas, examples, 5, total, per_slide, seed)
    canvas.save()
    temp.replace(path)
    return path


def run_summary_report(paired_dir, output_path, *, seed=9060, per_slide=10):
    """Validate saved paired metrics and selected assets, then write a standalone report."""
    root = Path(paired_dir).resolve()
    manifest = read_json(root/"comparison_manifest.json")
    generation_root = Path(manifest["generation_run"])
    paths = [root/name for name in ("comparison_manifest.json", "comparison_summary.json", "paired_predictions.json",
                                    "real_paired/metrics.json", "generated/metrics.json")]
    paths += [generation_root/"generation_manifest.json", generation_root/"asset_locations.json"]
    protected = {str(p): file_sha256(p) for p in paths if p.is_file()}
    summary = read_json(root/"comparison_summary.json")
    pairs = read_json(root/"paired_predictions.json")
    state = read_json(generation_root/"generation_manifest.json")
    real = read_json(root/"real_paired/metrics.json")
    generated = read_json(root/"generated/metrics.json")
    classes = real["classes"]
    if classes != list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") or generated["classes"] != classes:
        raise ValueError("Expected matching A-Z class mappings.")
    targets = {r["sample_id"]: r for r in state["targets"] if r["status"] == "success"}
    if summary["paired_count"] != len(pairs) or {r["sample_id"] for r in pairs} != set(targets):
        raise ValueError("Paired results do not cover the complete successful target set.")
    if summary["checkpoint_sha256"] != manifest["checkpoint_sha256"] or summary["role_fingerprint"] != state["reference_selection"]["role_fingerprint"]:
        raise ValueError("Saved model or generation roles differ.")
    stats = compute_paired_metrics(pairs, classes, state)
    for actual, expected, name in ((real, stats["real_paired"], "Real_paired"), (generated, stats["generated"], "Generated")):
        if actual != expected or any(actual[k] != summary["metrics"][name][k] for k in ("accuracy", "macro_f1", "weighted_f1", "sample_count")):
            raise ValueError("Saved metrics disagree with the full paired predictions.")
    examples = []
    for row in select_examples(pairs, classes, seed, per_slide):
        target = targets[row["sample_id"]]
        values = dict(row)
        for dest, source_key in (("truth_image", "ground_truth_image"), ("keypoints_image", "keypoints_preview")):
            source = asset(generation_root, target["assets"][source_key])
            digest = file_sha256(source)
            if digest != target["asset_hashes"][source_key]:
                raise ValueError(f"Saved comparison image changed: {row['sample_id']}")
            protected[str(source)] = digest
            values[dest] = str(source)
        for side in ("real", "generated"):
            source = Path(row[side+"_path"])
            digest = file_sha256(source)
            if digest != row[side+"_sha256"]:
                raise ValueError(f"Saved raw image changed: {row['sample_id']}")
            protected[str(source)] = digest
        if row["generated_sha256"] != target["generated_sha256"] or row["true_label"] != target["class_label"]:
            raise ValueError("Comparison image identity differs from the generation target.")
        examples.append(values)
    output_path = Path(output_path).resolve()
    if output_path.exists():
        raise FileExistsError(f"Preserve the existing report before replacing it: {output_path}")
    result = write_summary_pdf(output_path, real, generated, summary, examples, seed, per_slide)
    for path, digest in protected.items():
        if file_sha256(path) != digest:
            raise RuntimeError(f"Source data changed during report writing: {path}")
    receipt = {"pdf": str(result), "pdf_sha256": file_sha256(result), "language": "en", "page_size": list(SLIDE),
               "page_count": 4+len(classes), "paired_count": len(pairs),
               "examples_per_class": per_slide, "examples_per_slide": per_slide, "example_seed": seed,
               "example_selection": "ten distinct random successful targets per class, independent of scores",
               "example_ids": [r["sample_id"] for r in examples],
               "example_images": [{k: r[k] for k in ("sample_id", "truth_image", "generated_path", "keypoints_image")} for r in examples],
               "source_hashes": protected, "source_artifacts_unchanged": True, "training_performed": False,
               "inference_performed": False, "appendix_included": False}
    write_json(result.with_suffix(".json"), receipt)
    print(f"Summary slides: {result} ({receipt['page_count']} pages, {len(examples)} A-Z comparisons)", flush=True)
    return receipt
