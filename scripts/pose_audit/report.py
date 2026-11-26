"""Fourteen-page English slide PDF from saved pose artifacts, and the error/nearest-correct pair gallery."""

from collections import defaultdict
from pathlib import Path
import random
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image as PILImage, ImageDraw
from reportlab.lib import colors
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas

from scripts.data.io_utils import file_sha256, read_json, timestamp, write_json
from scripts.report.image_report import pil_font
from scripts.report.pdf_utils import slide_paragraph, slide_table, slide_text


PAGE = (1280, 720)
NAVY = colors.HexColor("#17344E")
TEAL = colors.HexColor("#087F8C")
INK = colors.HexColor("#263849")
MUTED = colors.HexColor("#617282")
PALE = colors.HexColor("#EDF4F7")
RULE = colors.HexColor("#D7E2E9")
TOTAL_PAGES = 14


def _text(canvas, x, y, value, size=15, *, bold=False, color=INK, align="left"):
    slide_text(canvas, x, y, value, size, bold=bold, color=color, align=align)


def _para(canvas, value, x, top, width, size=15, *, color=INK):
    return slide_paragraph(canvas, value, x, top, width, size, color=color, leading=1.34)


def _start(canvas, number, title, subtitle):
    key = f"page_{number}"
    canvas.bookmarkPage(key)
    canvas.addOutlineEntry(title, key, 0, False)
    _text(canvas, 48, 680, "HAND POSE DISTANCE AUDIT", 12, bold=True, color=TEAL)
    _text(canvas, 1232, 680, "FROZEN A-Z CLASSIFIER", 12, color=TEAL, align="right")
    _text(canvas, 48, 630, title, 30, bold=True, color=NAVY)
    _text(canvas, 48, 598, subtitle, 13, color=MUTED)
    canvas.setStrokeColor(RULE)
    canvas.line(48, 580, 1232, 580)
    canvas.line(48, 48, 1232, 48)
    _text(canvas, 48, 26, "Saved MediaPipe 2D landmarks | No retraining or regeneration", 10, color=MUTED)
    _text(canvas, 1232, 26, f"{number} / {TOTAL_PAGES}", 10, color=MUTED, align="right")


def _table(canvas, rows, widths, top, row_height=37, size=13):
    return slide_table(canvas, rows, widths, top, row_height, size, header=NAVY, ink=INK, pale=PALE, header_rule=True)


def _card(canvas, x, y, width, value, label):
    canvas.setFillColor(PALE)
    canvas.roundRect(x, y, width, 100, 10, stroke=0, fill=1)
    _text(canvas, x + 18, y + 53, value, 30, bold=True, color=NAVY)
    _text(canvas, x + 18, y + 22, label, 13, color=MUTED)


def _bar(canvas, x, y, width, value, label, *, color=TEAL):
    _text(canvas, x, y + 30, label, 14)
    canvas.setFillColor(PALE)
    canvas.roundRect(x, y, width, 16, 5, stroke=0, fill=1)
    if value is not None:
        canvas.setFillColor(color)
        canvas.roundRect(x, y, max(1, width * float(value)), 16, 5, stroke=0, fill=1)
        _text(canvas, x + width + 14, y + 1, f"{value:.3f}", 14, bold=True)
    else:
        _text(canvas, x + width + 14, y + 1, "n/a", 14, bold=True)


def _image(canvas, path, x, top, box_width, box_height):
    with PILImage.open(path) as source:
        width, height = source.size
    scale = min(box_width / width, box_height / height)
    draw_w, draw_h = width * scale, height * scale
    left = x + (box_width - draw_w) / 2
    bottom = top - box_height + (box_height - draw_h) / 2
    canvas.setFillColor(colors.white)
    canvas.rect(x, top - box_height, box_width, box_height, stroke=0, fill=1)
    canvas.drawImage(ImageReader(str(path)), left, bottom, draw_w, draw_h, mask="auto")
    canvas.setStrokeColor(RULE)
    canvas.rect(x, top - box_height, box_width, box_height, stroke=1, fill=0)


def _cover(canvas, summary, provenance):
    _start(canvas, 1, "Why do some generated hands fail classification?",
           "Pose-distance and leave-nearby-out KNN analysis on completed A-Z outputs")
    counts = summary["counts"]
    for x, value, label in ((48, f"{counts['total_paired']:,}", "paired generated images"),
                             (350, f"{counts['total_errors']:,}", "classifier mismatches"),
                             (652, f"{counts['aligned']:,}", "aligned single-hand poses"),
                             (954, f"{counts['scored']:,}", "KNN-scored poses")):
        _card(canvas, x, 436, 278, value, label)
    _para(canvas, "<b>Question.</b> Are wrong predictions associated with input hand poses that are far from "
          "correctly classified poses of the same target letter?", 48, 407, 1120, 20)
    _para(canvas, "<b>Finding.</b> Distance has useful but uneven association. The right-hand, per-letter "
          f"macro ROC-AUC is <b>{summary['right_hand_macro_distance_auc']:.3f}</b> for distance to correct "
          f"poses and <b>{summary['right_hand_macro_knn_auc']:.3f}</b> for 5-neighbor error risk. "
          "D->O separates more strongly than T->A or V->W.", 48, 319, 1120, 18)
    _para(canvas, "<b>Boundary.</b> A pose-distance association cannot by itself prove a MediaPipe error or "
          "exclude FoundHand and classifier-domain effects. Generated images have inherited target labels, "
          "not independent human labels.", 48, 203, 1120, 16)
    _text(canvas, 48, 73, "Evaluation source: frozen paired comparison; no model was loaded for this experiment.", 12, color=MUTED)
    canvas.showPage()


def _cohort(canvas, summary):
    _start(canvas, 2, "Cohort and denominators", "Keep detection failures, multi-hand inputs and insufficient neighborhoods distinct")
    c = summary["counts"]
    rows = [["Stage", "Count", "Treatment"],
            ["Planned generation targets", f"{c['planned_targets']:,}", "One fixed reference per letter is excluded"],
            ["MediaPipe detection failures", f"{c['generation_failures']:,}", "No generated image; outside classifier denominator"],
            ["Successfully generated / paired", f"{c['total_paired']:,}", "Original and raw generated images matched by ID"],
            ["Multi-hand inputs", str(c["multi_hand_excluded"]), "Listed separately; single-hand alignment not applied"],
            ["Degenerate anchor geometry", str(c["alignment_excluded"]), "Listed separately; no forced normalization"],
            ["Aligned single-hand poses", f"{c['aligned']:,}", "Eligible for within-letter/side comparison"],
            ["KNN scored", f"{c['scored']:,}", "At least 5 independent peers and 5 correct peers"],
            ["Aligned but unscored", str(c["unscored"]), "Mostly small same-side pools after nearby exclusion"]]
    _table(canvas, rows, [380, 120, 684], 553, 42, 14)
    _para(canvas, f"Frozen paired accuracy: original <b>{c['original_accuracy']:.2%}</b>; generated "
          f"<b>{c['generated_accuracy']:.2%}</b>. KNN scores only the eligible subset; its coverage does not "
          "change the original 5,711-image result.", 48, 155, 1184, 16)
    canvas.showPage()


def _alignment(canvas, summary, scores):
    _start(canvas, 3, "Geometry: three anchors, all 21 points", "The wrist, thumb MCP and pinky MCP define coordinates; every finger remains in the feature")
    cx, cy = 360, 350
    for x, y, label in ((cx, cy - 150, "0  wrist"), (cx - 150, cy + 90, "2  thumb MCP"),
                        (cx + 150, cy + 90, "17  pinky MCP")):
        canvas.setFillColor(TEAL)
        canvas.circle(x, y, 9, stroke=0, fill=1)
        _text(canvas, x, y + 18, label, 14, bold=True, align="center")
    canvas.setStrokeColor(TEAL)
    canvas.setLineWidth(3)
    canvas.line(cx, cy - 150, cx - 150, cy + 90)
    canvas.line(cx, cy - 150, cx + 150, cy + 90)
    canvas.line(cx - 150, cy + 90, cx + 150, cy + 90)
    _para(canvas, "<b>1. Translation:</b> subtract wrist position from each landmark.<br/>"
          "<b>2. Rotation:</b> point the wrist-to-thumb/pinky midpoint axis upward.<br/>"
          "<b>3. Reflection:</b> put the thumb on one consistent side.<br/>"
          "<b>4. Scale:</b> divide by thumb-to-pinky MCP span.<br/>"
          "<b>5. Feature:</b> flatten all remaining 20 x/y landmark pairs.", 680, 529, 520, 18)
    _para(canvas, "The same three anchors can themselves be wrong. Six single-hand images had degenerate "
          "anchor geometry and were excluded explicitly. The anchor operation does not certify that any "
          "finger was localized correctly.", 680, 295, 520, 15)
    _text(canvas, 48, 85, "MediaPipe 42-slot storage: one active 21-point hand; the empty slot is verified as zero.", 14)
    canvas.showPage()


def _method(canvas, summary):
    _start(canvas, 4, "Distance and KNN protocol", "All comparisons stay within the same dataset letter and MediaPipe handedness")
    blocks = [
        ("Cosine distance", "1 - cosine similarity between aligned 40-dimensional pose vectors. "
         "A lower value means more similar 2D landmark geometry."),
        ("Distance to correct", "Mean distance to the five nearest correctly classified generated cases "
         "of the same letter and hand side."),
        ("5-neighbor error risk", "Fraction of incorrect classifier outcomes among five nearest eligible "
         "poses. The tested image is never one of its own neighbors."),
        ("Near-duplicate guard", "For each query, images with a numeric filename ID within +/-50 are "
         "excluded from its neighbor pool. This is a proxy for adjacent captures."),
        ("Sensitivity", "Repeat neighbor ranking with Euclidean distance on the same aligned points; "
         "inspect digit-level differences to the closest correct case."),
    ]
    y = 547
    for title, body in blocks:
        canvas.setFillColor(PALE)
        canvas.roundRect(48, y - 80, 1184, 76, 8, stroke=0, fill=1)
        _text(canvas, 67, y - 28, title, 17, bold=True, color=NAVY)
        _para(canvas, escape(body), 338, y - 19, 860, 14)
        y -= 93
    _para(canvas, "<b>Interpretation:</b> ROC-AUC 0.5 is chance ranking and 1.0 is perfect ranking. "
          "KNN here predicts an error outcome, not the A-Z gesture label; all scores are observational.",
          48, 89, 1184, 13)
    canvas.showPage()


def _aggregate(canvas, summary):
    _start(canvas, 5, "Overall held-out-neighbor signal", "Macro AUC averages letters with both outcomes in the right-hand cohort")
    _bar(canvas, 72, 490, 760, summary["right_hand_macro_distance_auc"],
         "Distance to five correct poses")
    _bar(canvas, 72, 390, 760, summary["right_hand_macro_knn_auc"],
         "5-neighbor error fraction")
    _bar(canvas, 72, 290, 760, 0.5, "Chance ranking", color=colors.HexColor("#A9BAC7"))
    _para(canvas, f"<b>Evaluated letters:</b> {summary['right_hand_auc_letter_count']} right-hand classes "
          "have both correct and incorrect outcomes and enough neighbors to compute AUC. "
          "These scores measure ranking, not the fraction of all errors caused by keypoint detection.",
          72, 237, 1090, 16)
    _para(canvas, f"<b>At least five errors per letter:</b> {summary['right_hand_min5_error_letter_count']} "
          f"letters; distance macro AUC {summary['right_hand_min5_error_macro_distance_auc']:.3f}, "
          f"KNN macro AUC {summary['right_hand_min5_error_macro_knn_auc']:.3f}. "
          "This sensitivity check reduces reliance on letters with one or two errors. "
          "Distance and KNN measure different relationships; no hyperparameter was tuned after this run.",
          72, 137, 1090, 14)
    canvas.showPage()


def _per_class(canvas, summary):
    _start(canvas, 6, "Per-letter results: right-hand inputs", "AUC compares wrong vs correct generated predictions within each target letter")
    index = {(r["letter"], r["handedness"]): r for r in summary["per_class"]}
    rows = [["Letter", "Images", "Errors", "Error rate", "Distance AUC", "KNN AUC", "Euclidean KNN AUC"]]
    for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        row = index.get((letter, "Right"))
        if row is None:
            rows.append([letter, "-", "-", "-", "-", "-", "-"])
            continue
        fmt = lambda v: "n/a" if v is None else f"{v:.3f}"
        rows.append([letter, str(row["n"]), str(row["errors"]), f"{row['error_rate']:.1%}",
                     fmt(row["distance_cosine_auc"]), fmt(row["knn_cosine_auc"]),
                     fmt(row["knn_euclidean_auc"])])
    _table(canvas, rows, [90, 120, 110, 160, 190, 170, 344], 557, 17.9, 12)
    _text(canvas, 48, 62, "n/a: a letter lacks both outcomes in its scorable subset; do not treat it as 0.5.", 11, color=MUTED)
    canvas.showPage()


def _transitions(canvas, summary):
    _start(canvas, 7, "Four major confusion directions", "A wrong predicted letter is not an independent human label for the generated hand")
    rows = [["Pair", "Errors", "Scored", "Error distance", "Correct distance", "Ratio", "Above matched P90"]]
    for item in summary["major_transitions"]:
        a, b = item["error_distance_median"], item["correct_control_distance_median"]
        rows.append([item["transition"], str(item["n"]), str(item["scored_n"]),
                     f"{a:.5f}" if a is not None else "n/a",
                     f"{b:.5f}" if b is not None else "n/a",
                     f"{a/b:.2f}x" if a is not None and b else "n/a",
                     f"{item['above_correct_side_p90_count']}/{item['compared_to_p90_count']}"])
    _table(canvas, rows, [128, 114, 108, 199, 206, 104, 325], 551, 58, 16)
    _para(canvas, "<b>Distance:</b> median mean cosine distance to five correctly classified examples "
          "of the same target letter and hand side. <b>Ratio:</b> error median / correct-control median. "
          "P90 is the 90th percentile of correct-control distance, computed separately by hand side.",
          48, 223, 1184, 16)
    _para(canvas, "Small matched-hand pools can leave some errors without five independent correct "
          "neighbors. The table keeps the full error count separate from the scored count.",
          48, 128, 1184, 15)
    canvas.showPage()


def _case(canvas, number, transition, scores):
    target, predicted = transition.split("->")
    group = [r for r in scores if r["true_label"] == target and r["predicted_label"] == predicted
             and not r["correct"] and r["score_status"] == "ok"]
    if not group:
        raise ValueError(f"No scored case for {transition}")
    median_distance = float(np.median([r["mean5_correct_cosine"] for r in group]))
    case = min(group, key=lambda r: abs(r["mean5_correct_cosine"] - median_distance))
    indexed = {r["sample_id"]: r for r in scores}
    neighbor = indexed[case["nearest_correct_sample_id"]]
    _start(canvas, number, f"Case study: {transition}",
           "A median-distance error and its nearest correctly classified pose; same target letter and hand side")
    for row_index, item in enumerate((case, neighbor)):
        top = 548 - row_index * 264
        _text(canvas, 48, top + 5,
              f"{'ERROR' if row_index == 0 else 'CORRECT NEIGHBOR'}: {item['sample_id']}  |  "
              f"classifier: {item['predicted_label']}  |  side: {item['handedness']}",
              15, bold=True, color=NAVY)
        for column, (title, path) in enumerate((("Original truth", item["real_path"]),
                                                 ("Saved landmarks", item["keypoints_preview"]),
                                                 ("Raw generated", item["generated_path"]))):
            left = 48 + column * 220
            _image(canvas, path, left, top - 22, 180, 180)
            _text(canvas, left + 90, top - 218, title, 11, color=MUTED, align="center")
    _text(canvas, 730, 502, "POSE COMPARISON", 17, bold=True, color=TEAL)
    _para(canvas,
          f"<b>Error pose:</b> {escape(case['sample_id'])}<br/>"
          f"<b>Correct neighbor:</b> {escape(neighbor['sample_id'])}<br/>"
          f"<b>Cosine distance:</b> {case['nearest_correct_cosine']:.5f}<br/>"
          f"<b>Mean of five correct:</b> {case['mean5_correct_cosine']:.5f}<br/>"
          f"<b>Five-neighbor error fraction:</b> {case['knn_error_fraction_cosine']:.2f}",
          730, 463, 460, 16)
    _para(canvas, "The pictures are diagnostic context. Similar pose points do not guarantee that "
          "FoundHand produced the same visible gesture; different poses do not prove a detection defect.",
          730, 284, 470, 14)
    canvas.showPage()


def _sensitivity(canvas, summary):
    _start(canvas, 12, "Digit-level and metric sensitivity", "Closest correct pose is defined by cosine distance after three-anchor alignment")
    _text(canvas, 48, 545, "Median landmark displacement to the nearest correct case", 18, bold=True, color=NAVY)
    fingers = ("thumb", "index", "middle", "ring", "pinky")
    colors_by_group = (TEAL, colors.HexColor("#BE6D39"), colors.HexColor("#5470AB"), colors.HexColor("#85599D"))
    for gi, item in enumerate(summary["major_transitions"]):
        y = 496 - gi * 86
        _text(canvas, 48, y, item["transition"], 16, bold=True)
        for fi, finger in enumerate(fingers):
            x = 190 + fi * 185
            val = item["finger_median"][finger] or 0
            _text(canvas, x, y + 17, finger.title(), 11, color=MUTED)
            canvas.setFillColor(PALE)
            canvas.roundRect(x, y - 6, 115, 13, 4, stroke=0, fill=1)
            canvas.setFillColor(colors_by_group[gi])
            canvas.roundRect(x, y - 6, min(115, 115 * val / 0.4), 13, 4, stroke=0, fill=1)
            _text(canvas, x + 123, y - 4, f"{val:.3f}", 10)
    _para(canvas, "Digit displacement is measured in normalized palm-span units against each error's "
          "nearest correct neighbor. It is not an independent landmark-accuracy ground truth. "
          "Right-hand Euclidean KNN AUCs are listed alongside cosine KNN AUCs on page 6; "
          "disagreement between metrics signals sensitivity to feature geometry.", 48, 150, 1184, 15)
    canvas.showPage()


def _interpretation(canvas, summary):
    _start(canvas, 13, "What the experiment does and does not establish", "Treat distance as a hypothesis screen; keep visual and controlled tests separate")
    rows = [["Observation", "Inference supported", "Still unresolved"],
            ["D->O: high distance separation", "Input pose differs from correct D poses", "Which landmarks are wrong, and whether generation adds error"],
            ["T->A: little distance separation", "Overall 2D pose distance is weak here", "Small thumb/index detail, source-label ambiguity, domain shift"],
            ["X->S: moderate separation", "Some pose variation correlates with errors", "Detection vs generation vs classifier contribution"],
            ["V->W: little separation", "Full-pose distance is weak in this group", "Subtle fingers, hand side, generated texture/crop effects"]]
    _table(canvas, rows, [335, 395, 454], 548, 74, 13)
    _para(canvas, "<b>Important:</b> KNN was trained on correctness outcomes from the same saved evaluation "
          "pool, with nearby image IDs withheld for each query. Its AUC is descriptive, not a blind external "
          "test and not a causal estimate. A wrong generated prediction can also reflect a changed visible "
          "hand sign rather than a classifier mistake.", 48, 135, 1184, 15)
    canvas.showPage()


def _provenance(canvas, summary, provenance, output_dir):
    _start(canvas, 14, "Reproduce and follow up", "A concise audit trail; complete per-image evidence remains in machine-readable files")
    _para(canvas, "<b>Run:</b> <font face='Courier'>python -m scripts.main --task classifier "
          "--stage analyze-keypoints</font><br/>"
          "<b>Settings:</b> POSE_AUDIT_* in scripts/config.py; k = 5; near-ID exclusion = +/-50; "
          "saved raw images and frozen predictions only.", 48, 545, 1120, 16)
    _para(canvas, "<b>Evidence files:</b> sample_scores.json (all aligned images, including unscored cases), "
          "nearest_correct_pairs.json (every scored error), excluded_cases.json, analysis_summary.json "
          "(per-letter and transition metrics) and source_manifest.json.",
          48, 432, 1120, 16)
    _para(canvas, "<b>Next validation:</b> (1) blind human review of generated gesture and saved point overlay "
          "for matched correct/error neighbors; (2) inspect right and left hands separately; "
          "(3) if an input-pose defect is confirmed, change only that pose in a new controlled generation run; "
          "(4) if a readable gesture still fails classification, test image-domain sensitivity with the "
          "original checkpoint preserved.", 48, 317, 1120, 16)
    _text(canvas, 48, 177, "Source SHA256 (paired predictions):", 12, bold=True, color=NAVY)
    _text(canvas, 48, 153, provenance["paired_predictions_sha256"], 11, color=MUTED)
    _text(canvas, 48, 113, "Analysis directory:", 12, bold=True, color=NAVY)
    _text(canvas, 48, 89, str(output_dir), 10, color=MUTED)
    canvas.showPage()


def build_report(path, summary, scores, exclusions, provenance, output_dir):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.pdf")
    try:
        canvas = Canvas(str(temporary), pagesize=PAGE, pageCompression=1,
                        invariant=1, title="Hand Pose Distance and KNN Audit", author="hand_test")
        _cover(canvas, summary, provenance)
        _cohort(canvas, summary)
        _alignment(canvas, summary, scores)
        _method(canvas, summary)
        _aggregate(canvas, summary)
        _per_class(canvas, summary)
        _transitions(canvas, summary)
        for number, transition in enumerate(("D->O", "T->A", "X->S", "V->W"), start=8):
            _case(canvas, number, transition, scores)
        _sensitivity(canvas, summary)
        _interpretation(canvas, summary)
        _provenance(canvas, summary, provenance, output_dir)
        canvas.save()
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


# ---------------------------------------------------------------- error / nearest-correct pair gallery
def _paste_thumbnail(sheet, path, x, y):
    with PILImage.open(path) as source:
        picture = source.convert("RGB")
        picture.thumbnail((148, 148))
        sheet.paste(picture, (x + (148 - picture.width) // 2, y + (148 - picture.height) // 2))


def _gallery_sheet(label, rows, page, total_pages, destination):
    width, row_height = 996, 204
    sheet = PILImage.new("RGB", (width, 74 + len(rows) * row_height), "white")
    draw = ImageDraw.Draw(sheet)
    title_font, body_font = pil_font(22), pil_font(15)
    draw.text((16, 10), f"{label}: error / nearest correct pose   page {page}/{total_pages}", fill="black", font=title_font)
    for column, title in enumerate(("Error truth", "Error keypoints", "Error generated",
                                    "Correct truth", "Correct keypoints", "Correct generated")):
        draw.text((16 + column * 164, 46), title, fill="#375167", font=body_font)
    for index, pair in enumerate(rows):
        y = 74 + index * row_height
        draw.rectangle((0, y, width, y + row_height), fill="#f4f8fa" if index % 2 == 0 else "#ffffff")
        draw.text((16, y + 3), f"{pair['error_sample_id']} -> {pair['error_predicted_label']}   /   "
                  f"{pair['correct_sample_id']}   cosine={float(pair['cosine_distance']):.5f}", fill="#172f43", font=body_font)
        for column, key in enumerate(("error_truth", "error_keypoints", "error_generated",
                                      "correct_truth", "correct_keypoints", "correct_generated")):
            _paste_thumbnail(sheet, pair[key], 16 + column * 164, y + 27)
    path = Path(destination) / label / f"{label}_page_{page:02d}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, optimize=True)
    return path


def build_pair_gallery(cfg):
    """Up to POSE_AUDIT_PAIR_GALLERY_COUNT error/nearest-correct pairs per letter as PNG sheets + JSON."""
    source = Path(cfg.POSE_AUDIT_PAIR_SOURCE_DIR).resolve()
    limit = cfg.POSE_AUDIT_PAIR_GALLERY_COUNT
    seed = cfg.POSE_AUDIT_PAIR_GALLERY_SEED
    if not isinstance(limit, int) or limit < 1:
        raise ValueError("Pair gallery count must be positive.")
    source_k = read_json(source / "analysis_summary.json")["method"]["k"]
    scores = {row["sample_id"]: row for row in read_json(source / "sample_scores.json")}
    pairs = read_json(source / "nearest_correct_pairs.json")
    grouped = defaultdict(list)
    for pair in pairs:
        error = scores[pair["sample_id"]]
        correct = scores[pair["nearest_correct_sample_id"]]
        if (error["correct"] is not False or correct["correct"] is not True
                or error["true_label"] != correct["true_label"] or error["handedness"] != correct["handedness"]):
            raise ValueError(f"Invalid error-to-correct pair: {pair['sample_id']}")
        grouped[error["true_label"]].append({
            "letter": error["true_label"], "handedness": error["handedness"],
            "error_sample_id": error["sample_id"], "error_predicted_label": error["predicted_label"],
            "correct_sample_id": correct["sample_id"], "cosine_distance": pair["nearest_correct_cosine"],
            "error_truth": error["real_path"], "error_keypoints": error["keypoints_preview"],
            "error_generated": error["generated_path"],
            "correct_truth": correct["real_path"], "correct_keypoints": correct["keypoints_preview"],
            "correct_generated": correct["generated_path"]})
    destination = Path(cfg.POSE_AUDIT_OUTPUT_DIR).resolve() / f"{timestamp(cfg.RUN_TIMEZONE)}_pair_gallery_{limit}"
    destination.mkdir(parents=True, exist_ok=False)
    selected, counts, gallery = [], [], []
    for label in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        available = sorted(grouped[label], key=lambda row: row["error_sample_id"])
        chosen = random.Random(seed + ord(label)).sample(available, min(limit, len(available)))
        chosen.sort(key=lambda row: row["error_sample_id"])
        selected.extend(chosen)
        counts.append({"letter": label, "available_error_pairs": len(available),
                       "selected_pairs": len(chosen), "shortfall_to_limit": max(0, limit - len(chosen))})
        pages = (len(chosen) + 9) // 10
        for page in range(1, pages + 1):
            path = _gallery_sheet(label, chosen[(page - 1) * 10:page * 10], page, pages, destination)
            gallery.append(path.relative_to(destination).as_posix())
    source_files = [source / "sample_scores.json", source / "nearest_correct_pairs.json"]
    write_json(destination / "selected_pairs.json", selected)
    write_json(destination / "summary.json", {
        "source": str(source), "source_hashes": {p.name: file_sha256(p) for p in source_files},
        "selection_seed": seed, "maximum_pairs_per_letter": limit,
        "available_error_pairs": sum(c["available_error_pairs"] for c in counts), "selected_pairs": len(selected),
        "sheet_count": len(gallery), "k_used_in_original_distance_analysis": source_k,
        "per_letter": counts, "gallery": gallery,
        "note": "Each row: original truth, saved keypoints and raw generated image for an error and its nearest correct pose."})
    print(f"Pair gallery: {destination} ({len(selected)} pairs, {len(gallery)} sheets)", flush=True)
    return destination
