# Reference-robustness sweep

The completed generated-test result (92.96% on 5,711 generated images) used **one** fixed reference per letter. This experiment asks whether that accuracy depends on which reference image conditions FoundHand. Each reference set regenerates the same frozen test targets; the diffusion seed, sampling steps, CFG scale, FoundHand and MobileSAM checkpoints, MediaPipe settings and the frozen ResNet18 classifier stay identical. Only the reference image per letter changes.

## Reference sets

- `set_0` is the completed run (`GENERATED_TEST_EVALUATION_RUN_DIR`) and its saved generated evaluation. These references were hand-picked for brightness, so `set_0` is reported separately from the random sets. It is read, not regenerated.
- `set_1` ... `set_N` (`REFERENCE_SWEEP_NEW_SETS`, default 4) are drawn per letter from that letter's frozen test identities, excluding the `set_0` reference. The candidate order is a seeded shuffle (`random.Random(f"{REFERENCE_SWEEP_SEED}:{letter}")`) fixed before any screening. Candidates are screened in that order with the same MediaPipe detection and MobileSAM white-reference code the generation run uses; the first passing candidates become `set_1`, `set_2`, ... Classifier results never influence the choice.

`reference_sets.png` shows the white-background reference conditions, one row per letter and one column per set. `screening_audit.json` records every candidate that was tried and why it failed.

## Commands

```powershell
# 1. Choose and screen the new reference sets (a few minutes; MediaPipe + MobileSAM only)
.\.venv\Scripts\python.exe -m scripts.main --task reference-sweep --stage select

# 2. Generate and evaluate every unfinished set in order; writes the summary when all succeed
.\.venv\Scripts\python.exe -m scripts.main --task reference-sweep --stage run --sweep-dir output\reference_sweeps\<sweep>

# 3. (Optional) Rebuild the summary from whatever sets are finished
.\.venv\Scripts\python.exe -m scripts.main --task reference-sweep --stage summarize --sweep-dir output\reference_sweeps\<sweep>
```

A full set takes about as long as the original generated-test run (roughly two hours on the local RTX 4070 SUPER), followed by a few minutes of classification. `--stage run` is resumable: if it is interrupted, or the night ends, run the same command again. A finished set is skipped, a partly generated set continues from its saved journal, and a set that failed is retried. `--sets set_3 set_4` limits a night to named sets; `--classes Z` is only for a quick pipeline check in a separate sweep directory, because a set generated for a letter subset cannot later be extended to all letters.

## Outputs

```text
output/reference_sweeps/<timestamp>_references/
|-- reference_sets.json, screening_audit.json, reference_sets.png, sweep_state.json
|-- screening/                         candidate pose assets and white references
|-- set_k/fixed_references.json
|-- set_k/generation_25steps/          a normal generated-test run (journal, classes/<letter>/generated_<letter>/*.png)
|-- set_k/evaluations/.../<timestamp>/ a normal frozen-classifier generated evaluation
`-- summaries/<timestamp>/             sweep_summary.json, per_set_metrics.json, per_letter_metrics.json,
                                       pairwise_mcnemar.json, target_outcomes.json, excluded_targets.json,
                                       accuracy_by_set.png, per_letter_accuracy.png, per_letter_range.png,
                                       target_agreement.png, report.pdf
```

Each new set needs about 3.6 GB of disk, mostly generated PNGs and pose assets.

## Analysis

A target identity that serves as the reference in any set is excluded from every set, and only targets generated successfully in every set are compared. Each accuracy is therefore measured on identical original photos. Generation success is reported separately from classifier accuracy; because target detection does not depend on the reference, success counts should agree across sets except for the excluded references.

The summary reports:
- **Per set:** accuracy with a 95% paired bootstrap interval (targets resampled, every set scored on the same resample).
- **Spread:** mean, SD and range across the random sets, and across all sets including `set_0`.
- **Overall test:** Cochran's Q over all sets on the shared targets.
- **Pairwise tests:** exact McNemar tests with Holm correction.
- **Per letter:** accuracy, range and Cochran's Q, with Holm correction across 26 letters.
- **Per target:** whether each target is correct with every reference, wrong with every reference, or reference-sensitive.

## Interpretation limits

All sets share one diffusion seed, so the sweep isolates the reference image but does not measure seed-to-seed variation with a fixed reference. `set_0` was chosen by hand and is not exchangeable with the random sets; the random-set spread is the better estimate of reference-to-reference variation. Targets come from the same source dataset as the training images, and generated labels are inherited from the original photos without independent human relabeling.
