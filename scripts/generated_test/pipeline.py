"""Phase-2 entry point: fixed manifest preparation, generation, resume and reporting."""
import argparse
from contextlib import contextmanager
from datetime import datetime
import math
from pathlib import Path
from zoneinfo import ZoneInfo
from scripts.data.io_utils import file_sha256, read_json, timestamp
from scripts.generated_test.manifest import (REFERENCE_POLICIES, checkpoint_state, create_state, load_source_plan,
                                             persist_entry, restore_journal, summary, validate_resume, write_role_exports)


@contextmanager
def generation_lock(root):
    """OS-backed lock releases on process exit, including a killed process."""
    import os
    with (Path(root) / "run.lock").open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def generation_settings(cfg):
    from scripts.hand_utils.hand_pose import ImageHandOptions
    from scripts.hand_utils.reference_segmentation import ReferenceMaskOptions
    steps = cfg.GENERATED_TEST_SAMPLING_STEPS
    if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= 1000:
        raise ValueError("Generation steps must be an integer in 1..1000.")
    if not math.isfinite(cfg.GENERATED_TEST_CFG_SCALE) or cfg.GENERATED_TEST_CFG_SCALE < 0:
        raise ValueError("Invalid CFG scale.")
    if cfg.REFERENCE_BACKGROUND != "white":
        raise ValueError("This phase-2 protocol requires the fixed white reference; use the image task for original-background experiments.")
    if tuple(cfg.FOUNDHAND_IMAGE_SIZE) != (256, 256):
        raise ValueError("FoundHand requires full-frame 256x256.")
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in (cfg.GENERATED_TEST_REPORT_PAGE_SIZE, cfg.GENERATED_TEST_LOG_EVERY)):
        raise ValueError("Report page size and logging interval must be positive integers.")
    ImageHandOptions(**cfg.IMAGE_OPTIONS)
    ReferenceMaskOptions(**cfg.REFERENCE_MASK_OPTIONS)
    weights = Path(cfg.FOUNDHAND_WEIGHTS_DIR)
    paths = [Path(cfg.MODEL_PATH), Path(cfg.MOBILE_SAM_PATH), weights / "DINO_EMA_11M_b50_lr1e-5_epoch6_step320k.ckpt",
             weights / "vae-ft-mse-840000-ema-pruned.ckpt"]
    hashes = {}
    for path in paths:
        print(f"Verifying generation asset: {path.name}", flush=True)
        hashes[str(path.resolve())] = file_sha256(path)
    return {"device": cfg.GENERATED_TEST_DEVICE, "steps": steps, "cfg_scale": cfg.GENERATED_TEST_CFG_SCALE,
            "seed": cfg.GENERATED_TEST_SEED, "foundhand_dir": str(Path(cfg.FOUNDHAND_DIR).resolve()),
            "weights_dir": str(weights.resolve()), "landmarker_path": str(Path(cfg.MODEL_PATH).resolve()),
            "mobile_sam_path": str(Path(cfg.MOBILE_SAM_PATH).resolve()), "num_hands": cfg.NUM_HANDS,
            "image_options": {k: list(v) if isinstance(v, tuple) else v for k, v in cfg.IMAGE_OPTIONS.items()},
            "mask_options": dict(cfg.REFERENCE_MASK_OPTIONS), "reference_background": "white",
            "image_size": [256, 256], "weight_hashes": hashes,
            "page_size": cfg.GENERATED_TEST_REPORT_PAGE_SIZE, "log_every": cfg.GENERATED_TEST_LOG_EVERY}


def retry_failed_entries(state, root):
    """Explicitly retry the SAME identities; old failure reasons remain in history."""
    for row in list(state["references"].values()) + state["targets"]:
        if row["class_label"] not in state["classes"] or row["status"] not in ("failed_detection", "failed_segmentation", "failed_generation", "failed_conditioning", "blocked_reference"):
            continue
        row.setdefault("failure_history", []).append({"status": row["status"], "error": row.get("error")})
        if row["preparation_status"] == "failed":
            row["preparation_status"] = "pending"
        row["status"] = "ready" if row["preparation_status"] == "ready" else "pending_detection"
        if row["is_reference"] and row["segmentation_status"] != "ready":
            row["segmentation_status"] = "pending"
        row.pop("error", None)
        persist_entry(root, row)


def run_generated_test_mode(argv, cfg):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "generate", "report", "relocate"), default="generate")
    parser.add_argument("--dataset-root", type=Path, default=cfg.GENERATED_TEST_DATASET_DIR,
                        help="relocate only: existing directory directly containing the moved A-Z folders.")
    parser.add_argument("--source-run", type=Path, default=cfg.GENERATED_TEST_SOURCE_RUN_DIR)
    parser.add_argument("--generation-run", type=Path, help="Resume the exact manifest/settings of an existing generation run.")
    parser.add_argument("--classes", nargs="+", default=list(cfg.GENERATED_TEST_CLASSES))
    parser.add_argument("--limit-per-class", type=int, help="This invocation's preparation and generation attempt budget; omitted means all remaining.")
    parser.add_argument("--retry-failed", action="store_true", help="Explicitly retry failed identities, preserving failure history; no substitution.")
    parser.add_argument("--reference-policy", choices=REFERENCE_POLICIES,
                        help="New run: config default; resume: keep the saved policy. A policy change requires a new run.")
    parser.add_argument("--fixed-references", type=Path,
                        help="New fixed_test run: JSON {letter: test sample_id} replacing GENERATED_TEST_FIXED_REFERENCES.")
    parser.add_argument("--new-run-dir", type=Path,
                        help="New run: create it at this exact (not yet existing) directory instead of a timestamped one.")
    args = parser.parse_args(argv)
    if args.limit_per_class is not None and args.limit_per_class < 1:
        parser.error("limit-per-class must be positive.")
    if args.generation_run and (args.fixed_references or args.new_run_dir):
        parser.error("--fixed-references and --new-run-dir apply only to a new run; a resumed run keeps its saved references.")
    fixed_references = cfg.GENERATED_TEST_FIXED_REFERENCES
    if args.fixed_references:
        if (args.reference_policy or cfg.GENERATED_TEST_REFERENCE_POLICY) != "fixed_test":
            parser.error("--fixed-references requires the fixed_test reference policy.")
        fixed_references = read_json(args.fixed_references)
    if args.stage == "relocate":
        if not args.generation_run:
            parser.error("relocate requires --generation-run.")
        from scripts.generated_test.manifest import register_classes_location
        with generation_lock(args.generation_run):
            register_classes_location(args.generation_run, args.dataset_root)
        return 0
    if args.stage == "report":
        if not args.generation_run:
            parser.error("report requires --generation-run.")
        from scripts.generated_test.report import rebuild_generated_test_report
        rebuild_generated_test_report(args.generation_run)
        return 0
    if args.retry_failed and not args.generation_run:
        parser.error("retry-failed requires an existing --generation-run.")
    root, state = None, None
    try:
        settings = generation_settings(cfg)
        if args.generation_run:
            root = args.generation_run.expanduser().resolve()
            if (root / "asset_locations.json").is_file():
                raise ValueError("Moved completed runs support read/report/evaluation only; create a new run for further generation.")
            saved_path = root / "generation_manifest.json"
            saved = read_json(saved_path if saved_path.is_file() else root / "reference_selection.json")
            if Path(args.source_run).resolve() != Path(saved["source_run"]).resolve():
                raise ValueError("Resume source run changed.")
            if list(args.classes) != saved["classes"]:
                raise ValueError("Resume class scope changed.")
            saved_policy = saved.get("reference_selection", {}).get("policy", saved.get("policy", "frozen_manifest"))
            reference_policy = args.reference_policy or saved_policy
            if reference_policy != saved_policy:
                raise ValueError("Reference policy changed; start a separate generation run.")
            plan = load_source_plan(saved["source_run"], saved["classes"],
                                    "frozen_manifest" if reference_policy == "first_valid_test" else reference_policy,
                                    fixed_references=saved.get("reference_selection", {}).get("selected_references") if reference_policy == "fixed_test" else None)
        else:
            reference_policy = args.reference_policy or cfg.GENERATED_TEST_REFERENCE_POLICY
            plan = load_source_plan(args.source_run, args.classes,
                                    "frozen_manifest" if reference_policy == "first_valid_test" else reference_policy,
                                    fixed_references=fixed_references if reference_policy == "fixed_test" else None)
            if args.new_run_dir:
                root = args.new_run_dir.expanduser().resolve()
            else:
                root = Path(cfg.GENERATED_TEST_OUTPUT_DIR).resolve() / f"{timestamp(cfg.RUN_TIMEZONE)}_{settings['steps']}steps"
            root.mkdir(parents=True, exist_ok=False)
        with generation_lock(root):
            print(f"Generated-test run: {root}", flush=True)
            receipt = None
            if reference_policy == "first_valid_test":
                from scripts.generated_test.generation import apply_selected_references, select_valid_test_references
                receipt = select_valid_test_references(plan, root, settings)
                plan = load_source_plan(plan["source_run"], plan["classes"], reference_policy, receipt)
            if (root / "generation_manifest.json").is_file():
                state = restore_journal(root, read_json(root / "generation_manifest.json"))
                validate_resume(state, root, plan, settings)
            else:
                state = create_state(plan, settings)
                if receipt is not None:
                    apply_selected_references(state, receipt)
                write_role_exports(root, plan)
                state["role_artifact_hashes"] = {name: file_sha256(root / name) for name in (
                    "reference_manifest.json", "generation_targets_manifest.json")}
                if receipt is not None:
                    state["role_artifact_hashes"]["reference_selection.json"] = file_sha256(root / "reference_selection.json")
                checkpoint_state(root, state)
            invocation = {"started": datetime.now(ZoneInfo(cfg.RUN_TIMEZONE)).isoformat(), "stage": args.stage,
                          "limit_per_class": args.limit_per_class, "retry_failed": args.retry_failed}
            state["invocations"].append(invocation)
            if args.retry_failed:
                retry_failed_entries(state, root)
            try:
                from scripts.generated_test.generation import generate_targets, prepare_references, prepare_sources
                prepare_sources(state, root, args.limit_per_class)
                prepare_references(state, root)
                if args.stage == "generate":
                    generate_targets(state, root, args.limit_per_class)
                    counts = summary(state)
                    state["status"] = "partial" if counts["pending_count"] else "completed_with_failures" if counts["failed_count"] else "completed"
                else:
                    pending = any(r["preparation_status"] == "pending" and r["status"] != "blocked_reference" for r in state["targets"] if r["class_label"] in state["classes"])
                    state["status"] = "partially_prepared" if pending else "prepared_with_failures" if summary(state)["failed_count"] else "prepared"
                for path, digest in state["source_artifact_hashes"].items():
                    if file_sha256(path) != digest:
                        raise RuntimeError(f"Original experiment artifact changed: {path}")
                invocation["finished"] = datetime.now(ZoneInfo(cfg.RUN_TIMEZONE)).isoformat()
                invocation["status"] = state["status"]
                checkpoint_state(root, state)
                from scripts.generated_test.report import write_generated_test_report
                result = write_generated_test_report(root, state)
                print(f"Generated {result['success_count']}/{result['requested_target_count']}; failed/blocked={result['failed_count']}; pending={result['pending_count']}", flush=True)
                print(f"Summary: {root / 'generation_summary.json'}", flush=True)
                return int(bool(result["failed_count"] or state["status"] in ("partial", "partially_prepared")))
            except (Exception, KeyboardInterrupt) as exc:
                state.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=f"{type(exc).__name__}: {exc}")
                checkpoint_state(root, state)
                raise
    except (Exception, KeyboardInterrupt) as exc:
        print(f"Generated-test error: {type(exc).__name__}: {exc}", flush=True)
        return 130 if isinstance(exc, KeyboardInterrupt) else 1
