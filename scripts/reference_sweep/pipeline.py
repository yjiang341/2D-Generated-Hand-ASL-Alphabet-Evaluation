"""Reference sweep CLI: select reference sets, run them overnight (resumable), summarize.

  --stage select     new sweep directory, screened reference sets + reference sheet PNG
  --stage run        for each new set: generate (resume-safe), then frozen-classifier evaluation
  --stage summarize  paired statistics across set_0 and the finished sets: JSON, PNG, PDF
"""
import argparse
from contextlib import contextmanager
from datetime import datetime
import os
from pathlib import Path
import time
from zoneinfo import ZoneInfo

from scripts.data.io_utils import read_json, timestamp, write_json


@contextmanager
def keep_system_awake():
    """Ask Windows not to sleep while this process runs (display may still turn off); no power-plan change."""
    if os.name != "nt":
        yield
        return
    import ctypes
    continuous, system_required = 0x80000000, 0x00000001
    ctypes.windll.kernel32.SetThreadExecutionState(continuous | system_required)
    try:
        yield
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(continuous)


def _now(cfg):
    return datetime.now(ZoneInfo(cfg.RUN_TIMEZONE)).isoformat()


def _generation_done(run):
    path = Path(run) / "generation_summary.json"
    if not path.is_file():
        return False
    summary = read_json(path)
    return summary["status"] in ("completed", "completed_with_failures") and summary["pending_count"] == 0


def _set_state(sweep, name):
    path = sweep / "sweep_state.json"
    state = read_json(path) if path.is_file() else {"sets": {}}
    return state, state["sets"].setdefault(name, {"status": "pending"}), path


def run_set(cfg, sweep, entry, classes):
    """Generate one reference set, then evaluate it with the frozen classifier. Safe to call again."""
    from scripts.classifier.evaluation import generated_evaluation_options, run_generated_evaluation
    from scripts.generated_test.pipeline import run_generated_test_mode
    name = entry["name"]
    folder = sweep / name
    folder.mkdir(parents=True, exist_ok=True)
    references = folder / "fixed_references.json"
    expected = dict(entry["references"])  # fixed_test needs every letter, even for a class subset
    if references.is_file() and read_json(references) != expected:
        raise ValueError(f"{name}: fixed_references.json differs from reference_sets.json.")
    write_json(references, expected)
    generation = folder / f"generation_{cfg.GENERATED_TEST_SAMPLING_STEPS}steps"
    state, record, state_path = _set_state(sweep, name)
    record.update(generation_run=str(generation), classes=list(classes))
    if not _generation_done(generation):
        record.update(status="generating", generation_started=record.get("generation_started") or _now(cfg))
        write_json(state_path, state)
        started = time.time()
        argv = (["--generation-run", str(generation)] if (generation / "generation_manifest.json").is_file() else
                ["--fixed-references", str(references), "--new-run-dir", str(generation), "--reference-policy", "fixed_test"])
        code = run_generated_test_mode(["--stage", "generate", "--classes", *classes] + argv, cfg)
        record["generation_seconds"] = record.get("generation_seconds", 0) + round(time.time() - started)
        if code == 130:  # generated-test swallows Ctrl+C and returns 130; stop the whole sweep, not just this set
            record.update(status="interrupted")
            write_json(state_path, state)
            raise KeyboardInterrupt
        if not _generation_done(generation):
            record.update(status="generation_incomplete")
            write_json(state_path, state)
            raise RuntimeError(f"{name}: generation did not finish; rerun --stage run to resume it.")
    summary = read_json(generation / "generation_summary.json")
    blocked = [c for c, s in summary["reference_statuses"].items() if s["detection"] != "ready" or s["segmentation"] != "ready"]
    record.update(generation_finished=record.get("generation_finished") or _now(cfg), success_count=summary["success_count"],
                  failed_count=summary["failed_count"], blocked_reference_letters=blocked)
    if record.get("evaluation_status") != "completed":
        record.update(status="evaluating")
        write_json(state_path, state)
        options = dict(generated_evaluation_options(cfg), output_dir=str(folder / "evaluations"))
        result = run_generated_evaluation(generation, generation / "classes", cfg.CLASSIFIER_EVALUATION_RUN_DIR, options)
        record.update(evaluation_status="completed", evaluation_dir=result["report_dir"], accuracy=result["accuracy"],
                      evaluated_count=result["sample_count"])
    record.update(status="completed", finished=_now(cfg))
    write_json(state_path, state)
    return record


def summarize(cfg, sweep):
    from scripts.reference_sweep.analysis import analyze, load_set
    from scripts.reference_sweep.report import save_figures, write_report
    plan = read_json(sweep / "reference_sets.json")
    state = read_json(sweep / "sweep_state.json") if (sweep / "sweep_state.json").is_file() else {"sets": {}}
    baseline = plan["baseline"]
    sets = [load_set(baseline["name"], baseline["kind"], baseline["generation_run"], baseline["generated_evaluation"])]
    for entry in plan["sets"]:
        record = state["sets"].get(entry["name"], {})
        if record.get("status") == "completed":
            sets.append(load_set(entry["name"], entry["kind"], record["generation_run"], record["evaluation_dir"]))
    if len(sets) < 2:
        raise ValueError("Summarize needs set_0 and at least one completed new set.")
    print(f"Summarizing {len(sets)} reference sets: {', '.join(s['name'] for s in sets)}", flush=True)
    result = analyze(sets, cfg.REFERENCE_SWEEP_BOOTSTRAP, plan["seed"])
    destination = sweep / "summaries" / timestamp(cfg.RUN_TIMEZONE)
    destination.mkdir(parents=True, exist_ok=False)
    write_json(destination / "sweep_summary.json", dict(result["summary"], sweep_dir=str(sweep), report_dir=str(destination)))
    write_json(destination / "per_set_metrics.json", result["per_set"])
    write_json(destination / "pairwise_mcnemar.json", result["pairwise"])
    write_json(destination / "per_letter_metrics.json", result["per_letter"])
    write_json(destination / "target_outcomes.json", result["targets"])
    write_json(destination / "excluded_targets.json", result["excluded"])
    figures = save_figures(result, destination)
    write_report(result, figures, destination, sweep / "reference_sets.png")
    spread = result["summary"]["all_sets"]
    print(" | ".join(f"{name}: {100*value:.2f}%" for name, value in result["summary"]["accuracy_by_set"].items()), flush=True)
    print(f"Range {spread['range_percentage_points']:.2f} pp on {result['summary']['compared_target_count']} paired targets; "
          f"Cochran's Q p = {result['summary']['cochran_q']['p_value']:.4g}", flush=True)
    print(f"Report: {destination / 'report.pdf'}", flush=True)
    return destination


def run_reference_sweep_mode(argv, cfg):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("select", "run", "summarize"), required=True)
    parser.add_argument("--sweep-dir", type=Path, help="run/summarize: the directory created by --stage select.")
    parser.add_argument("--new-sets", type=int, default=cfg.REFERENCE_SWEEP_NEW_SETS, help="select: number of new reference sets.")
    parser.add_argument("--sets", nargs="+", help="run: only these set names (default: every unfinished new set, in order).")
    parser.add_argument("--classes", nargs="+", help="run: class subset for a quick check; a full set must use all letters.")
    parser.add_argument("--no-summary", action="store_true", help="run: skip the automatic summary after the last set.")
    args = parser.parse_args(argv)
    try:
        if args.stage == "select":
            if args.sweep_dir or args.sets or args.classes:
                parser.error("select creates a new sweep directory and always uses all letters.")
            if args.new_sets < 1:
                parser.error("--new-sets must be positive.")
            from scripts.reference_sweep.selection import select_reference_sets
            sweep = Path(cfg.REFERENCE_SWEEP_OUTPUT_DIR).resolve() / f"{timestamp(cfg.RUN_TIMEZONE)}_references"
            sweep.mkdir(parents=True, exist_ok=False)
            print(f"Reference sweep: {sweep}", flush=True)
            select_reference_sets(cfg, sweep, args.new_sets, cfg.REFERENCE_SWEEP_SEED, list(cfg.GENERATED_TEST_CLASSES))
            print(f"Reference sets: {sweep / 'reference_sets.json'}\nReference sheet: {sweep / 'reference_sets.png'}", flush=True)
            return 0
        if not args.sweep_dir:
            parser.error(f"--stage {args.stage} requires --sweep-dir.")
        sweep = args.sweep_dir.expanduser().resolve()
        if args.stage == "summarize":
            summarize(cfg, sweep)
            return 0
        plan = read_json(sweep / "reference_sets.json")
        entries = {entry["name"]: entry for entry in plan["sets"]}
        unknown = set(args.sets or ()) - set(entries)
        if unknown:
            parser.error(f"Unknown set names: {', '.join(sorted(unknown))}")
        classes = args.classes or plan["classes"]
        if any(c not in plan["classes"] for c in classes):
            parser.error("--classes must be letters of the sweep.")
        state = read_json(sweep / "sweep_state.json") if (sweep / "sweep_state.json").is_file() else {"sets": {}}
        names = args.sets or [n for n in entries if state["sets"].get(n, {}).get("status") != "completed"]
        failures = []
        with keep_system_awake():
            for name in names:
                print(f"=== {name} ({names.index(name)+1}/{len(names)}) started {_now(cfg)} ===", flush=True)
                try:
                    record = run_set(cfg, sweep, entries[name], classes)
                    print(f"=== {name} done: {record['success_count']} generated, accuracy {100*record['accuracy']:.2f}% ===", flush=True)
                except KeyboardInterrupt:
                    raise
                except Exception as exc:  # keep the night going; the failed set resumes on the next run
                    failures.append(name)
                    print(f"=== {name} failed: {type(exc).__name__}: {exc} ===", flush=True)
                    state, record, state_path = _set_state(sweep, name)
                    record.update(status="failed", error=f"{type(exc).__name__}: {exc}", failed_at=_now(cfg))
                    write_json(state_path, state)
            if not args.no_summary and not failures:
                summarize(cfg, sweep)
        return int(bool(failures))
    except KeyboardInterrupt:
        print("Reference sweep interrupted; rerun the same command to resume.", flush=True)
        return 130
    except Exception as exc:
        print(f"Reference sweep error: {type(exc).__name__}: {exc}", flush=True)
        return 1
