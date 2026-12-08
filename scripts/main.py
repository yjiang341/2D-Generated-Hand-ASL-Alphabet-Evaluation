"""Dispatch image, classifier or generated-test tasks; settings live in config.py."""
import argparse
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def main(argv=None):
    import scripts.config as cfg
    mode_parser = argparse.ArgumentParser(add_help=False)
    mode_parser.add_argument("--task", choices=("image", "classifier", "generated-test", "reference-sweep"), default=getattr(cfg, "TASK", "image"))
    mode_parser.add_argument("--input-mode", default=getattr(cfg, "INPUT_MODE", "image"))
    mode, rest = mode_parser.parse_known_args(argv)
    if mode.input_mode != "image":
        mode_parser.error(
            "This checkout runs static images only. The archived video workflow "
            "is not part of the GitHub version."
        )
    if mode.task == "classifier":
        from scripts.classifier.experiment import run_classifier_mode
        return run_classifier_mode(rest, cfg)
    if mode.task == "generated-test":
        from scripts.generated_test.pipeline import run_generated_test_mode
        return run_generated_test_mode(rest, cfg)
    if mode.task == "reference-sweep":
        from scripts.reference_sweep.pipeline import run_reference_sweep_mode
        return run_reference_sweep_mode(rest, cfg)
    from scripts.pipeline.image_pipeline import run_image_mode
    return run_image_mode(rest, cfg)

if __name__ == "__main__":
    raise SystemExit(main())
