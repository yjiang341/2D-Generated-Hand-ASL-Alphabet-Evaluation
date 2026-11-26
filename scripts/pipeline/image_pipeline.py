"""Execute one class's fixed-reference, full-image generation stages."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.data.io_utils import discover_class_images, read_image_bgr, save_image, timestamp, validate_class_label


class ImageMetrics:
    """Optional whole-image PSNR / SSIM / LPIPS; one LPIPS model reused across targets."""

    def __init__(self, device="cpu"):
        import torch
        import lpips
        self.torch = torch
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA metrics requested but CUDA is unavailable.")
        self.lpips_model = lpips.LPIPS(net="alex", version="0.1").to(self.device).eval()
        self.lpips_model.requires_grad_(False)

    @staticmethod
    def _validate(image):
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
            raise ValueError("Expected a uint8 RGB array in [0, 255].")
        if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 7:
            raise ValueError("Expected an RGB image with height and width >= 7.")

    def _lpips_tensor(self, image):
        tensor = self.torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)
        return tensor[None].float().to(self.device) / 127.5 - 1.0

    def compare(self, ground_truth_rgb, generated_rgb):
        from skimage.metrics import peak_signal_noise_ratio, structural_similarity
        self._validate(ground_truth_rgb)
        self._validate(generated_rgb)
        if ground_truth_rgb.shape != generated_rgb.shape:
            raise ValueError("Ground truth and generated RGB shapes must match.")
        with self.torch.inference_mode():
            distance = self.lpips_model(self._lpips_tensor(ground_truth_rgb), self._lpips_tensor(generated_rgb)).item()
        return {"psnr": float(peak_signal_noise_ratio(ground_truth_rgb, generated_rgb, data_range=255)),
                "ssim": float(structural_similarity(ground_truth_rgb, generated_rgb, channel_axis=2, data_range=255)),
                "lpips": float(distance)}


def create_image_batch(output_root, classes, sampling_steps, timezone_name="America/New_York"):
    labels = [classes] if isinstance(classes, str) else list(classes)
    if len(labels) != 1:
        raise ValueError("Each run must contain exactly one class; create separate runs for A, B, etc.")
    label = validate_class_label(labels[0])
    if isinstance(sampling_steps, bool) or not isinstance(sampling_steps, int) or not 1 <= sampling_steps <= 1000:
        raise ValueError("sampling_steps must be within 1..1000.")
    batch_dir = Path(output_root).expanduser().resolve() / f"{timestamp(timezone_name)}_{label}_{sampling_steps}steps"
    batch_dir.mkdir(parents=True, exist_ok=False)
    (batch_dir / f"generated_{label}").mkdir()
    return batch_dir, [{"class_label": label, "status": "pending", "error": None,
                        "report_dir": str(batch_dir)}]


def select_image_group(job, landmarker, cfg, num_targets=None, selection_mode=None, seed=None):
    from scripts.hand_utils.hand_pose import ImageHandOptions, prepare_hand_image
    from scripts.selection.selector import find_reference_image, select_target_images
    images = discover_class_images(cfg.DATASET_DIR, job["class_label"], allow_flat=cfg.DATASET_SPLIT == "test")
    options = ImageHandOptions(**cfg.IMAGE_OPTIONS)
    report_dir = Path(job["report_dir"])
    def prepare_reference(path):
        return prepare_hand_image(path, landmarker, report_dir / "inputs" / "reference", options, cfg.FOUNDHAND_IMAGE_SIZE)
    def prepare_target(path):
        return prepare_hand_image(path, landmarker, report_dir / "inputs" / "targets", options, cfg.FOUNDHAND_IMAGE_SIZE)
    reference, errors = find_reference_image(images, prepare_reference, cfg.REFERENCE_PATH)
    count = cfg.NUM_TARGETS if num_targets is None else num_targets
    targets, rejected = select_target_images(images, reference, prepare_target, count,
        selection_mode or cfg.TARGET_SELECTION_MODE, cfg.TARGET_SAMPLING_SEED if seed is None else seed)
    return {"source_type": "image", "class_label": job["class_label"], "reference": reference,
            "targets": targets, "reference_rejections": errors, "target_rejections": rejected,
            "requested_target_count": count, "target_shortfall": max(0, count - len(targets))}


def process_image_group(runner, metric_model, job, batch_dir, seed, prepare_only=False, checkpoint=lambda: None):
    import cv2 as cv
    report = job["_report"]
    root = Path(batch_dir)
    def asset(item, key):
        path = Path(item[key])
        return path if path.is_absolute() else root / path
    reference = report["reference"]
    try:
        image_key = "conditioning_image" if reference.get("conditioning_image") else "ground_truth_image"
        rgb = cv.cvtColor(read_image_bgr(asset(reference, image_key)), cv.COLOR_BGR2RGB)
        reference_options = {}
        if reference.get("conditioning_mask"):
            mask = cv.imread(str(asset(reference, "conditioning_mask")), cv.IMREAD_GRAYSCALE)
            if mask is None or mask.shape != (256, 256) or not np.isin(mask, [0, 255]).all():
                raise ValueError("Saved reference mask must be a binary 256x256 PNG.")
            reference_options["reference_mask"] = mask.astype(bool)
        runner.set_reference(rgb, np.load(asset(reference, "target_keypoints_42x2")), seed=seed,
                             heatmaps=np.load(asset(reference, "target_heatmaps_42x32x32")), **reference_options)
        report["reference_condition"] = dict(runner.reference_condition_info)
        for target in report["targets"]:
            target["seed"] = seed
            try:
                if prepare_only:
                    target["status"] = "prepared"
                    continue
                points = np.load(asset(target, "target_keypoints_42x2"))
                generated = runner.generate(points, seed=seed, heatmaps=np.load(asset(target, "target_heatmaps_42x32x32")))
                if generated.dtype != np.uint8 or generated.shape != (256, 256, 3):
                    raise ValueError("Runner must return raw uint8 RGB with shape 256x256x3.")
                output = root / ("generated_" + job["class_label"]) / (target["sample_id"] + "_generated.png")
                save_image(output, cv.cvtColor(generated, cv.COLOR_RGB2BGR))
                target.update(generated_raw_image=str(output.resolve()), status="success")
                if metric_model is not None:
                    try:
                        truth = cv.cvtColor(read_image_bgr(asset(target, "ground_truth_image")), cv.COLOR_BGR2RGB)
                        target["metrics"] = metric_model.compare(truth, generated)
                        target["metric_status"] = "success"
                    except Exception as exc:
                        target.update(metric_status="failed", metric_error=f"{type(exc).__name__}: {exc}")
            except Exception as exc:
                target.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            finally:
                checkpoint()
    finally:
        runner.clear_reference()


def run_image_mode(argv, cfg):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--class", dest="class_label", default=cfg.IMAGE_CLASS)
    parser.add_argument("--split", choices=("train", "test"), default=cfg.DATASET_SPLIT)
    parser.add_argument("--input-dir", type=Path, help="Override the selected train/test root.")
    parser.add_argument("--reference", type=Path, default=cfg.REFERENCE_PATH)
    parser.add_argument("--targets", type=int, default=cfg.NUM_TARGETS)
    parser.add_argument("--selection-mode", choices=("random", "natural"), default=cfg.TARGET_SELECTION_MODE)
    parser.add_argument("--sampling-seed", type=int, default=cfg.TARGET_SAMPLING_SEED)
    parser.add_argument("--seed", type=int, default=cfg.RANDOM_SEED)
    parser.add_argument("--steps", type=int, default=cfg.SAMPLING_STEPS)
    parser.add_argument("--output-dir", type=Path, default=cfg.OUTPUT_DIR)
    parser.add_argument("--device", default=cfg.DEVICE)
    parser.add_argument("--reference-background", choices=("white", "original"), default=cfg.REFERENCE_BACKGROUND)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--select-only", action="store_true")
    modes.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--rebuild-report", type=Path)
    args = parser.parse_args(argv)
    if args.rebuild_report:
        from scripts.report.image_report import rebuild_image_batch
        rebuild_image_batch(args.rebuild_report)
        return 0
    if args.targets < 1 or not 1 <= args.steps <= 1000:
        parser.error("targets must be positive; steps must be within 1..1000.")
    select_only = args.select_only or (cfg.SELECT_ONLY and not args.prepare_only)
    prepare_only = args.prepare_only or (cfg.PREPARE_ONLY and not args.select_only)
    if select_only and prepare_only:
        parser.error("select-only and prepare-only cannot both be enabled.")
    # CLI overrides are local to this run; never mutate the imported config module.
    settings_cfg = SimpleNamespace(**{name: getattr(cfg, name) for name in dir(cfg) if name.isupper()})
    settings_cfg.DATASET_SPLIT = args.split
    settings_cfg.DATASET_DIR = args.input_dir or (cfg.DATASET_DIR if args.split == "train" else cfg.TEST_DATASET_DIR)
    settings_cfg.DATASET_DIR = Path(settings_cfg.DATASET_DIR).expanduser().resolve()
    settings_cfg.REFERENCE_PATH = args.reference
    from scripts.hand_utils.hand_pose import ImageHandOptions
    from scripts.report.image_report import write_image_batch
    try:
        if args.reference_background not in ("white", "original"):
            raise ValueError("REFERENCE_BACKGROUND must be white or original.")
        discover_class_images(settings_cfg.DATASET_DIR, args.class_label, allow_flat=args.split == "test")
        ImageHandOptions(**cfg.IMAGE_OPTIONS)
        if args.reference_background == "white":
            from scripts.hand_utils.reference_segmentation import ReferenceMaskOptions
            ReferenceMaskOptions(**cfg.REFERENCE_MASK_OPTIONS)
        if tuple(cfg.FOUNDHAND_IMAGE_SIZE) != (256, 256):
            raise ValueError("FoundHand requires 256x256 full-image inputs.")
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    batch_dir, jobs = create_image_batch(args.output_dir, args.class_label, args.steps, cfg.RUN_TIMEZONE)
    job = jobs[0]
    job["_report"] = {"source_type": "image", "class_label": args.class_label, "reference": None,
                      "targets": [], "requested_target_count": args.targets, "target_shortfall": args.targets,
                      "target_rejections": []}
    settings = {"class_label": args.class_label, "dataset_split": args.split,
                "dataset_dir": str(settings_cfg.DATASET_DIR), "reference_path": str(args.reference) if args.reference else None,
                "num_targets": args.targets, "target_sampling_seed": args.sampling_seed, "selection_mode": args.selection_mode,
                "generation_seed": args.seed, "sampling_steps": args.steps, "cfg_scale": cfg.CFG_SCALE,
                "image_options": cfg.IMAGE_OPTIONS, "model_image_size": list(cfg.FOUNDHAND_IMAGE_SIZE),
                "reference_condition": "white_RGB_latent+pose+MobileSAM_reference_mask" if args.reference_background == "white" else "full_RGB_latent+pose+all_ones_compatibility_channel",
                "reference_background": args.reference_background, "reference_mask_options": cfg.REFERENCE_MASK_OPTIONS,
                "mobile_sam_path": str(cfg.MOBILE_SAM_PATH) if args.reference_background == "white" else None,
                "generated_segmentation_used": False, "truth_segmentation_used": False, "metrics_enabled": cfg.METRICS_ENABLED,
                "metric_space": "full_image_raw_RGB", "device": args.device, "timezone": cfg.RUN_TIMEZONE,
                "select_only": select_only, "prepare_only": prepare_only,
                "landmarker_model": str(cfg.MODEL_PATH), "weights_dir": str(cfg.FOUNDHAND_WEIGHTS_DIR)}
    def checkpoint():
        write_image_batch(batch_dir, jobs, settings)
    print(f"Image run: {batch_dir}", flush=True)
    checkpoint()
    try:
        from scripts.hand_utils.hand_pose import create_image_hand_landmarker
        job["status"] = "selecting"
        with create_image_hand_landmarker(cfg.MODEL_PATH, cfg.NUM_HANDS) as detector:
            job["_report"] = select_image_group(job, detector, settings_cfg, args.targets, args.selection_mode, args.sampling_seed)
        report = job["_report"]
        settings["resolved_reference"] = {"source_image": report["reference"]["source_image"],
                                          "source_sha256": report["reference"]["source_sha256"]}
        job["status"] = "selected" if report["targets"] else "no_targets"
    except Exception as exc:
        job.update(status="failed_selection", error=f"{type(exc).__name__}: {exc}")
    checkpoint()
    if job["status"] != "selected":
        print(f"Selection failed: {job.get('error') or job['status']}. Summary: {batch_dir / 'batch_summary.json'}", flush=True)
        return 1
    if select_only:
        job["status"] = "selected_with_shortfall" if job["_report"]["target_shortfall"] else "selected"
        checkpoint()
        print(f"Summary: {batch_dir / 'batch_summary.json'}", flush=True)
        return int(bool(job["_report"]["target_shortfall"]))
    runner = None
    try:
        if args.reference_background == "white":
            job["status"] = "preparing_reference"
            checkpoint()
            from scripts.hand_utils.reference_segmentation import ReferenceMaskOptions, prepare_white_reference
            job["_report"]["reference_preparation"] = prepare_white_reference(
                job["_report"]["reference"], cfg.MOBILE_SAM_PATH, args.device,
                ReferenceMaskOptions(**cfg.REFERENCE_MASK_OPTIONS))
            checkpoint()
        from scripts.foundhand_generator.foundhand_runner import FoundHandRunner
        job["status"] = "initializing_models"
        checkpoint()
        runner = FoundHandRunner(cfg.FOUNDHAND_DIR, cfg.FOUNDHAND_WEIGHTS_DIR, args.device, args.steps, cfg.CFG_SCALE)
        settings["model_loading"] = runner.load_info
        metric_model = None
        if cfg.METRICS_ENABLED and not prepare_only:
            metric_model = ImageMetrics(cfg.METRICS_DEVICE)
        job["status"] = "processing"
        process_image_group(runner, metric_model, job, batch_dir, args.seed, prepare_only, checkpoint)
        targets = job["_report"]["targets"]
        errors = any(item.get("status") == "failed" or item.get("metric_status") == "failed" for item in targets)
        job["status"] = "completed_with_errors" if errors else "prepared" if prepare_only else "completed"
        if job["_report"]["target_shortfall"] and not errors:
            job["status"] += "_with_shortfall"
    except Exception as exc:
        failure_status = ("failed_model_initialization" if job["status"] == "initializing_models"
                          else "failed_reference_preparation" if job["status"] == "preparing_reference" else "failed_processing")
        job.update(status=failure_status, error=f"{type(exc).__name__}: {exc}")
        print(job["error"], flush=True)
    finally:
        if runner is not None:
            runner.close()
        checkpoint()
    print(f"Summary: {batch_dir / 'batch_summary.json'} | Comparison: {batch_dir / 'comparison.png'}", flush=True)
    return int(job["status"] not in ("completed", "prepared"))
