"""ResNet18 (26-class head, verified ImageNet init): head warmup, fine tuning, validation-only selection, resume."""
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torchvision.models import ResNet18_Weights, resnet18

from scripts.classifier.data import make_loader, make_preprocessor
from scripts.classifier.metrics import evaluate_classifier, write_evaluation
from scripts.data.io_utils import file_sha256, write_json


# ---------------------------------------------------------------- model
def ensure_imagenet_weights(path):
    path = Path(path)
    weights = ResNet18_Weights.IMAGENET1K_V1
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading official ImageNet ResNet18 weights: {weights.url}", flush=True)
        # torch checks the official filename's SHA256 prefix before moving the file.
        torch.hub.download_url_to_file(weights.url, str(path), hash_prefix="f37072fd", progress=True)
    digest = file_sha256(path)
    if not digest.startswith("f37072fd"):
        raise ValueError(f"ImageNet ResNet18 checksum mismatch: {path}")
    write_json(path.with_suffix(".source.json"), {"url": weights.url, "sha256": digest,
               "weights": "ResNet18_Weights.IMAGENET1K_V1", "purpose": "initialization_only"})
    return {"path": str(path.resolve()), "url": weights.url, "sha256": digest,
            "weights": "ResNet18_Weights.IMAGENET1K_V1"}


def build_classifier(*, pretrained_path=None):
    model = resnet18(weights=None)
    if pretrained_path is not None:
        model.load_state_dict(torch.load(pretrained_path, map_location="cpu", weights_only=True), strict=True)
    model.fc = torch.nn.Linear(model.fc.in_features, 26)
    return model


def set_training_stage(model, head_only):
    for parameter in model.parameters():
        parameter.requires_grad_(not head_only)
    for parameter in model.fc.parameters():
        parameter.requires_grad_(True)
    if head_only:
        model.eval()  # frozen BatchNorm statistics must not update during head warmup
        model.fc.train()
    else:
        model.train()


def save_checkpoint(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


# ---------------------------------------------------------------- training
def seed_training(seed, cpu_threads):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(cpu_threads)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def _rng_state(loader):
    state = np.random.get_state()
    return {"python": random.getstate(), "numpy": [state[0], state[1].tolist(), state[2], state[3], state[4]],
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "loader": loader.generator.get_state()}


def _restore_rng(state, loader):
    random.setstate(state["python"])
    state_np = state["numpy"]
    np.random.set_state((state_np[0], np.array(state_np[1], dtype=np.uint32), *state_np[2:]))
    torch.set_rng_state(state["torch"])
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    loader.generator.set_state(state["loader"])


def train_classifier(manifest, settings, run_dir, weights_dir, *, resume=False):
    run_dir, weights_dir = Path(run_dir), Path(weights_dir)
    weights_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(settings["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Classifier requested CUDA, but CUDA is unavailable.")
    seed_training(settings["train_seed"], settings["cpu_threads"])
    amp = settings["amp"] and device.type == "cuda"
    train_loader = make_loader(manifest, "train", settings, shuffle=True)
    validation_loader = make_loader(manifest, "validation", settings)
    preprocessor = make_preprocessor(settings)
    pretrained = ensure_imagenet_weights(settings["pretrained_path"])
    model = build_classifier(pretrained_path=settings["pretrained_path"] if not resume else None)
    model = model.to(device=device, memory_format=torch.channels_last)
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    history = []
    previous = None
    start_epoch, best_score, best_loss, early_best, stale = 0, -1.0, float("inf"), -1.0, 0
    if resume:
        previous = torch.load(weights_dir / "last.pt", map_location="cpu", weights_only=True)
        if previous["manifest_fingerprint"] != manifest["fingerprint"] or previous["classes"] != manifest["classes"]:
            raise ValueError("Resume checkpoint and split manifest differ.")
        model.load_state_dict(previous["model_state_dict"], strict=True)
        scaler.load_state_dict(previous["scaler_state_dict"])
        start_epoch, best_score, best_loss = previous["epoch"], previous["best_score"], previous["best_loss"]
        early_best, stale = previous["early_best"], previous["stale_epochs"]
        history = previous["history"]
        _restore_rng(previous["rng_state"], train_loader)
    if start_epoch >= settings["epochs"]:
        raise ValueError("Checkpoint already reached the requested epoch count.")
    optimizer, active_phase = None, None
    started = time.perf_counter()
    print(f"Classifier: {device}, ImageNet initialization, {len(train_loader.dataset)} train / {len(validation_loader.dataset)} validation; test is not loaded.", flush=True)
    for epoch_index in range(start_epoch, settings["epochs"]):
        epoch = epoch_index + 1
        epoch_started = time.perf_counter()
        head_only = epoch_index < settings["warmup_epochs"]
        phase = "head_warmup" if head_only else "full_finetune"
        set_training_stage(model, head_only)
        if active_phase != phase:
            optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                         lr=settings["head_lr"] if head_only else settings["finetune_lr"],
                                         weight_decay=settings["weight_decay"])
            if previous and previous["phase"] == phase:
                optimizer.load_state_dict(previous["optimizer_state_dict"])
            active_phase = phase
        progress = (epoch_index - settings["warmup_epochs"]) / max(1, settings["epochs"] - settings["warmup_epochs"] - 1)
        factor = settings["min_lr_factor"] + (1-settings["min_lr_factor"]) * 0.5 * (1+math.cos(math.pi * max(0, progress)))
        lr = settings["head_lr"] if head_only else settings["finetune_lr"] * factor
        for group in optimizer.param_groups:
            group["lr"] = lr
        loss_sum, correct, count = 0.0, 0, 0
        for batch_index, (images, labels, _) in enumerate(train_loader):
            images = preprocessor(images.to(device, non_blocking=True), augment=True).contiguous(memory_format=torch.channels_last)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(images)
                loss = torch.nn.functional.cross_entropy(logits, labels)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite classifier training loss.")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.item() * len(labels)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            count += len(labels)
            if (batch_index + 1) % settings["log_every"] == 0:
                print(f"Epoch {epoch}/{settings['epochs']} {phase}: {count}/{len(train_loader.dataset)}, loss={loss_sum/count:.4f}, accuracy={correct/count:.4f}", flush=True)
        metrics, predictions = evaluate_classifier(model, validation_loader, preprocessor, str(device), manifest["classes"], amp)
        score = metrics[settings["selection_metric"]]
        improved = score > best_score or (score == best_score and metrics["loss"] < best_loss)
        if improved:
            best_score, best_loss = score, metrics["loss"]
        if score > early_best + settings["min_delta"]:
            early_best, stale = score, 0
        elif not head_only:
            stale += 1
        row = {"epoch": epoch, "phase": phase, "learning_rate": lr, "train_loss": loss_sum/count,
               "train_accuracy": correct/count, "validation_loss": metrics["loss"],
               "validation_accuracy": metrics["accuracy"], "validation_macro_f1": metrics["macro_f1"],
               "seconds": time.perf_counter()-epoch_started, "best_checkpoint_updated": improved}
        history.append(row)
        payload = {"schema_version": 1, "architecture": "resnet18", "classes": manifest["classes"],
                   "class_to_idx": manifest["class_to_idx"], "manifest_fingerprint": manifest["fingerprint"],
                   "settings": settings, "pretrained_initialization": pretrained, "epoch": epoch, "phase": phase,
                   "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                   "scaler_state_dict": scaler.state_dict(), "rng_state": _rng_state(train_loader),
                   "best_score": best_score, "best_loss": best_loss, "early_best": early_best,
                   "stale_epochs": stale, "validation_metrics": metrics, "history": history,
                   "torch_version": str(torch.__version__), "selection_split": "validation"}
        save_checkpoint(weights_dir / "last.pt", payload)
        if improved:
            save_checkpoint(weights_dir / "best.pt", payload)
            write_evaluation(run_dir / "validation_best", metrics, predictions,
                             context={"epoch": epoch, "checkpoint": str(weights_dir / "best.pt"),
                                      "manifest_fingerprint": manifest["fingerprint"], "selection_split": "validation"})
        write_json(run_dir / "history.json", history)
        write_json(run_dir / "progress.json", dict(row, best_score=best_score, stale_epochs=stale,
                                                  best_checkpoint=str(weights_dir / "best.pt")))
        print(f"Epoch {epoch}: train_acc={correct/count:.4%}, val_acc={metrics['accuracy']:.4%}, val_macro_f1={metrics['macro_f1']:.6f}, {row['seconds']:.1f}s, best={improved}", flush=True)
        if stale >= settings["early_stopping_patience"] and not head_only:
            print(f"Early stopping: validation {settings['selection_metric']} did not improve significantly for {stale} epochs.", flush=True)
            break
    best = torch.load(weights_dir / "best.pt", map_location="cpu", weights_only=True)
    summary = {"status": "completed", "architecture": "resnet18", "classes": manifest["classes"],
               "initialization": pretrained, "manifest_fingerprint": manifest["fingerprint"],
               "selection_split": "validation", "selection_metric": settings["selection_metric"],
               "best_epoch": best["epoch"], "epochs_completed": history[-1]["epoch"],
               "best_validation_accuracy": best["validation_metrics"]["accuracy"],
               "best_validation_macro_f1": best["validation_metrics"]["macro_f1"],
               "best_checkpoint": str((weights_dir / "best.pt").resolve()),
               "best_checkpoint_sha256": file_sha256(weights_dir / "best.pt"),
               "last_checkpoint": str((weights_dir / "last.pt").resolve()), "test_evaluated": False,
               "train_count": len(train_loader.dataset), "validation_count": len(validation_loader.dataset),
               "test_reserved_count": sum(r["split"] == "test" for r in manifest["records"]),
               "training_seconds_this_session": time.perf_counter()-started,
               "split_limitations": manifest["limitations"]}
    write_json(run_dir / "training_summary.json", summary)
    print(f"Best classifier: {weights_dir / 'best.pt'} (epoch {best['epoch']}); test remains reserved.", flush=True)
    return summary
