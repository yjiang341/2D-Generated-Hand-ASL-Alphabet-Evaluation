"""Full-frame original and verified generated RGB data loading; no SAM or crops."""
from pathlib import Path
import hashlib
import io
import random
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from scripts.classifier.splits import resolve_source
from scripts.data.io_utils import file_sha256, json_digest, read_json, write_json


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


class HandClassificationDataset(Dataset):
    def __init__(self, records, root, cache_path=None):
        self.records = records
        self.root = Path(root)
        self.cache_path = str(cache_path) if cache_path else None
        self._cache = None

    def __len__(self):
        return len(self.records)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_cache"] = None  # each Windows spawn worker opens its own mmap
        return state

    def __getitem__(self, index):
        if self.cache_path:
            if self._cache is None:
                self._cache = np.load(self.cache_path, mmap_mode="r", allow_pickle=False)
            rgb = np.array(self._cache[index], copy=True)
        else:
            with Image.open(resolve_source(self.records[index], self.root)) as image:
                if image.size != (200, 200):
                    raise ValueError("Classifier source images must remain full 200x200 RGB images.")
                rgb = np.array(image.convert("RGB"), copy=True)
        return torch.from_numpy(rgb).permute(2, 0, 1), self.records[index]["label_index"], index


def prepare_image_cache(records, root, cache_dir, split):
    key = json_digest([(r["path"], r["sha256"]) for r in records])
    path = Path(cache_dir) / f"{split}_{key}.npy"
    metadata = path.with_suffix(".json")
    if path.is_file() and metadata.is_file():
        info = read_json(metadata)
        data = np.load(path, mmap_mode="r", allow_pickle=False)
        if info.get("key") == key and data.shape == (len(records), 200, 200, 3) and data.dtype == np.uint8:
            del data
            return path
        raise ValueError(f"Invalid classifier cache: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npy")
    data = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.uint8, shape=(len(records), 200, 200, 3))
    try:
        for index, item in enumerate(records):
            source = resolve_source(item, root)
            if file_sha256(source) != item["sha256"]:
                raise ValueError(f"Source changed since split preparation: {source}")
            with Image.open(source) as image:
                if image.size != (200, 200):
                    raise ValueError(f"Wrong source dimensions: {source}")
                data[index] = np.asarray(image.convert("RGB"))
            if (index + 1) % 5000 == 0:
                print(f"Caching {split}: {index+1}/{len(records)}", flush=True)
        data.flush()
    finally:
        del data
    temporary.replace(path)
    write_json(metadata, {"key": key, "count": len(records), "shape": [len(records), 200, 200, 3], "dtype": "uint8"})
    return path


def make_loader(manifest, split, settings, *, shuffle=False):
    records = [item for item in manifest["records"] if item["split"] == split]
    cache_path = None
    if settings["cache_images"]:
        cache_path = prepare_image_cache(records, manifest["dataset_root"], settings["cache_dir"], split)
    dataset = HandClassificationDataset(records, manifest["dataset_root"], cache_path)
    generator = torch.Generator().manual_seed(settings["train_seed"] + (0 if split == "train" else 1))
    workers = settings["num_workers"]
    loader = DataLoader(dataset, batch_size=settings["batch_size"], shuffle=shuffle,
                        num_workers=workers, pin_memory=settings["device"].startswith("cuda"),
                        persistent_workers=workers > 0, worker_init_fn=seed_worker, generator=generator)
    return loader


class GeneratedClassificationDataset(Dataset):
    """Read raw generated PNGs only after checking their saved identity and hash."""

    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        raw = Path(row["generated_image"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["generated_sha256"]:
            raise ValueError(f"Generated image changed at inference: {row['sample_id']}")
        with Image.open(io.BytesIO(raw)) as image:
            if image.size != (256, 256) or image.mode != "RGB":
                raise ValueError(f"Expected raw 256x256 RGB: {row['sample_id']}")
            if (image.info.get("target_sample_id") != row["sample_id"]
                    or image.info.get("input_fingerprint") != row["input_fingerprint"]):
                raise ValueError(f"Raw PNG identity receipt differs: {row['sample_id']}")
            rgb = np.array(image, copy=True)
        return torch.from_numpy(rgb).permute(2, 0, 1), row["label_index"], index


def make_generated_loader(records, settings, options):
    return DataLoader(GeneratedClassificationDataset(records), batch_size=options["batch_size"], shuffle=False,
                      num_workers=options["num_workers"], pin_memory=settings["device"].startswith("cuda"),
                      persistent_workers=False, generator=torch.Generator().manual_seed(0))


class ImagePreprocessor(torch.nn.Module):
    """Resize the complete frame on the inference device; augment train only."""
    def __init__(self, size, mean, std, brightness=0.0, contrast=0.0):
        super().__init__()
        self.size = size
        self.brightness = brightness
        self.contrast = contrast
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32)[None, :, None, None])
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32)[None, :, None, None])

    def forward(self, images, augment=False):
        pixels = images.float() / 255.0
        pixels = torch.nn.functional.interpolate(pixels, size=(self.size, self.size), mode="bilinear",
                                                  align_corners=False, antialias=True)
        if augment:
            shape = (len(pixels), 1, 1, 1)
            if self.brightness:
                pixels = pixels * (1 + (torch.rand(shape, device=pixels.device) * 2 - 1) * self.brightness)
            if self.contrast:
                average = pixels.mean(dim=(1, 2, 3), keepdim=True)
                pixels = average + (pixels - average) * (1 + (torch.rand(shape, device=pixels.device) * 2 - 1) * self.contrast)
            pixels = pixels.clamp(0, 1)
        return (pixels - self.mean) / self.std


def make_preprocessor(settings):
    return ImagePreprocessor(settings["image_size"], settings["normalize_mean"], settings["normalize_std"],
                             settings["brightness"], settings["contrast"]).to(settings["device"])
