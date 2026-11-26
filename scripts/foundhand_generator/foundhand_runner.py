"""FoundHand inference with fixed RGB/pose conditioning; segmentation is prepared externally."""
from pathlib import Path
import __main__
import gc
import sys
import time
import numpy as np
import torch
import scripts.config as cfg
from diffusers import DPMSolverMultistepScheduler

if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


class FoundHandRunner:
    IMAGE_SIZE = (256, 256)
    LATENT_SIZE = (32, 32)
    LATENT_DIM = 4
    LATENT_SCALING_FACTOR = 0.18215

    def __init__(self, repo_dir: Path, weights_dir: Path, device=cfg.DEVICE,
                 sampling_steps=cfg.SAMPLING_STEPS, cfg_scale=cfg.CFG_SCALE):
        self.repo_dir = Path(repo_dir).resolve()
        self.weights_dir = Path(weights_dir).resolve()
        self.device = torch.device(device)
        if isinstance(sampling_steps, bool) or not isinstance(sampling_steps, int) or not 1 <= sampling_steps <= 1000:
            raise ValueError("sampling_steps must be an integer within 1..1000.")
        if not np.isfinite(cfg_scale) or cfg_scale < 0:
            raise ValueError("cfg_scale must be finite and nonnegative.")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        self.sampling_steps = sampling_steps
        self.cfg_scale = cfg_scale
        self.model = None
        self.autoencoder = None
        self.clear_reference()
        checkpoint_path = self.weights_dir / "DINO_EMA_11M_b50_lr1e-5_epoch6_step320k.ckpt"
        vae_path = self.weights_dir / "vae-ft-mse-840000-ema-pruned.ckpt"
        for path in (checkpoint_path, vae_path):
            if not path.is_file():
                raise FileNotFoundError(f"Required weight not found: {path}")
        if not (self.repo_dir / "models").is_dir():
            raise FileNotFoundError(f"FoundHand model source not found: {self.repo_dir}")
        if str(self.repo_dir) not in sys.path:
            sys.path.insert(0, str(self.repo_dir))
        from diffusion import create_diffusion
        from models import vit, vqvae
        diffusion = create_diffusion("")
        if diffusion.model_mean_type.name != "EPSILON" or getattr(diffusion, "rescale_timesteps", False):
            raise RuntimeError("Expected unscaled epsilon-prediction training diffusion.")
        betas = np.asarray(diffusion.betas, dtype=np.float64)
        if not np.array_equal(np.asarray(getattr(diffusion, "timestep_map", np.arange(len(betas)))), np.arange(len(betas))):
            raise RuntimeError("Expected the complete unrespaced beta schedule.")
        self.scheduler = DPMSolverMultistepScheduler(num_train_timesteps=len(betas), trained_betas=betas,
            prediction_type="epsilon", algorithm_type="dpmsolver++", solver_order=2,
            solver_type="midpoint", thresholding=False, use_karras_sigmas=False)
        if not hasattr(__main__, "HandDiffOpts"):
            __main__.HandDiffOpts = type("HandDiffOpts", (), {})
        self.load_info = {"checkpoint_loading": "CPU_mmap_inference_weights_only",
                          "segmentation_owner": "external_reference_preparation",
                          "reference_segmentation_used": False, "reference_compatibility_channel": "all_ones"}
        try:
            print("Loading FoundHand EMA weights (CPU mmap -> inference device)...", flush=True)
            self.model, extra = self._load_inference_model(
                lambda: vit.DiT_XL_2(input_size=32, latent_dim=4, in_channels=47, learn_sigma=True),
                checkpoint_path, "ema_state_dict")
            self.load_info["foundhand_extra_keys"] = extra
            print("Loading VAE weights...", flush=True)
            self.autoencoder, extra = self._load_inference_model(
                lambda: vqvae.create_model(3, 3, 4), vae_path, "state_dict", strip_prefix="first_stage_model.")
            self.load_info["vae_extra_keys"] = extra
        except Exception:
            self.close()
            raise

    def _load_inference_model(self, factory, path, state_key, strip_prefix=""):
        # Checkpoints include optimizer/training state. Never map all of it to CUDA.
        with torch.device("meta"):
            model = factory()
        checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
        state = checkpoint.get(state_key)
        if not isinstance(state, dict):
            raise ValueError(f"Checkpoint is missing {state_key}: {path}")
        if strip_prefix:
            state = {key.removeprefix(strip_prefix): value for key, value in state.items()}
        incompatible = model.load_state_dict(state, strict=False, assign=True)
        if incompatible.missing_keys:
            raise RuntimeError(f"Missing inference weights in {path.name}: {incompatible.missing_keys}")
        extras = list(incompatible.unexpected_keys)
        del state, checkpoint
        gc.collect()
        return model.eval().requires_grad_(False).to(device=self.device, dtype=torch.float32), extras

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _validate_image(self, image_rgb):
        if not isinstance(image_rgb, np.ndarray) or image_rgb.dtype != np.uint8 or image_rgb.shape != (256, 256, 3):
            raise ValueError("Expected full uint8 RGB with shape 256x256x3.")

    def _validate_keypoints(self, keypoints):
        points = np.asarray(keypoints, dtype=np.float32)
        if points.shape != (42, 2) or not np.isfinite(points).all():
            raise ValueError("Expected finite 42x2 FoundHand pixel keypoints.")
        if np.any(points < 0) or np.any(points > np.asarray(self.IMAGE_SIZE)):
            raise ValueError("Keypoints lie outside model image coordinates.")
        return points

    def _prepare_heatmaps(self, points, heatmaps=None):
        from scripts.foundhand_generator.foundhand_adapter import to_foundhand_heatmaps
        expected = to_foundhand_heatmaps(points, self.IMAGE_SIZE, self.LATENT_SIZE)
        if heatmaps is not None:
            supplied = np.asarray(heatmaps, dtype=np.float32)
            if supplied.shape != expected.shape or not np.isfinite(supplied).all() or not np.allclose(supplied, expected, rtol=1e-5, atol=1e-7):
                raise ValueError("Saved heatmaps do not match the supplied keypoints and full-image geometry.")
            expected = supplied
        return torch.as_tensor(expected, dtype=torch.float32, device=self.device)[None]

    def _make_heatmaps(self, keypoints):
        return self._prepare_heatmaps(self._validate_keypoints(keypoints))

    @torch.inference_mode()
    def set_reference(self, image_rgb, keypoints, seed=cfg.RANDOM_SEED, *, heatmaps=None, reference_mask=None):
        self._validate_image(image_rgb)
        points = self._validate_keypoints(keypoints)
        if not np.any(points):
            raise ValueError("The reference has no hand keypoints.")
        mask = None
        if reference_mask is not None:
            mask = np.asarray(reference_mask)
            if mask.shape != (256, 256) or not np.isin(mask, [0, 1]).all():
                raise ValueError("Expected a binary 256x256 reference mask.")
            mask = mask.astype(bool)
            if not mask.any() or mask.all():
                raise ValueError("Reference mask must contain both hand and background pixels.")
            if not np.all(image_rgb[~mask] == 255):
                raise ValueError("Reference background must be white outside the supplied mask.")
        self.clear_reference()
        image = torch.from_numpy(np.ascontiguousarray(image_rgb)).permute(2, 0, 1)[None].float().to(self.device)
        image = image / 127.5 - 1.0
        pose = self._prepare_heatmaps(points, heatmaps)
        devices = [] if self.device.type != "cuda" else [self.device.index if self.device.index is not None else torch.cuda.current_device()]
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            latent = self.LATENT_SCALING_FACTOR * self.autoencoder.encode(image).sample()
        if tuple(latent.shape) != (1, 4, 32, 32) or not torch.isfinite(latent).all():
            raise RuntimeError("VAE produced invalid reference latents.")
        if mask is None:
            spatial_condition = torch.ones((1, 1, 32, 32), dtype=torch.float32, device=self.device)
        else:
            import cv2 as cv
            resized_mask = cv.resize(mask.astype(np.uint8), self.LATENT_SIZE, interpolation=cv.INTER_NEAREST)
            spatial_condition = torch.as_tensor(resized_mask, dtype=torch.float32, device=self.device)[None, None]
        self.ref_cond = torch.cat([latent, pose, spatial_condition], dim=1)
        self.reference_image = image_rgb.copy()
        self.reference_condition_info = {"type": "white_reference" if mask is not None else "full_image",
            "segmentation_used": mask is not None, "generated_segmentation_used": False,
            "truth_segmentation_used": False,
            "compatibility_channel": "reference_hand_mask" if mask is not None else "all_ones", "latent_scale": 0.18215}
        if hasattr(self, "load_info"):
            self.load_info.update(reference_segmentation_used=mask is not None,
                                  reference_compatibility_channel=self.reference_condition_info["compatibility_channel"])
        return dict(self.reference_condition_info)

    def clear_reference(self):
        self.ref_cond = None
        self.reference_image = None
        self.reference_condition_info = {}

    def close(self):
        self.clear_reference()
        self.model = None
        self.autoencoder = None
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def generate(self, target_keypoints: np.ndarray, seed: int = cfg.RANDOM_SEED, *, heatmaps=None) -> np.ndarray:
        """Generate one RGB image with precise stage-level timing diagnostics."""
        if self.ref_cond is None:
            raise RuntimeError("Call set_reference() before generate().")

        total_start = time.perf_counter()

        # 1. Conditioning preparation
        points = self._validate_keypoints(target_keypoints)
        if not np.any(points):
            raise ValueError("The target has no valid hand keypoints.")
        heatmaps = self._prepare_heatmaps(points, heatmaps)
        target_cond = torch.cat(
            [heatmaps, torch.zeros_like(heatmaps[:, :1])], dim=1
        )

        generator = torch.Generator(device=self.device).manual_seed(seed)
        noise = torch.randn(
            (1, self.LATENT_DIM, *self.LATENT_SIZE),
            device=self.device,
            generator=generator,
        )
        noise = torch.cat([noise, noise], dim=0)

        nvs = torch.zeros(1, dtype=torch.int, device=self.device)
        model_kwargs = {
            "target_cond": torch.cat(
                [target_cond, torch.zeros_like(target_cond)], dim=0
            ),
            "ref_cond": torch.cat(
                [self.ref_cond, torch.zeros_like(self.ref_cond)], dim=0
            ),
            "nvs": torch.cat([nvs, 2 * torch.ones_like(nvs)], dim=0),
            "cfg_scale": self.cfg_scale,
        }

        # 2. Diffusion Sampling stage executed in pure FP32 with TF32 matrix multiplication
        self._sync()
        diff_start = time.perf_counter()

        self.scheduler.set_timesteps(
            self.sampling_steps,
            device=self.device,
        )

        # Reuse the initial noise already generated from this target's seed.
        latents = noise[:1].clone()
        latents = latents * self.scheduler.init_noise_sigma

        for t in self.scheduler.timesteps:
            latent_model_input = torch.cat(
                [latents, latents], dim=0
            )
            latent_model_input = self.scheduler.scale_model_input(
                latent_model_input, t
            )
            t_tensor = t.to(self.device).reshape(1).expand(2)

            # Keep the existing FoundHand CFG implementation and conditions.
            model_out = self.model.forward_with_cfg(
                latent_model_input,
                t_tensor,
                **model_kwargs,
            )

            expected_shape = (
                2,
                2 * self.LATENT_DIM,
                *self.LATENT_SIZE,
            )
            if tuple(model_out.shape) != expected_shape:
                raise RuntimeError(
                    f"Unexpected FoundHand output shape: {model_out.shape}"
                )

            # The first channels contain epsilon; the remaining channels
            # contain learned variance, unused by this deterministic ODE solver.
            noise_pred = model_out[:1, :self.LATENT_DIM]

            latents = self.scheduler.step(
                model_output=noise_pred,
                timestep=t,
                sample=latents,
            ).prev_sample

        if not torch.isfinite(latents).all():
            raise RuntimeError("DPM-Solver++ produced non-finite latents.")

        samples = latents

        self._sync()
        diff_duration = time.perf_counter() - diff_start

        # 3. VAE Decoding stage executed in float32
        vae_start = time.perf_counter()

        samples = samples.to(dtype=torch.float32)
        decoded = self.autoencoder.decode(
            samples / self.LATENT_SCALING_FACTOR
        )
        decoded = torch.clamp(decoded, min=-1.0, max=1.0)
        image = decoded[0].permute(1, 2, 0).cpu().numpy()
        output_image = np.clip((image + 1.0) * 127.5, 0, 255).astype(np.uint8)

        self._sync()
        vae_duration = time.perf_counter() - vae_start
        total_duration = time.perf_counter() - total_start

        # Print structured latency breakdown
        print(
            f"\n[Timing Benchmark] "
            f"Diffusion ({self.sampling_steps} steps): {diff_duration:.3f}s ({diff_duration * 1000:.1f}ms) | "
            f"VAE Decode: {vae_duration:.3f}s ({vae_duration * 1000:.1f}ms) | "
            f"Total Generate: {total_duration:.3f}s ({total_duration * 1000:.1f}ms)"
        )

        return output_image
