# Environment and dependencies

The current tested environment is Python 3.12 on Windows with NVIDIA CUDA 12.1. Use the project's `.venv/Scripts/python.exe` for installation and commands; a different virtual environment in the parent folder may use another Python version. Configuration defaults are in `scripts/config.py`.

## Set up a fresh checkout

From the project root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cu121 -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-deps https://github.com/ChaoningZhang/MobileSAM/archive/f706ad9c4eb7f219c00d9050e46328518ffb65d2.zip
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
```

`setup.py` installs the project's Python packages and the `hand-test` command but does not read `requirements.txt`. Install dependencies from that file first, then install the local package. The current PyTorch pins include CUDA 12.1 wheels, so the same requirements file is not a macOS or CPU-only recipe. MobileSAM is not on PyPI; the command above installs commit `f706ad9c` (the version used here). A local copy in `third_party/MobileSAM` can be installed instead with `pip install --no-deps .\third_party\MobileSAM`. `diffusers` is installed through `requirements.txt`; DPM-Solver has no separate checkpoint.

## Model files

| Path | Source | SHA256 |
| --- | --- | --- |
| `models/hand_landmarker.task` | https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task | `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1` |
| `weights/mobile_sam.pt` | https://raw.githubusercontent.com/ChaoningZhang/MobileSAM/master/weights/mobile_sam.pt | `6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f` |
| `weights/vae-ft-mse-840000-ema-pruned.ckpt` | https://huggingface.co/stabilityai/sd-vae-ft-mse-original/resolve/main/vae-ft-mse-840000-ema-pruned.ckpt | `c6a580b13a5bc05a5e16e4dbb80608ff2ec251a162311590c1f34c013d7f3dab` |
| `weights/DINO_EMA_11M_b50_lr1e-5_epoch6_step320k.ckpt` | FoundHand release (Google Drive file `1AR08bpX5Ync7VykXq-S7ww8YIbRihVMD`) | `66434caf4ed380b284d825ae1e768154bbea9fca1bdd2f6399eca17d6c9162d7` |
| `weights/pretrained/resnet18-f37072fd.pth` | Downloaded automatically by classifier training (torchvision `IMAGENET1K_V1`) | prefix `f37072fd` |

This project's trained A-Z classifier weights (`weights/classifiers/`) must be trained locally. These model files, datasets, and the local environment are excluded from GitHub.

## Common commands

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m scripts.main --help
```

If `pip` is not found as a shell command, use `.\.venv\Scripts\python.exe -m pip` so packages install into the intended environment. A dependency check does not prove that FoundHand inference will run; the requested checkpoints, dataset paths, and GPU memory must also be available. Check the interpreter version before reusing an existing `.venv`.
