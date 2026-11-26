"""Project package and writable, project-scoped dependency caches."""
import os as _os
from pathlib import Path as _Path

_root = _Path(__file__).resolve().parent.parent
for _name, _relative in (
    ("MPLCONFIGDIR", ".cache/matplotlib"),
    ("HF_HOME", "weights/.cache/huggingface"),
    ("TORCH_HOME", "weights/.cache/torch"),
):
    if _name not in _os.environ:
        _directory = _root / _relative
        _directory.mkdir(parents=True, exist_ok=True)
        _os.environ[_name] = str(_directory)
