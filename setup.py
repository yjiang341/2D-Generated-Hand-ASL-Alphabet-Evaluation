from pathlib import Path

from setuptools import find_packages, setup


ROOT = Path(__file__).resolve().parent

# Third-party dependencies are pinned in requirements.txt (CUDA wheels need an
# extra index URL), so this file only installs the project's own packages:
#   pip install --no-deps -e .
setup(
    name="hand-test",
    version="0.1.0",
    description="Static hand image generation with MediaPipe + FoundHand and A-Z classifier evaluation",
    long_description=(ROOT / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    license="GPL-3.0-only",
    python_requires=">=3.12,<3.13",
    packages=find_packages(include=("scripts", "scripts.*", "models", "diffusion")),
    entry_points={"console_scripts": ["hand-test=scripts.main:main"]},
)
