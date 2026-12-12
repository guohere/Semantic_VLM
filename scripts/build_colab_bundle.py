"""Package clean source files into semantic_vlm_bundle.zip for 1-click Colab upload."""

from __future__ import annotations

from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]

INCLUDE_FILES = [
    "pyproject.toml",
    "requirements.txt",
    "README.md",
]
INCLUDE_DIRS = [
    "configs",
    "src",
    "scripts",
    "tests",
]
SKIP_PARTS = {"__pycache__", ".pytest_cache", ".egg-info"}


def build_bundle(output_zip: Path = ROOT / "semantic_vlm_bundle.zip") -> Path:
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in INCLUDE_FILES:
            p = ROOT / rel
            if p.exists():
                zf.write(p, arcname=rel)
        for d in INCLUDE_DIRS:
            base = ROOT / d
            if not base.exists():
                continue
            for f in sorted(base.rglob("*")):
                if f.is_file() and not any(part in SKIP_PARTS or part.endswith(".egg-info") for part in f.parts):
                    zf.write(f, arcname=f.relative_to(ROOT).as_posix())
    return output_zip


if __name__ == "__main__":
    out = build_bundle()
    size_kb = out.stat().st_size / 1024.0
    print(f"Created Colab upload bundle -> {out} ({size_kb:.1f} KB)")
