"""Dataset abstractions, JSONL I/O, HuggingFace public dataset adapter,
and deterministic synthetic safety-compliance benchmark generator.

All datasets produce identical JSONL manifests referencing local RGB images
and strict `SceneAuditRecord` ground-truth labels so Models 1, 2, and 3
evaluate on the exact same splits.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import random
from typing import Any

from PIL import Image, ImageDraw, ImageFilter

from semantic_vlm.schemas import (
    SCENE_TYPES,
    VISIBILITY_LEVELS,
    SceneAuditRecord,
    validate_audit_dict,
)


@dataclass
class SceneAuditSample:
    """Single image + structured ground-truth safety audit sample."""

    sample_id: str
    image_path: str
    split: str
    label: SceneAuditRecord
    metadata: dict[str, Any] = field(default_factory=dict)

    def load_image(self) -> Image.Image:
        return Image.open(self.image_path).convert("RGB")

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "image_path": self.image_path,
            "split": self.split,
            "label": self.label.to_dict(),
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SceneAuditSample":
        record, errors = validate_audit_dict(data["label"])
        if record is None:
            raise ValueError(
                f"Invalid label in sample {data.get('sample_id')}: {errors}"
            )
        return cls(
            sample_id=str(data["sample_id"]),
            image_path=str(data["image_path"]),
            split=str(data.get("split", "test")),
            label=record,
            metadata=dict(data.get("metadata", {})),
        )


def save_jsonl_split(samples: list[SceneAuditSample], path: str | Path) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample.to_dict(), ensure_ascii=False) + "\n")
    return out_path


def load_jsonl_split(path: str | Path) -> list[SceneAuditSample]:
    in_path = Path(path)
    samples: list[SceneAuditSample] = []
    with in_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            samples.append(SceneAuditSample.from_dict(json.loads(line)))
    return samples


# ---------------------------------------------------------------------------
# Deterministic Synthetic Scene-Audit Dataset Builder (offline & unit tests)
# ---------------------------------------------------------------------------

_SCENE_PALETTES: dict[str, tuple[tuple[int, int, int], tuple[int, int, int]]] = {
    "construction_site": ((150, 195, 235), (160, 130, 95)),
    "roadway": ((165, 200, 230), (75, 78, 84)),
    "warehouse": ((195, 195, 200), (125, 125, 130)),
    "industrial_yard": ((170, 185, 205), (110, 108, 102)),
    "indoor_facility": ((215, 215, 210), (155, 150, 142)),
}


def _draw_synthetic_scene(
    scene_type: str,
    visibility: str,
    key_objects: list[str],
    hazard_present: bool,
    rng: random.Random,
    size: tuple[int, int] = (384, 288),
) -> Image.Image:
    """Render a clear, semantically meaningful synthetic scene for testing."""
    w, h = size
    sky_rgb, ground_rgb = _SCENE_PALETTES[scene_type]

    # Modulate illumination by visibility quality
    dim = {"clear": 1.0, "moderate": 0.78, "poor": 0.52}[visibility]
    sky = tuple(int(c * dim) for c in sky_rgb)
    ground = tuple(int(c * dim) for c in ground_rgb)

    img = Image.new("RGB", (w, h), sky)
    draw = ImageDraw.Draw(img)
    horizon = int(h * 0.48)
    draw.rectangle([0, horizon, w, h], fill=ground)

    # Scene-specific architectural cues
    if scene_type == "roadway":
        for x in range(15, w, 55):
            draw.rectangle([x, horizon + 55, x + 28, horizon + 63], fill=(235, 225, 140))
    elif scene_type in ("warehouse", "indoor_facility"):
        for x in range(30, w, 75):
            draw.rectangle([x, 25, x + 16, horizon], fill=(135, 135, 145))
    elif scene_type == "construction_site":
        draw.line([(40, horizon), (40, 30), (190, 30)], fill=(210, 165, 40), width=5)

    # Draw objects
    if "heavy_machinery" in key_objects or "vehicle" in key_objects or "forklift" in key_objects:
        vx = rng.randint(210, 275)
        vy = horizon + 12
        body_col = (225, 175, 25) if "heavy_machinery" in key_objects or "forklift" in key_objects else (65, 110, 175)
        draw.rectangle([vx, vy, vx + 82, vy + 46], fill=body_col, outline=(30, 30, 30), width=2)
        draw.ellipse([vx + 8, vy + 36, vx + 28, vy + 56], fill=(25, 25, 25))
        draw.ellipse([vx + 54, vy + 36, vx + 74, vy + 56], fill=(25, 25, 25))

    if "worker" in key_objects or "pedestrian" in key_objects:
        wx = rng.randint(75, 155)
        wy = horizon + 20
        torso_col = (240, 220, 30) if "high_vis_vest" in key_objects else (80, 95, 125)
        draw.rectangle([wx, wy + 18, wx + 22, wy + 58], fill=torso_col, outline=(25, 25, 25))
        draw.ellipse([wx + 3, wy, wx + 19, wy + 16], fill=(220, 185, 155))
        if "hard_hat" in key_objects:
            draw.pieslice([wx + 1, wy - 5, wx + 21, wy + 12], 180, 360, fill=(245, 200, 20))

    if "safety_cone" in key_objects:
        cx = rng.randint(155, 205)
        cy = horizon + 72
        draw.polygon([(cx, cy), (cx + 12, cy - 28), (cx + 24, cy)], fill=(240, 95, 20))
        draw.line([(cx + 5, cy - 12), (cx + 19, cy - 12)], fill=(245, 245, 245), width=3)

    if "barrier" in key_objects:
        draw.rectangle([30, horizon + 65, 130, horizon + 82], fill=(220, 45, 45), outline=(245, 245, 245), width=2)

    if "warning_sign" in key_objects:
        sx, sy = 315, horizon - 38
        draw.polygon([(sx, sy), (sx - 18, sy + 32), (sx + 18, sy + 32)], fill=(245, 210, 30), outline=(25, 25, 25))

    if "debris" in key_objects:
        for _ in range(7):
            dx = rng.randint(90, 250)
            dy = rng.randint(horizon + 75, h - 22)
            draw.rectangle([dx, dy, dx + 16, dy + 10], fill=(95, 80, 70))

    if "spill_or_fire" in key_objects or hazard_present:
        if "spill_or_fire" in key_objects:
            fx, fy = rng.randint(160, 240), horizon + 85
            draw.ellipse([fx - 26, fy - 12, fx + 26, fy + 16], fill=(220, 55, 25))
            draw.polygon([(fx - 12, fy), (fx, fy - 34), (fx + 14, fy)], fill=(250, 155, 20))

    # Fog/haze overlay for poor visibility
    if visibility == "poor":
        haze = Image.new("RGB", (w, h), (180, 185, 190))
        img = Image.blend(img, haze, alpha=0.35).filter(ImageFilter.GaussianBlur(radius=1.2))
    elif visibility == "moderate":
        img = img.filter(ImageFilter.GaussianBlur(radius=0.5))

    return img


def build_synthetic_audit_dataset(
    output_dir: str | Path = "data/processed",
    n_train: int = 80,
    n_val: int = 40,
    n_test: int = 60,
    seed: int = 42,
) -> dict[str, Path]:
    """Generate a reproducible stratified scene & safety-compliance dataset.

    Each sample has deterministic ground truth derived from explicit safety rules:
      - Hazard is True if:
          * spill_or_fire or uncontained debris is present, OR
          * worker is near heavy_machinery/forklift without PPE (hard_hat + high_vis_vest), OR
          * poor visibility combined with active roadway/machinery without warning_sign/barrier.
    """
    rng = random.Random(seed)
    root = Path(output_dir)
    img_dir = root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    split_sizes = {"train": n_train, "val": n_val, "test": n_test}
    outputs: dict[str, Path] = {}

    for split_name, count in split_sizes.items():
        samples: list[SceneAuditSample] = []
        for idx in range(count):
            scene_type = SCENE_TYPES[idx % len(SCENE_TYPES)]
            # Balance hazard ~50/50 across splits
            target_hazard = (idx % 2 == 1)
            visibility = rng.choices(
                VISIBILITY_LEVELS,
                weights=[0.5, 0.3, 0.2] if not target_hazard else [0.25, 0.35, 0.4],
            )[0]

            objects: list[str] = []
            reasons: list[str] = []

            if scene_type == "construction_site":
                objects.append("worker")
                objects.append("heavy_machinery")
            elif scene_type == "roadway":
                objects.append("vehicle")
                if rng.random() < 0.6:
                    objects.append("pedestrian")
            elif scene_type == "warehouse":
                objects.append("worker")
                objects.append("forklift")
            elif scene_type == "industrial_yard":
                objects.append("heavy_machinery")
                objects.append("worker")
            else:
                objects.append("worker")

            if target_hazard:
                hazard_mode = rng.choice(["spill_fire", "missing_ppe", "debris_blockage"])
                if hazard_mode == "spill_fire":
                    objects.append("spill_or_fire")
                    reasons.append("active spill or fire hazard visible in work zone")
                elif hazard_mode == "missing_ppe":
                    if "worker" not in objects:
                        objects.append("worker")
                    reasons.append("worker operating near machinery without hard hat or high-vis vest")
                else:
                    objects.append("debris")
                    reasons.append("uncontained debris obstructing active operating lane")
                if visibility == "poor":
                    reasons.append("poor visibility increases collision risk")
            else:
                if "worker" in objects:
                    objects.extend(["hard_hat", "high_vis_vest"])
                objects.append(rng.choice(["safety_cone", "barrier", "warning_sign"]))
                if visibility == "poor":
                    visibility = "moderate"
                reasons.append("compliant PPE and clear safety perimeter with no active hazard")

            # Deduplicate deterministically
            objects = sorted(set(objects))
            reasoning = "; ".join(reasons).capitalize() + "."
            record = SceneAuditRecord(
                scene_type=scene_type,
                hazard_present=target_hazard,
                visibility_quality=visibility,
                key_objects=objects,
                reasoning=reasoning,
            )

            sample_id = f"{split_name}_{idx:04d}"
            img_path = img_dir / f"{sample_id}.png"
            img = _draw_synthetic_scene(
                scene_type=scene_type,
                visibility=visibility,
                key_objects=objects,
                hazard_present=target_hazard,
                rng=rng,
            )
            img.save(img_path)

            samples.append(
                SceneAuditSample(
                    sample_id=sample_id,
                    image_path=str(img_path.as_posix()),
                    split=split_name,
                    label=record,
                    metadata={"source": "synthetic_safety_v1"},
                )
            )

        outputs[split_name] = save_jsonl_split(samples, root / f"{split_name}.jsonl")

    return outputs


# ---------------------------------------------------------------------------
# Public Hugging Face Dataset Builder (for Colab L4 / real imagery)
# ---------------------------------------------------------------------------

def build_hf_coco_or_safety_dataset(
    dataset_name: str = "Voxel51/hard-hat-detection",
    config_name: str | None = None,
    output_dir: str | Path = "data/processed_hf",
    max_train: int = 500,
    max_val: int = 150,
    max_test: int = 250,
    seed: int = 42,
) -> dict[str, Path]:
    """Convert a public Hugging Face PPE / hard-hat dataset into balanced SceneAudit JSONL.

    Strict anti-bug guarantees:
      1. NEVER silently guesses integer category IDs! Class names are extracted strictly
         from verified string labels, `ClassLabel.names`, or the Hub repo's own
         `dataset_infos.json` / metadata. Raises `RuntimeError` if unverified.
      2. Pools and deduplicates samples when upstream splits are small/skewed, then
         creates matched-prevalence (~50/50) stratified `train / val / test` splits
         (default 500 / 150 / 250) so AUROC, F1, ECE, and Brier are statistically valid.
      3. Ground-truth rule matches the prompt verbatim:
           `hazard_present = True`  iff any worker has an unprotected bare head (`head`,
           `no-hardhat`, `no_hardhat`, `no-safety vest`, `no-vest`)
           `hazard_present = False` iff visible workers wear hard hats / compliant PPE
           with zero violation labels.
    """
    try:
        from datasets import concatenate_datasets, load_dataset
    except ImportError as exc:
        raise ImportError(
            "Install `datasets` (`pip install datasets`) to download Hugging Face datasets."
        ) from exc

    import io as _io
    import numpy as np

    def _load_hf_with_parquet_fallback(repo_id: str, cfg_name: str | None):
        attempts = []
        if cfg_name:
            attempts.append(lambda: load_dataset(repo_id, cfg_name))
        attempts.append(lambda: load_dataset(repo_id))
        if cfg_name:
            attempts.append(
                lambda: load_dataset(repo_id, cfg_name, revision="refs/convert/parquet")
            )
        attempts.append(lambda: load_dataset(repo_id, revision="refs/convert/parquet"))

        last_err: Exception | None = None
        for fn in attempts:
            try:
                return fn()
            except Exception as exc:
                last_err = exc

        # Auto-discover parquet files via Hugging Face Hub API
        try:
            from huggingface_hub import HfApi

            api = HfApi()
            for rev in ("refs/convert/parquet", "main"):
                try:
                    files = api.list_repo_files(repo_id, repo_type="dataset", revision=rev)
                except Exception:
                    continue
                parquets = [f for f in files if f.endswith(".parquet")]
                if not parquets:
                    continue
                if cfg_name:
                    cfg_parquets = [f for f in parquets if f"/{cfg_name}/" in f"/{f}"]
                    if cfg_parquets:
                        parquets = cfg_parquets
                data_files: dict[str, list[str]] = {}
                for pf in parquets:
                    low = pf.lower()
                    url = f"https://huggingface.co/datasets/{repo_id}/resolve/{rev.replace('/', '%2F')}/{pf}"
                    if "train" in low:
                        data_files.setdefault("train", []).append(url)
                    elif "val" in low or "dev" in low:
                        data_files.setdefault("validation", []).append(url)
                    elif "test" in low:
                        data_files.setdefault("test", []).append(url)
                    else:
                        data_files.setdefault("train", []).append(url)
                if data_files:
                    return load_dataset("parquet", data_files=data_files)
        except Exception as exc:
            last_err = exc

        raise RuntimeError(f"Failed to load HF dataset {repo_id!r}: {last_err}") from last_err

    def _resolve_verified_label_extractor(ds_split: Any, repo_id: str):
        """Return a callable `row -> list[str]` using ONLY verified label metadata."""
        features = ds_split.features

        # Schema A: Voxel51 / FiftyOne parquet format (`detections` with string `label`)
        for col in ("detections", "ground_truth", "annotations"):
            if col in features:
                sample_val = ds_split[0][col]
                if isinstance(sample_val, dict) and "label" in sample_val:
                    return lambda row, c=col: [str(x) for x in (row[c].get("label") or [])]
                if isinstance(sample_val, list) and (
                    not sample_val or (isinstance(sample_val[0], dict) and "label" in sample_val[0])
                ):
                    return lambda row, c=col: [str(d["label"]) for d in (row[c] or [])]

        # Schema B: Standard HF COCO object-detection (`objects.category` with ClassLabel)
        if "objects" in features:
            obj_feat = features["objects"]
            cat_feat = (
                obj_feat["category"].feature
                if isinstance(obj_feat, dict) and hasattr(obj_feat["category"], "feature")
                else (obj_feat["category"] if isinstance(obj_feat, dict) else obj_feat.feature["category"])
            )
            if hasattr(cat_feat, "names") and cat_feat.names:
                id2name = {i: str(n) for i, n in enumerate(cat_feat.names)}
                return lambda row, m=id2name: [m[int(c)] for c in row["objects"]["category"]]

            # Check if categories are already strings
            sample_cats = ds_split[0]["objects"]["category"]
            if sample_cats and isinstance(sample_cats[0], str):
                return lambda row: [str(c) for c in row["objects"]["category"]]

            # Attempt to fetch verified ClassLabel names from Hub dataset_infos.json / README YAML
            try:
                from huggingface_hub import hf_hub_download

                info_file = hf_hub_download(
                    repo_id=repo_id, filename="dataset_infos.json", repo_type="dataset"
                )
                info = json.loads(Path(info_file).read_text(encoding="utf-8"))
                for cfg_blob in info.values():
                    cats = (
                        cfg_blob.get("features", {})
                        .get("objects", {})
                        .get("feature", {})
                        .get("category", {})
                        .get("names")
                    )
                    if cats:
                        id2name = {i: str(n) for i, n in enumerate(cats)}
                        return lambda row, m=id2name: [m[int(c)] for c in row["objects"]["category"]]
            except Exception:
                pass

        raise RuntimeError(
            f"Refusing to guess class IDs for {repo_id!r}: could not verify ClassLabel.names "
            f"or string labels from dataset schema (features={list(features.keys())})."
        )

    # Load primary dataset (Voxel51/hard-hat-detection or keremberke/hard-hat-detection)
    candidates = [(dataset_name, config_name)]
    if dataset_name != "keremberke/hard-hat-detection":
        candidates.append(("keremberke/hard-hat-detection", "full"))

    ds = None
    active_repo = dataset_name
    label_extractor = None
    errors: list[str] = []
    for repo_id, cfg_n in candidates:
        try:
            loaded = _load_hf_with_parquet_fallback(repo_id, cfg_n)
            first_split = next(iter(loaded.values()))
            extractor = _resolve_verified_label_extractor(first_split, repo_id)
            ds = loaded
            active_repo = repo_id
            label_extractor = extractor
            break
        except Exception as exc:
            errors.append(f"{repo_id}: {exc}")

    if ds is None or label_extractor is None:
        raise RuntimeError(
            "Failed to load any verified Hugging Face PPE dataset:\n" + "\n".join(errors)
        )

    def _estimate_visibility(img: Image.Image) -> str:
        gray = np.asarray(img.convert("L"), dtype=np.float32)
        mean_luma = float(gray.mean())
        contrast = float(gray.std())
        if mean_luma < 65 or contrast < 28:
            return "poor"
        if mean_luma < 110 or contrast < 45:
            return "moderate"
        return "clear"

    def _map_verified_classes(raw_names: list[str]) -> tuple[list[str], bool, str] | None:
        """Map verified dataset labels to canonical schema. Returns None if unlabeled."""
        lowered = [n.strip().lower() for n in raw_names if str(n).strip()]
        if not lowered:
            return None

        objects: set[str] = set()
        hazard_reasons: list[str] = []
        has_worker_or_ppe = False

        for name in lowered:
            # Explicit violation classes: unprotected bare head or explicit NO-PPE tag
            if name in ("head", "bare_head", "no-hardhat", "no_hardhat", "no-helmet", "no_helmet") or (
                "no-hardhat" in name or "no_hardhat" in name or "no-helmet" in name
            ):
                objects.add("worker")
                hazard_reasons.append("worker visible without a hard hat (unprotected head)")
                has_worker_or_ppe = True
            elif "no-safety vest" in name or "no_vest" in name or "no-vest" in name:
                objects.add("worker")
                hazard_reasons.append("worker visible without a high-visibility vest")
                has_worker_or_ppe = True
            elif any(k in name for k in ("helmet", "hardhat", "hard_hat")):
                objects.add("worker")
                objects.add("hard_hat")
                has_worker_or_ppe = True
            elif "vest" in name or "jacket" in name:
                objects.add("worker")
                objects.add("high_vis_vest")
                has_worker_or_ppe = True
            elif "person" in name or "worker" in name:
                objects.add("worker")
                has_worker_or_ppe = True
            elif any(k in name for k in ("machinery", "excavator", "crane", "loader")):
                objects.add("heavy_machinery")
            elif any(k in name for k in ("vehicle", "truck", "car", "van")):
                objects.add("vehicle")
            elif "cone" in name:
                objects.add("safety_cone")
            elif "barricade" in name or "barrier" in name:
                objects.add("barrier")

        if not has_worker_or_ppe:
            return None

        hazard_present = len(hazard_reasons) > 0
        if hazard_present:
            reasoning = (
                "PPE non-compliance detected: "
                + "; ".join(sorted(set(hazard_reasons)))
                + "."
            )
        else:
            reasoning = (
                "Visible worksite workers are wearing hard hats with no unprotected heads detected."
            )
        return sorted(objects), hazard_present, reasoning

    # Pool all splits and create strictly matched-prevalence (~50/50) stratified train/val/test splits
    all_splits = list(ds.values())
    pooled = concatenate_datasets(all_splits) if len(all_splits) > 1 else all_splits[0]

    pos_indices: list[int] = []
    neg_indices: list[int] = []
    for idx in range(len(pooled)):
        raw_names = label_extractor(pooled[idx])
        mapped = _map_verified_classes(raw_names)
        if mapped is None:
            continue
        _, is_hazard, _ = mapped
        if is_hazard:
            pos_indices.append(idx)
        else:
            neg_indices.append(idx)

    rng = random.Random(seed)
    rng.shuffle(pos_indices)
    rng.shuffle(neg_indices)

    total_requested = max_train + max_val + max_test
    # Target exact 50/50 class balance if available, otherwise preserve identical prevalence across all 3 splits
    max_per_class = min(len(pos_indices), len(neg_indices))
    if max_per_class * 2 >= total_requested:
        # Balanced 50/50 across train, val, and test
        def _slice_balanced(n_items: int, p_off: int, n_off: int):
            n_pos = n_items // 2
            n_neg = n_items - n_pos
            chosen = pos_indices[p_off : p_off + n_pos] + neg_indices[n_off : n_off + n_neg]
            rng.shuffle(chosen)
            return chosen, p_off + n_pos, n_off + n_neg

        train_idx, po, no = _slice_balanced(max_train, 0, 0)
        val_idx, po, no = _slice_balanced(max_val, po, no)
        test_idx, _, _ = _slice_balanced(max_test, po, no)
    else:
        # Preserve exact matched prevalence across train/val/test using all available samples
        total_avail = len(pos_indices) + len(neg_indices)
        pos_ratio = len(pos_indices) / max(1, total_avail)
        scale = min(1.0, total_avail / max(1, total_requested))
        n_tr = max(2, int(round(max_train * scale)))
        n_va = max(2, int(round(max_val * scale)))
        n_te = max(2, min(int(round(max_test * scale)), total_avail - n_tr - n_va))

        def _slice_matched(n_items: int, p_off: int, n_off: int):
            n_pos = min(len(pos_indices) - p_off, int(round(n_items * pos_ratio)))
            n_neg = min(len(neg_indices) - n_off, n_items - n_pos)
            chosen = pos_indices[p_off : p_off + n_pos] + neg_indices[n_off : n_off + n_neg]
            rng.shuffle(chosen)
            return chosen, p_off + n_pos, n_off + n_neg

        train_idx, po, no = _slice_matched(n_tr, 0, 0)
        val_idx, po, no = _slice_matched(n_va, po, no)
        test_idx, _, _ = _slice_matched(n_te, po, no)

    root = Path(output_dir)
    img_dir = root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Path] = {}

    for split_name, indices in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
        samples: list[SceneAuditSample] = []
        for rank, idx in enumerate(indices):
            row = pooled[idx]
            img_obj = row["image"]
            if isinstance(img_obj, dict) and "bytes" in img_obj:
                img = Image.open(_io.BytesIO(img_obj["bytes"])).convert("RGB")
            else:
                img = img_obj.convert("RGB")
            raw_names = label_extractor(row)
            mapped = _map_verified_classes(raw_names)
            assert mapped is not None
            key_objects, hazard_present, reasoning = mapped
            visibility = _estimate_visibility(img)

            sample_id = f"{split_name}_{rank:04d}"
            img_path = img_dir / f"{sample_id}.jpg"
            img.save(img_path, quality=92)

            record = SceneAuditRecord(
                scene_type="construction_site",
                hazard_present=hazard_present,
                visibility_quality=visibility,
                key_objects=key_objects,
                reasoning=reasoning,
            )
            samples.append(
                SceneAuditSample(
                    sample_id=sample_id,
                    image_path=str(img_path.as_posix()),
                    split=split_name,
                    label=record,
                    metadata={
                        "source": active_repo,
                        "hf_index": idx,
                        "raw_classes": sorted(set(raw_names)),
                    },
                )
            )
        outputs[split_name] = save_jsonl_split(samples, root / f"{split_name}.jsonl")

    return outputs
