"""Strict structured output schemas and JSON parsing/validation utilities.

Defines the canonical safety & scene compliance audit schema:
    {
        "scene_type": "construction_site" | "roadway" | "warehouse" | "industrial_yard" | "indoor_facility",
        "hazard_present": bool,
        "visibility_quality": "clear" | "moderate" | "poor",
        "key_objects": list[str],
        "reasoning": str
    }

Keeping strict validation in pure Python dataclasses (with optional Pydantic export)
makes both scientific evaluation scripts and FastAPI serving share one source of truth.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import re
from typing import Any


SCENE_TYPES: tuple[str, ...] = (
    "construction_site",
    "roadway",
    "warehouse",
    "industrial_yard",
    "indoor_facility",
)

VISIBILITY_LEVELS: tuple[str, ...] = (
    "clear",
    "moderate",
    "poor",
)

CANONICAL_OBJECTS: tuple[str, ...] = (
    "worker",
    "hard_hat",
    "high_vis_vest",
    "vehicle",
    "heavy_machinery",
    "safety_cone",
    "barrier",
    "debris",
    "warning_sign",
    "spill_or_fire",
    "pedestrian",
    "forklift",
)


@dataclass(frozen=True)
class SceneAuditRecord:
    """Validated structured scene & safety-compliance audit prediction or label.

    Key order intentionally places `hazard_present` FIRST so autoregressive
    `log P(true) - log P(false)` extraction is conditioned purely on image + prompt
    with zero drift from earlier generated JSON fields.
    """

    hazard_present: bool
    scene_type: str
    visibility_quality: str
    key_objects: list[str]
    reasoning: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int | None = None) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)


@dataclass
class ParseResult:
    """Outcome of parsing raw VLM output into a strict SceneAuditRecord."""

    valid: bool
    strict_json: bool  # True if raw output was already valid JSON without fence stripping/repair
    record: SceneAuditRecord | None
    errors: list[str] = field(default_factory=list)
    raw_text: str = ""


@dataclass
class AuditPrediction:
    """Full prediction bundle returned by any method (Zero-Shot, Fusion, LoRA)."""

    sample_id: str
    method: str
    record: SceneAuditRecord | None
    schema_valid: bool
    strict_json: bool
    hazard_prob_vlm: float
    hazard_prob_siglip: float | None = None
    hazard_prob_fused: float | None = None
    hazard_prob_calibrated: float | None = None
    hazard_decision: bool = False
    decision_threshold: float = 0.5
    latency_ms: float = 0.0
    visual_tokens: int = 0
    generated_tokens: int = 0
    perturbation: str = "clean"
    parse_errors: list[str] = field(default_factory=list)
    raw_output: str = ""

    @property
    def effective_hazard_prob(self) -> float:
        for val in (
            self.hazard_prob_calibrated,
            self.hazard_prob_fused,
            self.hazard_prob_vlm,
        ):
            if val is not None:
                return float(val)
        return 0.5

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["effective_hazard_prob"] = self.effective_hazard_prob
        return data


def get_json_schema() -> dict[str, Any]:
    """Return formal JSON Schema (`hazard_present` FIRST) for prompting and API docs."""
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "hazard_present",
            "scene_type",
            "visibility_quality",
            "key_objects",
            "reasoning",
        ],
        "properties": {
            "hazard_present": {"type": "boolean"},
            "scene_type": {"type": "string", "enum": list(SCENE_TYPES)},
            "visibility_quality": {"type": "string", "enum": list(VISIBILITY_LEVELS)},
            "key_objects": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": 0,
                "maxItems": 12,
            },
            "reasoning": {"type": "string", "minLength": 5, "maxLength": 400},
        },
    }


def _normalize_object_name(obj: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", obj.strip().lower()).strip("_")
    aliases = {
        "helmet": "hard_hat",
        "hardhat": "hard_hat",
        "vest": "high_vis_vest",
        "safety_vest": "high_vis_vest",
        "hi_vis_vest": "high_vis_vest",
        "cone": "safety_cone",
        "traffic_cone": "safety_cone",
        "excavator": "heavy_machinery",
        "crane": "heavy_machinery",
        "truck": "vehicle",
        "car": "vehicle",
        "fire": "spill_or_fire",
        "spill": "spill_or_fire",
        "smoke": "spill_or_fire",
        "sign": "warning_sign",
        "barricade": "barrier",
        "person": "worker",
    }
    return aliases.get(cleaned, cleaned)


def validate_audit_dict(data: Any) -> tuple[SceneAuditRecord | None, list[str]]:
    """Validate a parsed dictionary against the strict SceneAuditRecord schema."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return None, [f"Expected JSON object, got {type(data).__name__}"]

    required = {
        "scene_type",
        "hazard_present",
        "visibility_quality",
        "key_objects",
        "reasoning",
    }
    missing = sorted(required - set(data.keys()))
    if missing:
        errors.append(f"Missing required keys: {missing}")

    scene_type = data.get("scene_type")
    if not isinstance(scene_type, str) or scene_type.strip().lower() not in SCENE_TYPES:
        errors.append(
            f"Invalid scene_type={scene_type!r}; expected one of {SCENE_TYPES}"
        )
    else:
        scene_type = scene_type.strip().lower()

    hazard_present = data.get("hazard_present")
    if not isinstance(hazard_present, bool):
        errors.append(
            f"Invalid hazard_present={hazard_present!r}; expected boolean"
        )

    visibility_quality = data.get("visibility_quality")
    if (
        not isinstance(visibility_quality, str)
        or visibility_quality.strip().lower() not in VISIBILITY_LEVELS
    ):
        errors.append(
            f"Invalid visibility_quality={visibility_quality!r}; expected one of {VISIBILITY_LEVELS}"
        )
    else:
        visibility_quality = visibility_quality.strip().lower()

    key_objects_raw = data.get("key_objects")
    key_objects: list[str] = []
    if not isinstance(key_objects_raw, list) or not all(
        isinstance(x, str) for x in key_objects_raw
    ):
        errors.append("Invalid key_objects; expected list of strings")
    else:
        seen: set[str] = set()
        for item in key_objects_raw:
            norm = _normalize_object_name(item)
            if norm and norm not in seen:
                seen.add(norm)
                key_objects.append(norm)

    reasoning = data.get("reasoning")
    if not isinstance(reasoning, str) or len(reasoning.strip()) < 3:
        errors.append("Invalid reasoning; expected non-empty string")
    else:
        reasoning = reasoning.strip()

    if errors:
        return None, errors

    return (
        SceneAuditRecord(
            scene_type=scene_type,
            hazard_present=hazard_present,
            visibility_quality=visibility_quality,
            key_objects=key_objects,
            reasoning=reasoning,
        ),
        [],
    )


def _extract_json_substring(raw_text: str) -> str | None:
    """Extract the first balanced JSON object from markdown fences or prose."""
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw_text, flags=re.DOTALL)
    if fenced:
        return fenced.group(1)

    start = raw_text.find("{")
    if start == -1:
        return None
    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(raw_text)):
        ch = raw_text[idx]
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if not in_string:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return raw_text[start : idx + 1]
    return None


def parse_vlm_json_output(raw_text: str) -> ParseResult:
    """Parse and validate raw VLM text output, tracking strict vs repaired JSON."""
    text = raw_text.strip()
    strict_json = False
    parsed_obj: Any = None

    try:
        parsed_obj = json.loads(text)
        strict_json = True
    except json.JSONDecodeError:
        extracted = _extract_json_substring(text)
        if extracted is None:
            return ParseResult(
                valid=False,
                strict_json=False,
                record=None,
                errors=["No JSON object found in model output"],
                raw_text=raw_text,
            )
        try:
            parsed_obj = json.loads(extracted)
        except json.JSONDecodeError as exc:
            return ParseResult(
                valid=False,
                strict_json=False,
                record=None,
                errors=[f"Malformed JSON after extraction: {exc}"],
                raw_text=raw_text,
            )

    record, errors = validate_audit_dict(parsed_obj)
    return ParseResult(
        valid=(record is not None),
        strict_json=strict_json and (record is not None),
        record=record,
        errors=errors,
        raw_text=raw_text,
    )
