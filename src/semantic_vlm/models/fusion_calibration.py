"""Method 2: Multi-Modal Late Fusion (SigLIP + VLM Log-Probs) & Probability Calibration.

Implements:
  1. Logit-space fusion of fast dual-encoder SigLIP scores and autoregressive VLM
     token log-probabilities:
       - `alpha_blend`: z = alpha * logit(p_vlm) + (1 - alpha) * logit(p_siglip)
         (grid-searched over validation NLL/F1)
       - `logistic`: L2-regularized LogisticRegression stacker on [logit(p_vlm), logit(p_siglip)]
  2. Post-hoc probability calibration:
       - Temperature Scaling (optimizes scalar T > 0 minimizing validation NLL)
       - Platt Scaling (logistic regression on fused logits)
  3. Decision threshold tuning on the Precision-Recall curve (maximizing F1 or F2).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve


def clip_probs(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)


def probs_to_logits(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = clip_probs(probs, eps=eps)
    return np.log(p / (1.0 - p))


def logits_to_probs(logits: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(logits, dtype=np.float64), -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z))


def binary_nll(y_true: np.ndarray, probs: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = clip_probs(probs)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def find_optimal_pr_threshold(
    y_true: np.ndarray,
    probs: np.ndarray,
    objective: str = "f1",
) -> tuple[float, float]:
    """Tune binary decision threshold on the Precision-Recall curve."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=np.float64)
    if len(np.unique(y)) < 2:
        return 0.5, 0.0

    beta = 2.0 if objective.lower() == "f2" else 1.0
    precision, recall, thresholds = precision_recall_curve(y, p)
    # precision & recall have len = len(thresholds) + 1
    if len(thresholds) == 0:
        return 0.5, 0.0

    prec = precision[:-1]
    rec = recall[:-1]
    denom = (beta**2) * prec + rec
    f_beta = np.where(denom > 0, (1.0 + beta**2) * prec * rec / np.maximum(denom, 1e-12), 0.0)
    best_idx = int(np.argmax(f_beta))
    return float(thresholds[best_idx]), float(f_beta[best_idx])


@dataclass
class FusionCalibrationParams:
    """Serializable parameters learned strictly on the validation split."""

    fusion_method: str = "logistic"       # "alpha_blend" or "logistic"
    calibration_method: str = "temperature"  # "temperature", "platt", or "none"
    alpha: float = 0.6                    # Used for alpha_blend
    w_vlm: float = 0.6                    # Used for logistic fusion
    w_siglip: float = 0.4                 # Used for logistic fusion
    bias: float = 0.0                     # Used for logistic fusion
    temperature: float = 1.0              # Temperature scaling parameter T
    platt_a: float = 1.0
    platt_b: float = 0.0
    decision_threshold: float = 0.5
    val_nll_before: float = 0.0
    val_nll_after: float = 0.0
    val_best_f_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class FusionCalibrator:
    """Fit late-fusion weights, calibration temperature, and PR-optimal threshold."""

    def __init__(
        self,
        fusion_method: str = "logistic",
        calibration_method: str = "temperature",
        alpha_grid: list[float] | None = None,
        threshold_objective: str = "f1",
    ) -> None:
        self.fusion_method = fusion_method
        self.calibration_method = calibration_method
        self.alpha_grid = alpha_grid or [round(i * 0.1, 1) for i in range(11)]
        self.threshold_objective = threshold_objective
        self.params = FusionCalibrationParams(
            fusion_method=fusion_method,
            calibration_method=calibration_method,
        )
        self.is_fitted = False

    def _raw_fused_logits(
        self, vlm_probs: np.ndarray, siglip_probs: np.ndarray
    ) -> np.ndarray:
        z_vlm = probs_to_logits(vlm_probs)
        z_sig = probs_to_logits(siglip_probs)
        if self.params.fusion_method == "alpha_blend":
            return self.params.alpha * z_vlm + (1.0 - self.params.alpha) * z_sig
        return (
            self.params.w_vlm * z_vlm
            + self.params.w_siglip * z_sig
            + self.params.bias
        )

    def _apply_calibration(self, fused_logits: np.ndarray) -> np.ndarray:
        if self.params.calibration_method == "temperature":
            return logits_to_probs(fused_logits / max(self.params.temperature, 1e-3))
        if self.params.calibration_method == "platt":
            return logits_to_probs(
                self.params.platt_a * fused_logits + self.params.platt_b
            )
        return logits_to_probs(fused_logits)

    def fit(
        self,
        y_val: np.ndarray,
        vlm_probs_val: np.ndarray,
        siglip_probs_val: np.ndarray,
    ) -> FusionCalibrationParams:
        """Fit fusion + calibration + PR threshold strictly on validation split."""
        y = np.asarray(y_val, dtype=int)
        p_vlm = clip_probs(vlm_probs_val)
        p_sig = clip_probs(siglip_probs_val)
        z_vlm = probs_to_logits(p_vlm)
        z_sig = probs_to_logits(p_sig)

        # 1. Fit fusion weights (non-negative to prevent collinear sign-flipping on small val sets)
        if self.fusion_method == "alpha_blend" or len(np.unique(y)) < 2:
            best_alpha = 0.5
            best_temp = 1.0
            best_nll = float("inf")
            for alpha in self.alpha_grid:
                z = alpha * z_vlm + (1.0 - alpha) * z_sig
                if self.calibration_method == "temperature" and len(np.unique(y)) >= 2:
                    t_res = minimize_scalar(
                        lambda t: binary_nll(y, logits_to_probs(z / t)),
                        bounds=(0.15, 10.0),
                        method="bounded",
                    )
                    nll = float(t_res.fun)
                    t_val = float(t_res.x)
                else:
                    nll = binary_nll(y, logits_to_probs(z))
                    t_val = 1.0
                if nll < best_nll:
                    best_nll = nll
                    best_alpha = float(alpha)
                    best_temp = t_val
            self.params.fusion_method = "alpha_blend"
            self.params.alpha = best_alpha
            self.params.w_vlm = best_alpha
            self.params.w_siglip = 1.0 - best_alpha
            self.params.bias = 0.0
            self.params.temperature = best_temp
        else:
            # Non-negative logistic stacking on [z_vlm, z_siglip]
            reg_lambda = 0.02

            def _loss(theta: np.ndarray) -> float:
                w1, w2, b = theta[0], theta[1], theta[2]
                logits = w1 * z_vlm + w2 * z_sig + b
                return binary_nll(y, logits_to_probs(logits)) + reg_lambda * (
                    w1**2 + w2**2 + 0.1 * (b**2)
                )

            opt = minimize(
                _loss,
                x0=np.array([0.5, 0.5, 0.0], dtype=np.float64),
                method="L-BFGS-B",
                bounds=[(0.05, 5.0), (0.05, 5.0), (-3.0, 3.0)],
            )
            w1, w2, b = float(opt.x[0]), float(opt.x[1]), float(opt.x[2])
            # Normalize weights so w_vlm + w_siglip = 1 when temperature scaling follows,
            # avoiding scale degeneracy between (w1, w2) and temperature T.
            if self.calibration_method == "temperature":
                total = max(w1 + w2, 1e-6)
                self.params.alpha = w1 / total
                self.params.w_vlm = w1 / total
                self.params.w_siglip = w2 / total
                self.params.bias = b / total
            else:
                self.params.w_vlm = w1
                self.params.w_siglip = w2
                self.params.bias = b
            self.params.fusion_method = "logistic"

        fused_logits = self._raw_fused_logits(p_vlm, p_sig)
        fused_probs = logits_to_probs(fused_logits)
        self.params.val_nll_before = binary_nll(y, fused_probs)

        # 2. Fit post-hoc calibration
        if self.calibration_method == "temperature" and len(np.unique(y)) >= 2:
            res = minimize_scalar(
                lambda t: binary_nll(y, logits_to_probs(fused_logits / t)),
                bounds=(0.15, 10.0),
                method="bounded",
            )
            self.params.temperature = float(res.x)
        elif self.calibration_method == "platt" and len(np.unique(y)) >= 2:
            platt = LogisticRegression(C=10.0, solver="lbfgs", max_iter=500)
            platt.fit(fused_logits.reshape(-1, 1), y)
            self.params.platt_a = float(platt.coef_[0, 0])
            self.params.platt_b = float(platt.intercept_[0])

        calibrated_probs = self._apply_calibration(fused_logits)
        self.params.val_nll_after = binary_nll(y, calibrated_probs)

        # 3. Tune decision threshold via Precision-Recall curve
        best_thr, best_f = find_optimal_pr_threshold(
            y, calibrated_probs, objective=self.threshold_objective
        )
        self.params.decision_threshold = best_thr
        self.params.val_best_f_score = best_f
        self.is_fitted = True
        return self.params

    def predict(
        self, vlm_probs: np.ndarray, siglip_probs: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(fused_uncalibrated_probs, calibrated_probs, binary_decisions)`."""
        fused_logits = self._raw_fused_logits(vlm_probs, siglip_probs)
        fused_probs = logits_to_probs(fused_logits)
        calibrated_probs = self._apply_calibration(fused_logits)
        decisions = calibrated_probs >= self.params.decision_threshold
        return fused_probs, calibrated_probs, decisions

    def predict_single(
        self, vlm_prob: float, siglip_prob: float
    ) -> tuple[float, float, bool]:
        fused, cal, dec = self.predict(
            np.array([vlm_prob], dtype=np.float64),
            np.array([siglip_prob], dtype=np.float64),
        )
        return float(fused[0]), float(cal[0]), bool(dec[0])

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(self.params.to_dict(), indent=2), encoding="utf-8"
        )
        return out

    @classmethod
    def load(cls, path: str | Path) -> "FusionCalibrator":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        params = FusionCalibrationParams(**raw)
        obj = cls(
            fusion_method=params.fusion_method,
            calibration_method=params.calibration_method,
        )
        obj.params = params
        obj.is_fitted = True
        return obj
