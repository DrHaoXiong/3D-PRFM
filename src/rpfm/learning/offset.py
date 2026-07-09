from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass
class OffsetLogisticRegression:
    l2_penalty: float = 1.0
    fit_intercept: bool = True
    max_iter: int = 1000
    tolerance: float = 1e-8

    coef_: np.ndarray | None = None
    intercept_: float = 0.0
    converged_: bool = False
    objective_: float | None = None

    def fit(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        *,
        offset: np.ndarray,
        gate: np.ndarray | None = None,
        sample_weight: np.ndarray | None = None,
    ) -> "OffsetLogisticRegression":
        x = np.asarray(features, dtype=float)
        y = np.asarray(labels, dtype=float)
        o = np.asarray(offset, dtype=float)
        if x.ndim != 2:
            raise ValueError("features must be a 2D array")
        if y.shape[0] != x.shape[0] or o.shape[0] != x.shape[0]:
            raise ValueError("features, labels, and offset must have compatible lengths")
        if not np.isin(y, [0.0, 1.0]).all():
            raise ValueError("labels must be binary")
        g = np.ones_like(y) if gate is None else np.asarray(gate, dtype=float)
        if g.shape[0] != x.shape[0]:
            raise ValueError("gate must match feature rows")
        w = np.ones_like(y) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        if w.shape[0] != x.shape[0]:
            raise ValueError("sample_weight must match feature rows")
        if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(o).all():
            raise ValueError("features, labels, and offset must be finite")
        if not np.isfinite(g).all() or not np.isfinite(w).all():
            raise ValueError("gate and sample_weight must be finite")

        n_features = x.shape[1]
        n_params = n_features + int(self.fit_intercept)

        def unpack(params: np.ndarray) -> tuple[float, np.ndarray]:
            if self.fit_intercept:
                return float(params[0]), params[1:]
            return 0.0, params

        def objective(params: np.ndarray) -> tuple[float, np.ndarray]:
            intercept, coef = unpack(params)
            residual_linear = intercept + x @ coef
            logits = o + g * residual_linear
            log_likelihood = np.logaddexp(0.0, logits) - y * logits
            loss = float(np.sum(w * log_likelihood))
            prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -500.0, 500.0)))
            grad_common = w * (prob - y) * g
            grad_coef = x.T @ grad_common + self.l2_penalty * coef
            penalty = 0.5 * self.l2_penalty * float(coef @ coef)
            if self.fit_intercept:
                grad = np.concatenate([[float(np.sum(grad_common))], grad_coef])
            else:
                grad = grad_coef
            return loss + penalty, grad

        result = minimize(
            fun=lambda params: objective(params)[0],
            x0=np.zeros(n_params, dtype=float),
            jac=lambda params: objective(params)[1],
            method="L-BFGS-B",
            options={"maxiter": self.max_iter, "ftol": self.tolerance},
        )
        intercept, coef = unpack(result.x)
        self.intercept_ = intercept
        self.coef_ = coef
        self.converged_ = bool(result.success)
        self.objective_ = float(result.fun)
        return self

    def decision_function(
        self,
        features: np.ndarray,
        *,
        offset: np.ndarray,
        gate: np.ndarray | None = None,
    ) -> np.ndarray:
        if self.coef_ is None:
            raise ValueError("model is not fitted")
        x = np.asarray(features, dtype=float)
        o = np.asarray(offset, dtype=float)
        g = np.ones(x.shape[0], dtype=float) if gate is None else np.asarray(gate, dtype=float)
        return o + g * (self.intercept_ + x @ self.coef_)

    def predict_proba(
        self,
        features: np.ndarray,
        *,
        offset: np.ndarray,
        gate: np.ndarray | None = None,
    ) -> np.ndarray:
        logits = self.decision_function(features, offset=offset, gate=gate)
        probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits, -500.0, 500.0)))
        return np.column_stack([1.0 - probabilities, probabilities])
