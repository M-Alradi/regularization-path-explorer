from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from dataclasses import dataclass

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

# ──────────────────────────────────────────────
# Data containers
# ──────────────────────────────────────────────

@dataclass
class RegularizationPath:
    """Holds the full coefficient matrix for one penalty type."""
    penalty: str                          # 'l1' or 'l2'
    C_values: np.ndarray                  # shape (n_C,)
    feature_names: list[str]              # length n_features
    coef_matrix: np.ndarray               # shape (n_C, n_features)
    zero_threshold: float = 1e-4

    @property
    def coef_df(self) -> pd.DataFrame:
        """Long-form DataFrame: C | feature | coefficient."""
        rows = []
        for i, c in enumerate(self.C_values):
            for j, feat in enumerate(self.feature_names):
                rows.append({"C": c, "feature": feat,
                             "coefficient": self.coef_matrix[i, j],
                             "penalty": self.penalty})
        return pd.DataFrame(rows)

    def zeroed_order(self) -> list[str]:
        """
        Returns features sorted by the C value at which they first
        reach zero (ascending → zeroed earliest first).
        Only meaningful for L1; L2 coefficients rarely hit exactly 0.
        """
        first_zero_C: dict[str, float] = {}
        for j, feat in enumerate(self.feature_names):
            col = self.coef_matrix[:, j]          # across all C values (low → high)
            # scan from the most regularised end (index 0 = smallest C)
            zero_idx = np.where(np.abs(col) < self.zero_threshold)[0]
            if len(zero_idx):
                first_zero_C[feat] = self.C_values[zero_idx[-1]]   # last C still zero
        return sorted(first_zero_C, key=first_zero_C.get)

    def features_ever_zero(self) -> set[str]:
        """Features whose coefficient touches zero at any C value."""
        zeroed = set()
        for j, feat in enumerate(self.feature_names):
            if np.any(np.abs(self.coef_matrix[:, j]) < self.zero_threshold):
                zeroed.add(feat)
        return zeroed


# ──────────────────────────────────────────────
# Path computation
# ──────────────────────────────────────────────

def compute_regularization_paths(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    n_C: int = 20,
    C_min: float = 1e-3,
    C_max: float = 1e2,
    max_iter: int = 5_000,
    random_state: int = 42,
) -> tuple[RegularizationPath, RegularizationPath]:
    C_values = np.logspace(
        np.log10(C_min), np.log10(C_max), num=n_C
    )
    feature_names = list(X.columns)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    coef_l1 = np.zeros((n_C, len(feature_names)))
    coef_l2 = np.zeros((n_C, len(feature_names)))

    for i, c in enumerate(C_values):
        lr_l1 = LogisticRegression(
            penalty="elasticnet", 
            solver="saga",
            C=c,
            l1_ratio=1.0,        
            max_iter=max_iter,
            random_state=random_state,
            tol=1e-4,
        )
        lr_l1.fit(X_scaled, y)
        coef_l1[i] = lr_l1.coef_[0]

        # ── L2 (Ridge: l1_ratio=0.0) ──
        lr_l2 = LogisticRegression(
            penalty="elasticnet", 
            solver="saga",
            C=c,
            l1_ratio=0.0,         
            max_iter=max_iter,
            random_state=random_state,
            tol=1e-4,
        )
        lr_l2.fit(X_scaled, y)
        coef_l2[i] = lr_l2.coef_[0]

    path_l1 = RegularizationPath(
        penalty="l1",
        C_values=C_values,
        feature_names=feature_names,
        coef_matrix=coef_l1,
    )
    path_l2 = RegularizationPath(
        penalty="l2",
        C_values=C_values,
        feature_names=feature_names,
        coef_matrix=coef_l2,
    )
    return path_l1, path_l2
