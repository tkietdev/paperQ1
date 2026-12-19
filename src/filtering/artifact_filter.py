"""Interpretable artifact-aware pseudo-label filter (Logistic Regression / Shallow Tree)."""

from typing import Dict, List, Literal

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


class ArtifactAwareFilter:
    """Predicts probability that a pseudo-label meets the Dice quality threshold."""

    def __init__(
        self,
        feature_cols: List[str],
        model_type: Literal["logistic_regression", "shallow_decision_tree"] = "logistic_regression",
        max_depth: int = 3,
        seed: int = 42,
    ) -> None:
        self.feature_cols = feature_cols
        self.model_type = model_type
        if model_type == "logistic_regression":
            self.model = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
                ]
            )
        elif model_type == "shallow_decision_tree":
            self.model = DecisionTreeClassifier(max_depth=max_depth, random_state=seed)
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

    def fit(self, X: np.ndarray, y_binary: np.ndarray) -> "ArtifactAwareFilter":
        """Fit filter on small labeled subset where pseudo-label Dice >= threshold."""
        self.model.fit(X, y_binary)
        return self

    def predict_confidence(self, X: np.ndarray) -> np.ndarray:
        """Return P(good pseudo-label) in [0, 1] for each sample."""
        probs = self.model.predict_proba(X)
        if probs.shape[1] == 1:
            cls = int(self.model.classes_[0])
            return np.full(len(X), float(cls), dtype=np.float32)
        return probs[:, 1].astype(np.float32)

    def feature_importances(self) -> Dict[str, float]:
        """Return interpretable feature weights or importances."""
        if self.model_type == "logistic_regression":
            coefs = self.model.named_steps["clf"].coef_[0]
            return {col: float(w) for col, w in zip(self.feature_cols, coefs)}
        imps = self.model.feature_importances_
        return {col: float(w) for col, w in zip(self.feature_cols, imps)}
