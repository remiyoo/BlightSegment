from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from .pixel_features import pixel_features


class PixelRandomForest:
    def __init__(
        self,
        estimators: int = 200,
        max_depth: int = 16,
        random_seed: int = 20261117,
    ) -> None:
        self.estimators = estimators
        self.max_depth = max_depth
        self.model = RandomForestClassifier(
            n_estimators=estimators,
            max_depth=max_depth,
            n_jobs=-1,
            random_state=random_seed,
            class_weight="balanced",
        )

    def fit(
        self,
        images: list[np.ndarray],
        masks: list[np.ndarray],
        max_pixels: int = 500_000,
    ) -> None:
        feature_chunks: list[np.ndarray] = []
        target_chunks: list[np.ndarray] = []
        per_image = max(1, max_pixels // max(len(images), 1))
        for image, mask in zip(images, masks):
            features = pixel_features(image)
            targets = mask.ravel()
            if len(features) > per_image:
                rng = np.random.default_rng(20261117)
                indices = rng.choice(len(features), per_image, replace=False)
                features = features[indices]
                targets = targets[indices]
            feature_chunks.append(features)
            target_chunks.append(targets)
        self.model.fit(
            np.concatenate(feature_chunks),
            np.concatenate(target_chunks),
        )

    def predict(self, image: np.ndarray) -> np.ndarray:
        return (self.predict_proba(image) >= 0.5).astype(np.uint8)

    def predict_proba(self, image: np.ndarray) -> np.ndarray:
        height, width = image.shape[:2]
        class_indices = np.flatnonzero(self.model.classes_ == 1)
        if not len(class_indices):
            raise RuntimeError(
                "Random Forest was not trained with any positive lesion pixels"
            )
        class_index = int(class_indices[0])
        probabilities = self.model.predict_proba(pixel_features(image))[
            :, class_index
        ]
        return probabilities.reshape(height, width)
