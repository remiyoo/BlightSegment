import numpy as np

from blight_segment.models.ml.pixel_features import pixel_features


def test_pixel_feature_shape() -> None:
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    features = pixel_features(image)
    assert features.shape == (32 * 32, 13)
