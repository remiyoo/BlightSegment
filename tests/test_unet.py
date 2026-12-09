import pytest

torch = pytest.importorskip("torch")

from blight_segment.models.deep.losses import BCEDiceLoss
from blight_segment.models.deep.unet import UNetSmall


def test_unet_output_shape_and_bce_dice_loss() -> None:
    model = UNetSmall(base_channels=4)
    images = torch.rand(2, 3, 65, 71)
    targets = torch.zeros(2, 1, 65, 71)
    logits = model(images)
    loss = BCEDiceLoss()(logits, targets)
    assert logits.shape == targets.shape
    assert torch.isfinite(loss)
