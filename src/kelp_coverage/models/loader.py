from typing import Union

from kelp_coverage import config
from kelp_coverage.models.mobile_sam import MobileSAMModel
from kelp_coverage.models.sam3 import SAM3Model

SegmentationModel = Union[MobileSAMModel, SAM3Model]


def load_model(name: str, checkpoint: str, device: str) -> SegmentationModel:
    if name not in config.MODEL_NAMES:
        raise ValueError(f"Unknown model '{name}'. Available: {list(config.MODEL_NAMES)}")
    assert checkpoint, "checkpoint must be non-empty"
    assert device == "cpu" or device.startswith("cuda"), f"unsupported device '{device}'"
    if name == "mobile_sam":
        return MobileSAMModel(checkpoint, device)
    return SAM3Model(checkpoint, device)
