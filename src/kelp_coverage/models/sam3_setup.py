import os
import sys
from types import ModuleType
from typing import Any
import torch


def _resource_filename(package_or_req: Any, resource_name: str) -> str:
    assert isinstance(package_or_req, str) or hasattr(package_or_req, "__name__"), "invalid package"
    assert resource_name, "resource_name must be non-empty"
    pkg = package_or_req if isinstance(package_or_req, str) else package_or_req.__name__
    mod = sys.modules.get(pkg)
    base = os.path.dirname(mod.__file__) if mod is not None and mod.__file__ else ""
    return os.path.join(base, resource_name)


def _unknown_distribution(_name: str) -> Any:
    assert isinstance(_name, str), "distribution name must be a string"
    dist = type("_Dist", (), {"version": "unknown"})()
    assert dist.version == "unknown"
    return dist


def install_pkg_resources_shim() -> None:
    # sam3 imports pkg_resources at module level; newer setuptools no longer ships it.
    try:
        import pkg_resources
        if hasattr(pkg_resources, "resource_filename"):
            return
    except ImportError:
        pass
    shim = ModuleType("pkg_resources")
    vars(shim).update(
        get_distribution=_unknown_distribution,
        resource_filename=_resource_filename,
    )
    sys.modules["pkg_resources"] = shim
    assert "pkg_resources" in sys.modules


def require_cuda(device: str) -> None:
    assert isinstance(device, str), "device must be a string"
    if not (device.startswith("cuda") and torch.cuda.is_available()):
        raise RuntimeError("SAM3 needs an NVIDIA GPU with CUDA; use --model-name mobile_sam on CPU.")
    assert torch.cuda.device_count() > 0


def enable_fast_cuda_math(device: str) -> None:
    assert isinstance(device, str), "device must be a string"
    assert device, "device must be non-empty"
    if not (device.startswith("cuda") and torch.cuda.is_available()):
        return
    # Entered for the lifetime of the process; SAM3 is too slow on GPU without bfloat16.
    torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
    if torch.cuda.get_device_properties(0).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def free_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_sam3_weights(model: Any, checkpoint_path: str) -> None:
    # Memory-mapped so the 3.4 GB checkpoint streams into the model instead of
    # being held in RAM next to it. Key renaming mirrors sam3's own loader.
    assert os.path.isfile(checkpoint_path), f"checkpoint not found: {checkpoint_path}"
    state = torch.load(checkpoint_path, map_location="cpu", mmap=True, weights_only=True)
    state = state.get("model", state)
    weights = {k.replace("detector.", ""): v for k, v in state.items() if "detector" in k}
    weights.update({k.replace("tracker.", "inst_interactive_predictor.model."): v
                    for k, v in state.items() if "tracker" in k})
    missing, _ = model.load_state_dict(weights, strict=False)
    if missing:
        print(f"SAM3 checkpoint is missing {len(missing)} weights, e.g. {missing[:3]}", flush=True)
    assert weights, "checkpoint contained no SAM3 weights"
