"""Single-device Vulkan integration for the pinned PyTorch Windows build."""

import sys
from pathlib import Path

import torch

_SUPPORTED_TORCH = "2.9.1+cu128"

if sys.platform != "win32" or sys.version_info[:2] != (3, 12):
    raise ImportError("torch-flux requires Windows x64 and CPython 3.12")
if torch.__version__ != _SUPPORTED_TORCH:
    raise ImportError(f"torch-flux requires torch=={_SUPPORTED_TORCH}, found {torch.__version__}")

_current_backend = torch._C._get_privateuse1_backend_name()
if _current_backend not in ("privateuseone", "flux"):
    raise ImportError(f"PyTorch PrivateUse1 is already registered as {_current_backend}")

torch.ops.load_library(str(Path(__file__).with_name("torch_flux_native.dll")))
torch.utils.rename_privateuse1_backend("flux")
torch._register_device_module("flux", sys.modules[__name__])


def is_available():
    return torch.ops.flux_compute.is_available()


def device_count():
    return int(is_available())


def current_device():
    return 0


def _lazy_init():
    if not is_available():
        raise RuntimeError("FluxCompute requires a Vulkan 1.2 compute device")


def _check_device(device):
    if device is not None and device not in (0, "flux", "flux:0",
                                              torch.device("flux"), torch.device("flux:0")):
        raise ValueError(f"Unknown FluxCompute device {device}")


def synchronize(device=None):
    _check_device(device)
    torch.ops.flux_compute.synchronize()


def memory_stats():
    allocated, reserved, dispatches, submissions = torch.ops.flux_compute.stats()
    return dict(allocated_bytes=allocated, reserved_bytes=reserved,
                dispatches=dispatches, submissions=submissions)


def get_amp_supported_dtype():
    return [torch.float16]


def _is_in_bad_fork():
    # Windows uses spawn.
    return False


def manual_seed_all(seed):
    seed = int(seed)
    if not -(1 << 63) <= seed < (1 << 64):
        raise ValueError("Seed outside 64-bit range")
    torch.ops.flux_compute.set_rng(seed if seed < (1 << 63) else seed - (1 << 64), 0)


def get_rng_state(device=None):
    import struct
    _check_device(device)
    return torch.tensor(list(struct.pack("<qq", *torch.ops.flux_compute.get_rng())), dtype=torch.uint8, device="cpu")


def set_rng_state(state, device=None):
    import struct
    _check_device(device)
    if state.device.type != "cpu" or state.dtype != torch.uint8 or state.shape != (16,):
        raise ValueError("Expected 16 CPU bytes of Flux RNG state")
    torch.ops.flux_compute.set_rng(*struct.unpack("<qq", bytes(state.tolist())))


manual_seed_all(torch.initial_seed())

from . import attention as _attention
