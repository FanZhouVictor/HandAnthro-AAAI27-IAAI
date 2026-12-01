"""
Device management utilities.

Provides unified device selection for PyTorch models (CUDA vs CPU).
Supports user-controlled GPU opt-in via set_device_preference().
"""

import torch

_user_device_preference = None  # None = auto-detect, True = GPU, False = CPU


def set_device_preference(use_gpu: bool):
    """
    Set the user's device preference. Must be called before any model loading.

    Args:
        use_gpu: True to use GPU (CUDA), False to force CPU.
    """
    global _user_device_preference
    _user_device_preference = use_gpu


def get_device():
    """
    Get the appropriate device for PyTorch models.
    Respects user preference set via set_device_preference().
    Falls back to auto-detection if no preference is set.

    Returns:
        torch.device: Selected device (cuda or cpu)
    """
    if _user_device_preference is False:
        return torch.device("cpu")
    if _user_device_preference is True and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_device_info():
    """
    Return a dict describing the available hardware. Used for the GPU prompt.
    Does not trigger CUDA initialization if CUDA is unavailable.
    """
    info = {"cuda_available": torch.cuda.is_available()}
    if info["cuda_available"]:
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_memory_mb"] = torch.cuda.get_device_properties(0).total_memory // (1024 * 1024)
    return info
