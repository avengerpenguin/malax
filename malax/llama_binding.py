"""Native loading options that are not exposed by llama-cpp-python's Llama API."""

import ctypes
from typing import Any

from llama_cpp import Llama, llama_cpp


class BindingConfigurationError(RuntimeError):
    """The installed llama-cpp-python build cannot apply the required options."""


class _TensorBuftOverride(ctypes.Structure):
    _fields_ = [("pattern", ctypes.c_char_p), ("buft", ctypes.c_void_p)]


def _configure_model_params(params: Any) -> tuple[Any, bytes, int]:
    fields = {name for name, *_ in getattr(type(params), "_fields_", ())}
    required_fields = {"load_mode", "lazy_mode", "tensor_buft_overrides"}
    missing_fields = required_fields - fields
    if missing_fields:
        names = ", ".join(sorted(missing_fields))
        raise BindingConfigurationError(
            f"llama-cpp-python lacks required native model parameter(s): {names}"
        )

    try:
        load_mode = llama_cpp.LLAMA_LOAD_MODE_MMAP
        lazy_mode = llama_cpp.LLAMA_LAZY_MODE_ON
        cpu_buffer_type = llama_cpp._lib.ggml_backend_cpu_buffer_type
    except (AttributeError, OSError) as exc:
        raise BindingConfigurationError(
            "llama-cpp-python does not expose mmap, lazy mode ON, or the CPU buffer type"
        ) from exc

    cpu_buffer_type.argtypes = []
    cpu_buffer_type.restype = ctypes.c_void_p
    cpu_buffer = cpu_buffer_type()
    if not cpu_buffer:
        raise BindingConfigurationError(
            "llama-cpp-python could not provide the native CPU buffer type"
        )

    pattern = b"per_layer_token_embd"
    overrides = (_TensorBuftOverride * 2)()
    overrides[0].pattern = pattern
    overrides[0].buft = cpu_buffer
    params.load_mode = load_mode
    params.lazy_mode = lazy_mode
    params.tensor_buft_overrides = ctypes.cast(overrides, ctypes.c_void_p).value
    return overrides, pattern, cpu_buffer


class EngramLlama(Llama):
    """Llama loader configured for mmap-backed Qwen4 Engram tensors."""

    def trim_prompt_suffix(self, prefix_tokens: int) -> bool:
        if prefix_tokens <= 0 or prefix_tokens > self.n_tokens:
            return False
        if prefix_tokens < self.n_tokens:
            try:
                removed = self._ctx.kv_cache_seq_rm(-1, prefix_tokens, -1)
            except Exception:  # noqa: BLE001 - unsupported trimming is a cold miss.
                return False
            if not removed:
                return False
        self.n_tokens = prefix_tokens
        self._requires_eval = True
        return True

    @property
    def model_params(self):
        return self._engram_model_params

    @model_params.setter
    def model_params(self, params):
        overrides, pattern, cpu_buffer = _configure_model_params(params)
        self._engram_model_params = params
        self._engram_tensor_buft_overrides = overrides
        self._engram_tensor_buft_pattern = pattern
        self._engram_cpu_buffer_type = cpu_buffer
