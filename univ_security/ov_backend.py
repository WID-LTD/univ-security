"""OpenVINO backend wrapper for ONNX models.

Provides an ONNX-Runtime-compatible session interface backed by OpenVINO,
preferring Intel GPU (Iris Xe) when available with automatic CPU fallback.
Used by FaceEngine (ArcFace + MiniFASNet) and FaceMeshEngine.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


class OpenVINOSession:
    """ONNX-compatible wrapper around OpenVINO compiled models.

    Provides the same ``run(None, {input_name: data})`` interface as
    ``onnxruntime.InferenceSession`` so the rest of the codebase is backend-agnostic.
    Prefers Intel GPU (Iris Xe) when available, falls back to ONNX Runtime CPU.

    Parameters
    ----------
    model_path : str | Path
        Path to the ONNX model file.
    device : str
        OpenVINO device name (e.g. ``"GPU"`` or ``"CPU"``). Defaults to ``"GPU"``.
    input_shape : tuple[int, ...] | None
        Fixed input shape to reshape dynamic ONNX models before compilation.
        If omitted, OpenVINO attempts to compile without reshaping (works for
        models with static shapes).
    """

    def __init__(
        self,
        model_path: str | Path,
        device: str = "GPU",
        input_shape: tuple[int, ...] | None = None,
    ):
        self._model_path = str(model_path)
        self._device = device
        self._input_shape = input_shape
        self._compiled = None
        self._input_name = None
        self._output_names: list[str] = []
        self._use_ov = False
        self._ort_session = None
        self._ort_input = None
        self._try_openvino()

    def _try_openvino(self) -> None:
        try:
            from openvino import Core as OVCore
            from openvino import PartialShape, Dimension

            core = OVCore()
            if self._device not in core.available_devices:
                raise RuntimeError(f"OpenVINO device {self._device} not available")
            model = core.read_model(self._model_path)
            # Reshape dynamic-input models to fixed batch/spatial dims so
            # OpenVINO can compile them (ONNX models often have dynamic axes).
            if self._input_shape is not None:
                for inp in model.inputs:
                    shape = PartialShape(
                        [Dimension(d) for d in self._input_shape]
                    )
                    model.reshape({inp: shape})
            self._compiled = core.compile_model(model, self._device)
            self._input_name = self._compiled.inputs[0].get_any_name()
            self._output_names = [o.get_any_name() for o in self._compiled.outputs]
            self._use_ov = True
        except Exception:
            self._compiled = None
            self._use_ov = False

    def _fallback_ort(self) -> None:
        if self._ort_session is not None:
            return
        import onnxruntime as ort

        self._ort_session = ort.InferenceSession(
            self._model_path, providers=["CPUExecutionProvider"]
        )
        self._ort_input = self._ort_session.get_inputs()[0].name

    @property
    def input_name(self) -> str:
        if self._use_ov:
            return self._input_name
        self._fallback_ort()
        return self._ort_input

    @property
    def output_names(self) -> list[str]:
        if self._use_ov:
            return self._output_names
        self._fallback_ort()
        return [self._ort_input]  # ONNX Runtime returns outputs by index

    @property
    def device(self) -> str:
        if self._use_ov:
            return self._device
        self._fallback_ort()
        return "CPU"

    @property
    def use_openvino(self) -> bool:
        return self._use_ov

    def run(self, _outputs, inputs: dict) -> list[np.ndarray]:
        """Run inference. Matches ONNX Runtime ``session.run(None, inputs)`` signature."""
        if self._use_ov:
            inp = np.ascontiguousarray(list(inputs.values())[0])
            result = self._compiled([inp])
            return [np.asarray(result[o]) for o in self._output_names]
        self._fallback_ort()
        data = list(inputs.values())[0]
        return self._ort_session.run(None, {self._ort_input: data})
