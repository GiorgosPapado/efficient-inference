"""ONNX Runtime static INT8 quantisation (QDQ) with an image calibration reader, plus fp16 conversion."""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np

from thermal_detection.data import list_split, load_image, to_input


class ImageCalibrationReader:
    """``onnxruntime.quantization.CalibrationDataReader`` over N images (batch 1, preprocessed like inference).

    Implemented without inheriting so this module imports without onnxruntime; ORT only needs ``get_next``
    (and optionally ``rewind``).
    """

    def __init__(self, image_paths: list[Path], input_size: int, input_name: str = "images"):
        if not image_paths:
            raise ValueError("calibration needs at least one image")
        self.paths = list(image_paths)
        self.size = input_size
        self.input_name = input_name
        self._i = 0

    def __len__(self) -> int:
        return len(self.paths)

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._i >= len(self.paths):
            return None
        arr = to_input(load_image(self.paths[self._i], self.size))
        self._i += 1
        return {self.input_name: arr}

    def rewind(self) -> None:
        self._i = 0


def calibration_paths(root: Path, n: int, split: str = "train") -> list[Path]:
    """``n`` evenly spaced training images (deterministic)."""
    return [s.image for s in list_split(root, split, limit=n)]


def quantize_int8(
    fp32_path: str | Path, out_path: str | Path, reader: ImageCalibrationReader, per_channel: bool = True
) -> Path:
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    fp32_path, out_path = Path(fp32_path), Path(out_path)
    with tempfile.TemporaryDirectory() as tmp:
        pre = Path(tmp) / "pre.onnx"
        try:
            quant_pre_process(str(fp32_path), str(pre), skip_symbolic_shape=True)
        except Exception:  # pre-processing is an optimisation only
            shutil.copy(fp32_path, pre)
        quantize_static(
            str(pre),
            str(out_path),
            reader,
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=per_channel,
            calibrate_method=CalibrationMethod.MinMax,
        )
    return out_path


def convert_fp16(fp32_path: str | Path, out_path: str | Path) -> Path:
    """fp16 weights with fp32 graph inputs/outputs (``keep_io_types``)."""
    import onnx

    try:
        from onnxruntime.transformers.float16 import convert_float_to_float16
    except ImportError:  # pragma: no cover
        from onnxconverter_common.float16 import convert_float_to_float16
    model = convert_float_to_float16(onnx.load(str(fp32_path)), keep_io_types=True)
    onnx.save(model, str(out_path))
    return Path(out_path)


def file_sizes(paths: dict[str, str | Path]) -> dict[str, float]:
    return {k: Path(v).stat().st_size / 1e6 for k, v in paths.items() if Path(v).exists()}
