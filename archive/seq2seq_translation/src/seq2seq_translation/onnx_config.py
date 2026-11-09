"""Custom ONNX export config for M2M100 (notebook cells 13-16). Requires ``optimum``."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from optimum.exporters.onnx import main_export
from optimum.exporters.onnx.base import ConfigBehavior
from optimum.exporters.onnx.model_configs import TextSeq2SeqOnnxConfig
from optimum.utils import NormalizedSeq2SeqConfig
from transformers import AutoConfig


class CustomOnnxConfig(TextSeq2SeqOnnxConfig):
    """Seq2seq config that additionally exposes encoder / decoder / cross attentions as outputs."""

    NORMALIZED_CONFIG_CLASS = NormalizedSeq2SeqConfig

    @property
    def outputs(self) -> dict[str, dict[int, str]]:
        common_outputs = super().outputs

        if self._behavior is ConfigBehavior.ENCODER:
            for i in range(self._config.encoder_layers):
                common_outputs[f"encoder_attentions.{i}"] = {0: "batch_size"}
        elif self._behavior is ConfigBehavior.DECODER:
            for i in range(self._config.decoder_layers):
                common_outputs[f"decoder_attentions.{i}"] = {
                    0: "batch_size",
                    2: "decoder_sequence_length",
                    3: "past_decoder_sequence_length + 1",
                }
            for i in range(self._config.decoder_layers):
                common_outputs[f"cross_attentions.{i}"] = {
                    0: "batch_size",
                    2: "decoder_sequence_length",
                    3: "encoder_sequence_length_out",
                }
        return common_outputs

    @property
    def torch_to_onnx_output_map(self) -> dict[str, str]:
        if self._behavior is ConfigBehavior.ENCODER:
            # The encoder export returns the key "attentions".
            return {"attentions": "encoder_attentions"}
        return {}


def build_custom_onnx_configs(model_id: str) -> dict[str, Any]:
    config = AutoConfig.from_pretrained(model_id)
    base = CustomOnnxConfig(config=config, task="text2text-generation")
    return {
        "encoder_model": base.with_behavior("encoder"),
        "decoder_model": base.with_behavior("decoder", use_past=False),
        "decoder_with_past_model": base.with_behavior("decoder", use_past=True),
    }


def export_m2m100(
    model_id: str, output: str | Path, output_attentions: bool = True, no_post_process: bool = True
) -> Path:
    """Export encoder_model / decoder_model / decoder_with_past_model ONNX files into ``output``."""
    main_export(
        model_id,
        output=str(output),
        no_post_process=no_post_process,
        model_kwargs={"output_attentions": output_attentions},
        custom_onnx_configs=build_custom_onnx_configs(model_id),
    )
    return Path(output)
