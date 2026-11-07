"""Detector construction (torch + torchvision; imported lazily by the commands that need them).

Detector: torchvision ``ssdlite320_mobilenet_v3_large`` with COCO weights. The export wrapper returns
decoded, pre-NMS outputs so every runtime (PyTorch, ONNX fp32 / fp16 / INT8) is post-processed by the same
numpy code in :mod:`thermal_detection.postprocess`:

* ``boxes``  (N, A, 4) xyxy, normalised to [0, 1]
* ``scores`` (N, A)    softmax probability of the 'person' class
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

PERSON_COCO_INDEX = 1  # torchvision COCO category id of 'person' (0 is background)


def _tv():
    import torch
    import torchvision

    return torch, torchvision


def build_ssdlite(num_classes: int = 1, pretrained: bool = True):
    """SSDLite320 with head classes = background + ``num_classes`` (COCO head sliced to background + person)."""
    from torchvision.models.detection import ssdlite320_mobilenet_v3_large
    from torchvision.models.detection.ssdlite import SSDLite320_MobileNet_V3_Large_Weights

    if pretrained:
        coco = ssdlite320_mobilenet_v3_large(weights=SSDLite320_MobileNet_V3_Large_Weights.COCO_V1)
    model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=num_classes + 1)
    if pretrained:
        _transfer(coco, model)
    return model


def _transfer(coco, model) -> None:
    """Copy every COCO tensor; for the classification convs keep only the background + person channels."""
    src = coco.state_dict()
    dst = model.state_dict()
    n_src = coco.head.classification_head.num_columns
    n_dst = model.head.classification_head.num_columns
    keep = [0, PERSON_COCO_INDEX][:n_dst]
    for k, v in src.items():
        if k not in dst:
            continue
        if v.shape == dst[k].shape:
            dst[k] = v.clone()
        elif "classification_head" in k and v.shape[0] % n_src == 0:
            anchors = v.shape[0] // n_src
            sliced = v.reshape(anchors, n_src, *v.shape[1:])[:, keep].reshape(anchors * n_dst, *v.shape[1:])
            if sliced.shape == dst[k].shape:
                dst[k] = sliced.clone()
    model.load_state_dict(dst)


def build_detector(cfg: dict[str, Any], pretrained: bool = True):
    """Model from config: loads ``model.checkpoint`` when set, else the COCO-pretrained detector (not fine-tuned)."""
    torch, _ = _tv()
    m = cfg["model"]
    ckpt = m.get("checkpoint")
    if ckpt:
        model = build_ssdlite(m["num_classes"], pretrained=False)
        state = torch.load(Path(ckpt), map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"] if "model" in state else state)
        return model
    return build_ssdlite(m["num_classes"], pretrained=pretrained)


def make_export_wrapper(model, input_size: int = 320, person_index: int = PERSON_COCO_INDEX):
    """Fixed-shape module: float NCHW [0,1] -> (boxes_xyxy_normalised, person_scores). Batch size 1."""
    torch, _ = _tv()
    from torchvision.models.detection.image_list import ImageList

    class _Wrap(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model.eval()
            self.size = input_size
            self.person_index = person_index
            with torch.no_grad():
                x = torch.zeros(1, 3, input_size, input_size)
                feats = list(self.model.backbone(self._norm(x)).values())
                anchors = self.model.anchor_generator(ImageList(x, [(input_size, input_size)]), feats)[0]
            self.register_buffer("anchors", anchors)

        def _norm(self, x):
            return (x - 0.5) / 0.5  # SSDLite320 image_mean = image_std = 0.5

        def forward(self, x):
            feats = list(self.model.backbone(self._norm(x)).values())
            out = self.model.head(feats)
            logits, reg = out["cls_logits"], out["bbox_regression"]
            probs = torch.softmax(logits, dim=-1)[..., self.person_index]
            boxes = self.model.box_coder.decode_single(reg[0], self.anchors)[None] / float(self.size)
            return boxes.clamp(0.0, 1.0), probs

    return _Wrap().eval()


def torch_forward(wrapper, img_nchw):
    """Run the wrapper on a numpy float32 NCHW array; returns numpy (boxes (A,4), scores (A,))."""
    torch, _ = _tv()
    with torch.no_grad():
        b, s = wrapper(torch.from_numpy(img_nchw))
    return b[0].numpy(), s[0].numpy()
