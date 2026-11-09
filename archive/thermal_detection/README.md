# thermal_detection: inference optimisation for a thermal person detector

Purpose: take a small object detector, fine-tune it for **person detection in thermal (infrared) images**, export it
to **ONNX**, **quantise** it (static INT8 and fp16), **benchmark latency** and **compare accuracy** across the
PyTorch, ONNX fp32, fp16 and INT8 variants on the same test images. The point of the module is the optimisation and
measurement pipeline, not a state-of-the-art detector.

## Origin and an important caveat about the detector

The idea comes from the author's 2023 coursework notebook (Colab), which fine-tuned **YOLO-NAS-S** with the
`super_gradients` library (COCO-pretrained, 1 class `person`, batch 16, Adam, lr 5e-4 cosine, 10 epochs, AMP, EMA,
`PPYoloELoss`). Its saved output records mAP@0.50 of about 0.92 (best validation 0.921; the test cell prints 0.922 on a
9-batch test loader). That figure was **recorded in the author's 2023 Colab run, the weights were not retained, and it
has not been re-verified.**

**This module is a reproduction with a different detector, not the original YOLO-NAS model.**
`super-gradients` could not be installed here: it is no longer maintained, `pip install super-gradients` fails on
Python 3.11 (an old pinned dependency needs a source build with `cmake`) and has no resolvable wheel set on Python 3.10
(`ResolutionImpossible`). The module therefore uses **torchvision `ssdlite320_mobilenet_v3_large`** (COCO weights,
BSD-3 licensed code). Consequences: numbers here are not comparable to the notebook (different model, input size 320
instead of 640, different augmentations and loss, different metric implementation).

## Pipeline

```
YOLO-format data --train--> best.pt --export--> model_fp32.onnx (opset 17, fixed 1x3x320x320)
                                                  |-- (--with-nms) model_fp32_nms.onnx (NonMaxSuppression node)
                                                  |-- quantize --> model_int8.onnx (QDQ, calibrated), model_fp16.onnx
evaluate: PyTorch vs ONNX fp32 / fp16 / INT8, same images, same numpy post-processing, AP deltas
benchmark: batch 1, warmup, median / p95 per execution provider, actual session providers recorded
```

* `data.py`: YOLO-format loader and validator, split report, expected image-count checks.
* `models.py`: SSDLite wrapped so that every runtime returns decoded pre-NMS `boxes (1,A,4)` (xyxy, normalised) and
  `scores (1,A)` (person probability). The COCO head is **sliced to background + person**, so fine-tuning starts from
  the COCO person detector rather than a random head. Checkpoints are loaded with `torch.load(..., weights_only=True)`.
* `postprocess.py`: confidence filter + NMS in numpy, shared by all variants (so INT8 and fp32 are decoded identically).
* `metrics.py`: own COCO-style AP (101-point interpolation, greedy score-ordered matching), AP@0.5, AP@0.75 and
  AP@[.5:.95]. Unit tested against hand-computed cases. It has no crowd or area-range handling, so it will differ
  slightly from `pycocotools`.
* `export.py`, `quantize.py`, `evaluate.py`, `benchmark.py`, `train.py`, `cli.py`; shared helpers (providers, timing,
  report writing) come from `ort_common`.

## Dataset (never stored in this repository)

[Roboflow Universe "people-detection-thermal", version 5](https://universe.roboflow.com/roboflow-universe-projects/people-detection-thermal/dataset/5),
licence **CC BY 4.0** (attribute Roboflow Universe Projects). One class (`person`), YOLO format, 640x640. The full
copy used by the author has 21422 / 3061 / 1531 train / valid / test images (1.2 GB); a 1000 / 200 / 200 subset
(`thermal_recognition_short`) is used for quick runs.

Get it with your own Roboflow key, kept in an environment variable (never in a file in the repo):

```bash
pip install roboflow
export ROBOFLOW_API_KEY=...        # your own key from your Roboflow account settings
python -c "import os; from roboflow import Roboflow; \
Roboflow(api_key=os.environ['ROBOFLOW_API_KEY']).workspace('roboflow-universe-projects') \
.project('people-detection-thermal').version(5).download('yolov8', location='thermal_recognition')"
export THERMAL_DATA_DIR=/path/to/thermal_recognition     # or set data_dir in the config
thermal-detection prepare-check --set expected_counts="{train: 21422, valid: 3061, test: 1531}" --set subset=full
```

`THERMAL_DATA_DIR` wins over the config key `data_dir`. With `subset: short` and a parent directory that has no `train`
folder, `thermal_recognition_short` is appended.

## Reproduce the fine-tune on a single GPU (RTX 3060 6 GB)

```bash
pip install -e ".[thermal]"        # then a CUDA build of torch/torchvision from pytorch.org if desired
export THERMAL_DATA_DIR=/path/to/thermal_recognition
thermal-detection train --set subset=full --set train.epochs=10 --set train.batch_size=8   # AMP on by default
thermal-detection export    --set model.checkpoint=archive/thermal_detection/runs/best.pt --with-nms
thermal-detection quantize  --set model.checkpoint=archive/thermal_detection/runs/best.pt
thermal-detection evaluate  --set model.checkpoint=archive/thermal_detection/runs/best.pt --set evaluate.images=null
thermal-detection benchmark
```

Defaults are small (batch 8, AMP, seed 0, validation on 200 images per epoch); every value can be overridden with
`--set key.sub=value`. Outputs (`*.onnx`, JSON and Markdown reports) go to `out_dir` (`archive/thermal_detection/runs`,
git-ignored). No full training was run while building this module.

## Sanity run (COCO-pretrained detector, NOT fine-tuned)

These numbers only show that the pipeline works end to end. **They are not a result for the thermal task**: the
detector has seen no thermal data. Subset `short`, an evenly spaced slice of 200 test images chosen by `list_split(limit=200)` (158 person boxes; the
config default `evaluate.images` is 100, so this run used a larger limit than the default, and the exact command line
was not recorded), CPU only,
onnxruntime 1.31.1, torch 2.15 CPU.

| variant | AP@0.5 | AP@[.5:.95] | delta AP@0.5 vs PyTorch | file size |
| --- | --- | --- | --- | --- |
| PyTorch fp32 | 0.6714 | 0.3691 | 0 | n/a |
| ONNX fp32 | 0.6714 | 0.3691 | 0.0000 | 8.91 MB |
| ONNX fp16 (weights) | 0.6713 | 0.3669 | -0.0001 | 4.53 MB |
| ONNX INT8 (50 calibration images) | 0.6381 | 0.3492 | -0.0333 | 2.92 MB |

CPU latency, batch 1, 320x320, `CPUExecutionProvider` (the only provider available in that environment; no CUDA
build of onnxruntime), Intel 12-thread laptop CPU, warmup 30, 200 repeats, 4 intra-op threads, three consecutive runs
on a shared machine: fp32 median 13.5 / 13.6 / 17.7 ms (p95 20 to 28 ms); INT8 median 14.5 / 15.9 / 15.0 ms
(p95 20 to 27 ms). Run-to-run variation (also between 9 and 19 ms in earlier default-thread runs) is as large as the
fp32 vs INT8 difference, so **INT8 gave a 3x smaller file but no measurable CPU speed-up for this small depthwise
network** (fp16 latency was not measured). A GPU benchmark was not run.

## Licences

* Code in this module: see the repository licence.
* torchvision SSDLite COCO weights: trained on COCO by the torchvision team; torchvision code is BSD-3-Clause. COCO
  annotations are CC BY 4.0; check the torchvision weights documentation before commercial use.
* The original coursework used YOLO-NAS COCO weights from Deci's `super-gradients`, whose pretrained weights carry a
  **non-commercial licence**, and the package is **no longer maintained**. Not used here.
* Dataset: CC BY 4.0, Roboflow Universe Projects.

## Limitations

Coursework origin; a single run per configuration and no seeds sweep; no fine-tuned weights are committed or retained,
so no thermal accuracy is claimed for this module; a different detector from the original; own AP implementation
(unit tested but not cross-checked against pycocotools); INT8 accuracy depends on 50 calibration images chosen
deterministically from the training split; latency measured on a shared laptop CPU only.
