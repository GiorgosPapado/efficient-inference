# Training handover: OFA transformer, unfinished runs

Written 2026-12-12. **State: partial.** The supernet (seed 0), latency predictor and search are done; 4 of 20 standalone runs are done. Single-seed sanity level. Details: `docs/training/ofa_resume/REPORT.md`; setup: `ofa_transformer/GPU_GUIDE.md`.

## Setup (Windows, Python 3.12)

```powershell
git clone https://github.com/GiorgosPapado/efficient-inference.git; cd efficient-inference
py -3.12 -m venv .venv-gpu; .\.venv-gpu\Scripts\Activate.ps1
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
pip install -e ".[ofa,dev]"
python -m pytest tests -q
```

Old working versions: numpy 2.5.4, scikit-learn 1.9.1, scipy 1.18.1, onnx 1.23.2, onnxruntime 1.31.1.

## Rebuild data and supernet (`runs/` is not in git)

```powershell
ofa-transformer prepare-data --set split.search_val_subjects=4 --set output.out_dir=runs/ofa_data_sv
ofa-transformer train-supernet --set device=cuda --set device_strict=true --set data.dir=runs/ofa_data_sv --set run.out_dir=runs/ofa_train_gpu --set run.id=gpu-main
```

`prepare-data` downloads the public UCI EMG zip. Compare the npz hashes with `docs/training/ofa_resume/data_manifest.json`; if they differ, the old results are not comparable. The supernet took about 31 min on the RTX 3060 Laptop. A retrained supernet is not bit-identical, so either copy the old `runs/ofa_train_gpu/gpu-main/` folder by drive, or recompute the supernet column for all 10 candidates.

Then restore the candidate architectures:

```powershell
New-Item -ItemType Directory -Force runs/ofa_report | Out-Null
Copy-Item -Recurse docs/training/ofa_resume/* runs/ofa_report/
```

## Remaining runs

For `<cNN>` in c04..c09 with `ce_only`, and c00..c09 with `compute_matched` (16 runs, about 3-16 min each measured for `ce_only`):

```powershell
ofa-transformer train-standalone --set device=cuda --set device_strict=true --set data.dir=runs/ofa_data_sv --set run.out_dir=runs/ofa_train_gpu --set run.id=sa-<cNN>-<variant> --arch runs/ofa_report/archs/<cNN>.json --variant <variant>
```

Copy the four finished `sa-c0*-ce_only` run folders from the old PC, or re-run them too. Then seeds 1 and 2:

```powershell
ofa-transformer train-supernet --set device=cuda --set device_strict=true --set data.dir=runs/ofa_data_sv --set run.out_dir=runs/ofa_train_gpu --set run.id=gpu-seed1 --set seed=1
```

(and `gpu-seed2` with `seed=2`). Then Kendall tau over all 10 with a bootstrap CI.

## Rules

Never evaluate the test split during experiments (`gpu-main` was scored once on 2026-12-19, see `results/ofa/test/`). Watch temperature: the old laptop reached 92-95 C. Weights stay out of git.

The archived `thermal_detection` fine-tune is separate and optional: it needs a thermal dataset and a decision. The archived BERT and translation notebooks are ONNX optimisation work with no training loop.
