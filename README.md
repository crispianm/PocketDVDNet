# PocketDVDNet

**Realtime Video Denoising for Real Camera Noise** — official reproduction repository for the ICASSP 2026 paper ([arXiv:2601.16780](https://arxiv.org/abs/2601.16780)).

PocketDVDNet is a 0.64 M-parameter video denoiser distilled from a Shift-Net teacher under a physics-informed, multi-component camera noise model. It processes 5-frame temporal windows through two cascaded U-Net stages, needs **no noise map at inference**, and denoises 480p video at real-time rates on a consumer GPU.

| | Params | DAVIS PSNR / SSIM | Set8 PSNR / SSIM | Speed (480p) |
|---|---|---|---|---|
| **PocketDVDNet** | **0.64 M** | **35.67 dB / 0.939** | **34.04 dB / 0.925** | **62 FPS** |

Numbers measured with this repository (`stages/04_evaluate.py --fast`, representative noise seed 99, skimage SSIM) on an RTX 4090. They differ slightly from the paper tables, which used a legacy SSIM implementation; the evaluation here is the honest, reproducible protocol. Speed is the tiled full-frame path used by the evaluator; the live demo with FP16 is faster still.

## Installation

Requires [uv](https://docs.astral.sh/uv/) and Python ≥ 3.10.

```bash
git clone https://github.com/crispianm/PocketDVDNet
cd PocketDVDNet
uv run python scripts/bootstrap.py   # uv sync + pinned Shift-Net checkout + config checks
```

The Shift-Net teacher (external, pinned commit) is only needed for training stages 2–3. Inference and evaluation work straight after `uv sync`.

## Pretrained checkpoints

| File | What it is | Where |
|---|---|---|
| `pocketdvdnet.pt` | Paper student checkpoint (v1.0), 7.8 MB | committed in `checkpoints/`, also on [Releases](https://github.com/crispianm/PocketDVDNet/releases) |
| `pocketdvdnet_v1.1.pt` | v1.1 student, fine-tuned with the repaired pipeline | [Releases](https://github.com/crispianm/PocketDVDNet/releases) |
| `shift-net_retrained.pth` | Shift-Net teacher retrained on the realistic noise model, 55 MB | [Releases](https://github.com/crispianm/PocketDVDNet/releases) or [Google Drive](https://drive.google.com/drive/folders/1Wdt6XGlgTEQQxAOoicfnk463ZP__ox1I?usp=drive_link) |

Place downloads in `./checkpoints/`.

## Denoise a video (or webcam)

```bash
uv run python scripts/live_video_inference.py --source 0                        # webcam
uv run python scripts/live_video_inference.py --source input.mp4 \
    --output-video denoised.mp4 --no-display                                    # file
```

The demo keeps a rolling 5-frame window and runs tiled center-frame inference, FP16 by default on CUDA. `--compile` enables `torch.compile` for extra throughput.

## Evaluate

Datasets are expected under `$DATA_ROOT` (see layout below).

```bash
export DATA_ROOT=/absolute/path/to/data

# Paper protocol: uniform-sampled noise, seed sweep 1..99 (slow, exact)
uv run python stages/04_evaluate.py --config configs/paper/eval_downloaded_student.yaml
uv run python stages/04_evaluate.py --config configs/paper/eval_downloaded_student_set8.yaml

# Same protocol, representative seed 99 only (fast)
uv run python stages/04_evaluate.py --config configs/paper/eval_downloaded_student.yaml --fast

# CSV-driven realistic noise protocol
uv run python stages/04_evaluate.py --config configs/paper/eval_downloaded_student_realistic.yaml
```

Each run writes `metrics.json` (PSNR, SSIM, FPS, parameter count) to its `output_dir`.

## Train from scratch

The pipeline mirrors the paper's stages. Each stage validates its inputs before starting and writes `best.pt` / `summary.json` artifacts.

| Stage | Paper § | Command |
|---|---|---|
| 1. Prune FastDVDNet with OBProxSG | 2.1 | `uv run python stages/01_prune_fastdvdnet.py --config configs/paper/prune.yaml` |
| 2. Retrain Shift-Net teacher on realistic noise | 2.3 | `uv run python stages/02_train_teacher.py --config configs/paper/teacher.yaml` |
| 3. Distill PocketDVDNet | 2.4 | `uv run python stages/03_distill_pocketdvdnet.py --config configs/paper/distill.yaml` |
| 4. Evaluate | 3 | `uv run python stages/04_evaluate.py --config configs/paper/eval.yaml` |

Shortcuts:

- Skip stage 2 with the downloaded teacher: `--config configs/paper/distill_from_downloaded_teacher.yaml`
- Fine-tune from a released checkpoint (`student_init` in the config): `--config configs/paper/finetune.yaml`
- Stage 1's output recipe (`pocketdvdnet_recipe.json`) is the contract between pruning and distillation; the published recipe is committed at `configs/paper/pocketdvdnet_recipe.json`.

Distillation noise: `noise_protocol: legacy_uniform` (default; what the published checkpoint was trained with) samples the five noise components uniformly per iteration. `csv_realistic` samples parameter rows from `dataloaders/predicted_labels.csv` instead.

### Dataset layout

```text
$DATA_ROOT/
├── train/          # clean training sequences (paper: BVI-AOM + DAVIS train frames)
│   └── <sequence>/00000.png ...
├── DAVIS_val/      # DAVIS validation sequences
│   └── <sequence>/00000.jpg ...
└── Set8/
    └── <sequence>/00000.png ...
```

- DAVIS: <https://davischallenge.org/> · Set8: from the [FastDVDNet repo](https://github.com/m-tassano/fastdvdnet) · BVI-AOM: <https://fan-aaron-zhang.github.io/BVI-AOM/>

## Using the model in your own project

```python
import torch
from models import PocketDVDNet, load_pocketdvdnet_checkpoint

model = PocketDVDNet()                      # published recipe, 643k params
load_pocketdvdnet_checkpoint(model, "checkpoints/pocketdvdnet.pt")
model.eval()

# x: [B, 15, H, W] — five RGB frames packed on the channel axis, values in [0, 1]
denoised_center_frame = model(x)            # [B, 3, H, W]
```

For whole sequences use `workflow.inference.denoise_sequence` (sliding temporal window + tiling), which is what the evaluator and live demo use.

## Repository map

```text
models/         PocketDVDNet + FastDVDNet definitions, Shift-Net teacher wrapper
dataloaders/    training/validation datasets and the two noise models
workflow/       stage implementations (prune / teacher / distill / evaluate)
stages/         thin CLI entry points for the four stages
configs/paper/  committed configs reproducing the paper
scripts/        bootstrap, live demo, smoke tests
train_method/   OBProxSG sparsity-inducing optimizer
```

Maintainer smoke checks: `uv run python scripts/verify_smoke.py --mode stages` (tiny end-to-end run) and `--mode checkpoints` (downloaded-checkpoint loading + eval).

## Citation

```bibtex
@inproceedings{morris2026pocketdvdnet,
  title     = {PocketDVDNet: Realtime Video Denoising for Real Camera Noise},
  author    = {Morris, Crispian and Dexter, Imogen and Zhang, Fan and Bull, David R. and Anantrasirichai, Nantheera},
  booktitle = {IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  year      = {2026}
}
```

## License and acknowledgements

GPL-3.0 (see `LICENSE`) — the model and data pipeline derive from [FastDVDNet](https://github.com/m-tassano/fastdvdnet) (GPL-3.0). The teacher architecture is [Shift-Net](https://github.com/dasongli1/Shift-Net), pulled as a pinned external checkout by `scripts/bootstrap.py`. The noise model follows Lin et al.'s physics-informed multi-component formulation.
