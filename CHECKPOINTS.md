# Checkpoints

Public checkpoints of PocketDVDNet. All are inference weights for the same 0.64 M-parameter architecture (643,236 trainable parameters), loaded with `models/pocketdvdnet.py::load_pocketdvdnet_checkpoint`. Download them from the GitHub releases and verify them with the sha256 sums below.

| Checkpoint | Release | sha256 | What it is |
|---|---|---|---|
| `pocketdvdnet.pt` | [v1.0](https://github.com/crispianm/PocketDVDNet/releases/tag/v1.0) | `78320cdac1054adbc6895adb678a60dd874f572f1503060df8fb678ae6c2b78f` | The ICASSP 2026 paper student: 3-channel input (RGB), no noise map. Run `out5`, epoch 66, iteration 100,000, distilled from the retrained G-Shift Net teacher on the paper's realistic noise model. Also committed at `checkpoints/pocketdvdnet.pt`. |
| `shift-net_retrained.pth` | [v1.0](https://github.com/crispianm/PocketDVDNet/releases/tag/v1.0) | `12157a0f31515987f18ae3cd47e78a66757b58aefcbfbbfa11bc8fd17bd3c597` | The G-Shift Net teacher retrained on the paper's realistic noise model (BVI-AOM, 100k iterations). Used for distillation. |
| `pocketdvdnet_v2.pt` | [v2.0](https://github.com/crispianm/PocketDVDNet/releases/tag/v2.0) | `c076e6a616f82d4dce58c6ae376b228a1f13c66c18ee23139bc91bb05016cb97` | v2: retrained from scratch on ELVIS noise (BVI-AOM and DAVIS train data). EMA weights of the best-validation state, iteration 105k (BVI-AOM validation 32.158 dB). Same weights as the `ema_state` of the `train_paper_data` run's `best.pt`. |
| `pocketdvdnet_v2_bbc.pt` | [v2.0](https://github.com/crispianm/PocketDVDNet/releases/tag/v2.0) | `41727ccaf0adc18dbd71280c2298b6ac03bff8883025110f3ed133e4f0f1dc41` | v2-BBC: v2.x `BBC3_S3ft_fast`, fine-tuned for 60k iterations on a noise mix calibrated on BBC Springwatch R&D recordings, BatchNorm recalibrated. Chosen by its look on BBC footage. |

Scores for v2 and v2-BBC on the ELVIS test sets are in the [v2.0 release notes](https://github.com/crispianm/PocketDVDNet/releases/tag/v2.0). Each model is best on the noise it was trained on, so use `pocketdvdnet.pt` to reproduce the paper's setting.

## Verify

```bash
sha256sum pocketdvdnet.pt shift-net_retrained.pth pocketdvdnet_v2.pt pocketdvdnet_v2_bbc.pt
```

## Other checkpoints

The weights of the other models in the thesis (pruned and distilled students, retrained FastDVDnet, VRT, DSTNet, v2.x sweep runs) are not part of the public releases.
