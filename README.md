# Pottery profile completion

This repository contains the model code for a study of small flat-bottomed jars at Sanxingdui. A conditional GAN completes a two-dimensional left-half profile from a rim sherd. Template registration produces several candidate alignments for each sherd. An independently trained SimCLR encoder represents complete vessels and candidate profiles in the same feature space.

**Scope.** The repository contains source code only. It excludes archaeological data, scans, individual specimen records, model weights and research outputs. The workflow starts with binary profiles. A candidate represents one possible vessel form. Its rank measures the fit of the observed rim to a template. A high rank alone cannot establish the original vessel form or date.

## Files

| File | Function |
| --- | --- |
| `model.py` | FFC generator, discriminator, foreground preservation, shared dataset and image helpers |
| `train.py` | Vessel-level splitting, simulated rim masking, seven generator losses and training |
| `validate.py` | Completion of held-out profiles under standardised masking, with L1, MSE, Dice and SSIM |
| `test.py` | Registration of independent sherds, Top-k retrieval and candidate generation |
| `simclr.py` | Contrastive training, frozen 512-dimensional features, PCA and joint t-SNE coordinates |

Each command imports only `model.py` from this repository. The commands exchange run files on disk. None launches another script.

## Inputs

Supply two flat directories of 128 × 128 grayscale PNG files. Use white foreground (255) on black (0), with the rim at the top and the vessel axis to the right. Keep a black margin around the foreground.

- **Complete profiles** should use a common scale and position. A vessel can have several longitudinal sections. A CSV manifest must give each PNG filename, its vessel identifier and a stratum for splitting. Use the same identifier and stratum for all sections of a vessel. A single common stratum is sufficient for unlabelled collections.
- **Test sherds** each require one independent rim PNG. The registration search estimates scale, orientation and position. Only filenames are required. Keep test sherds separate from training vessels.

Illustrative CSV schema with fictitious identifiers:

```csv
file,group_id,phase
jarA_profile_000deg.png,jarA,A
jarA_profile_030deg.png,jarA,A
jarB_profile_000deg.png,jarB,B
```

The manifest covers every complete profile. Phase is used to stratify the split. Neither neural network receives phase as an input. The template bank and the feature comparison use one view per vessel, preferring the suffix `_profile_000deg.png` and otherwise taking the first filename in alphabetical order.

## Local workflow

Use Python 3.10 or 3.11 with a compatible PyTorch and torchvision pair. Run commands from this directory. Replace the example paths with local paths. Use a fresh output directory for each experiment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**1. Train the GAN.** The default split assigns approximately 90% of independent vessels to training. Adjust the split for small collections so that both sets contain vessels. Each batch size must fit within the number of training images.

```bash
python train.py --data-dir inputs/complete --manifest inputs/manifest.csv \
  --out-dir runs/gan --epochs 60 --batch-size 32
```

The generator takes a masked profile and a 100-dimensional latent vector. It combines six FFC residual blocks with a decoder and preserves the observed foreground. Training retains the upper 20–50% of profile height. The generator objective combines adversarial, L1, Dice, edge, total variation, latent consistency and gap losses. The run directory stores the split, training and validation manifests, settings, history and checkpoints. The lowest validation L1 selects `checkpoints/G_best.pth`.

**2. Validate on held-out complete vessels.**

```bash
python validate.py --data-dir inputs/complete --run runs/gan --out-dir runs/validation
```

The output contains simulated rims, binary completions, per-image metrics and their means. L1, MSE and SSIM use foreground probabilities. Dice and exported masks use a threshold of 0.5. This command evaluates the standardised input condition.

**3. Complete independent rim sherds.**

```bash
python test.py --data-dir inputs/complete --test-dir inputs/rims \
  --run runs/gan --out-dir runs/test --top-k 5
```

The script builds templates from training vessels only and searches over four rim heights, seven scales and rotations from −15° to +15° in 3° steps. It aligns foreground centroids and ranks registrations by IoU minus a position penalty. Each vessel contributes at most one candidate. The latent vector is fixed across candidates for the same sherd.

Inspect `aligned/` alongside `candidates/`. The file `candidates.csv` links each prediction to the input, rank, template, rim ratio, scale, angle, translation, IoU and score. Fewer than five matches are possible. See `unmatched.csv` for rejected inputs.

**4. Train the SimCLR encoder and compare profiles.**

```bash
python simclr.py --data-dir inputs/complete --run runs/gan \
  --test-results runs/test --out-dir runs/simclr --epochs 80 --batch-size 128
```

The encoder learns from paired augmentations of training profiles. Its ResNet-18 backbone produces 512 features before a 128-dimensional projection head. The lowest mean training NT-Xent loss selects the encoder. The frozen backbone then embeds one reference profile per vessel and the Top-1 completions. Use `--max-rank 5` to include more candidates, or omit `--test-results` to analyse complete vessels alone.

Rows in `features.npy` follow the order of `embedding.csv`. Scaling and PCA are fitted on training references. The t-SNE projection is fitted jointly and can change when candidates are added. Use at least two distinct training vessels and a contrastive batch size of at least two.

## Implementation notes

This compact edition keeps the model architectures and losses and simplifies the research workflow. It accepts arbitrary phase labels, fixes validation noise across epochs, averages validation L1 over images and restricts template selection to one training view per vessel. It excludes scan processing, separate random-pose experiments and manuscript plotting scripts. Reproducing the numerical study results requires the original inputs and experiment settings.

## Rights

Copyright © 2026 Suhui Liu. All rights reserved. The code is visible for inspection. No commercial use or redistribution is authorised by this repository. See [LICENSE](LICENSE).
