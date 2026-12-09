# Position and Orbit Estimation from Space Images

Zhuoyuan Liu, Florida State University, CIS5930 Projects in Data Science, December 2026.

Four experiments use images captured in *Elite Dangerous* to estimate a spacecraft position or planetary orbit. The repository contains the analysis code, prepared image measurements, scored predictions, and commands for rebuilding the report exhibits.

| Experiment | Main result |
|---|---|
| Interstellar star fields | The geometric map recovered all 13 views in 12 system holdouts. Mean position error was 0.620 light-years when each system received equal weight. |
| Near a black hole | The appearance model achieved a 97.8 km median error on interleaved captures and 555.1 km with whole capture sessions withheld. Linear interpolation achieved 93.8 km on the interleaved split. |
| Near a moon | Stars and the limb yielded 0.601 km median surface error. Limb geometry yielded 0.199 km median altitude error. The terrain-only control produced 0 geographic fixes on 18 targets. |
| Planetary orbits | All three periods were within 0.04% of the journal reference. The original fit used spacecraft-to-planet ranges. A second fit used spacecraft-to-star distances. |

## Setup

Run these commands from the repository root with Python 3.13 and a virtual environment.

```sh
python -m pip install -r requirements.txt
```

Install the extra dependency for the black-hole training rerun.

```sh
python -m pip install -r requirements-ml.txt
```

To use an NVIDIA GPU, install a PyTorch build for your CUDA driver and pass `--device cuda`. The recorded neural run used PyTorch 2.9.1 with CUDA 12.8. The command defaults to CPU. Numerical differences across hardware or library builds are possible.

## Refit the main experiments

These commands start from the included image measurements. They write outputs to `build/`. The stored predictions and auxiliary result tables in `data/` provide the inputs for rebuilding the paper exhibits.

```sh
python run_experiment.py stars
python run_experiment.py black-hole --steps 520
python run_experiment.py moon
python run_experiment.py orbits
```

The stellar run rebuilds twelve training maps before localizing each withheld system. Add `--fold 1` to run only the first holdout. The black-hole script trains a feature predictor separately on each group split, using a fixed seed of 20261115 and removing near duplicates across train/test boundaries. The moon script solves the anchor alignment using stored limb measurements and relative star rotations. The orbit script reproduces the original shared-mass fit and its conditional holdout check from accepted tracks and preliminary fits. Its holdout uses tracks and initialization derived from the full sequence. The alternative scale controls, shell and volumetric comparisons, and some baseline predictions are supplied as saved results.

## Rebuild report exhibits

Use any of these commands from the repository root. Tables are exported as CSV and figures as PDF or JPEG in `build/exhibits/`.

| Exhibit | Command |
|---|---|
| Table 1 · Notation | `python reproduce.py table1` |
| Table 2 · Dataset counts and references | `python reproduce.py table2` |
| Table 3 · Main comparisons | `python reproduce.py table3` |
| Table 4 · Original orbital elements | `python reproduce.py table4` |
| Figure 1 · Example captures | `python reproduce.py figure1 --deck private-inputs/Image_Based_Space_Navigation_Final_v1.pptx` |
| Figure 2 · Capture and track coverage | `python reproduce.py figure2` |
| Figure 3 · Measurement workflows | `python reproduce.py figure3` |
| Figure 4 · Lunar star correspondences | `python reproduce.py figure4 --moon-images private-inputs/moon` |

Two exhibits use original artwork from the capture campaign. Use the presentation shared with the course for Figure 1. For Figure 4, place the two original moon images `20261106165533_1.jpg` and `20261106165543_1.jpg` in `private-inputs/moon/`. The recorded 82 pairs of pixel coordinates are included in `data/moon/star_pairs.json`.

## Data and processing

The public inputs are compact, derived measurements rather than a game image archive.

- **Stars.** The pipeline selects compact peaks from masked sky views and records intensity centroids, local RootSIFT descriptors, color, and relative brightness. The release includes those measurements, reference rotations and focal lengths, and training/scoring coordinates in light-years.
- **Black hole.** Each labeled position was reconstructed using rear-sky alignment and displayed range. Clean forward images were resized, tone-compressed, and pooled to 40 × 25 feature grids. `image_channels` in the model code contains this preprocessing. The release includes the pooled grids, masks, provisional coordinates in kilometers, and capture groups.
- **Moon.** The input tables carry limb directions, limb-derived altitudes, matched stellar coordinates and pairwise rotations, and HUD labels for the designated anchors and evaluation targets. Altitude and surface distance are reported in kilometers.
- **Orbits.** The input tables carry timestamps, accepted parent-aligned pixel coordinates, and selected range measurements in light-seconds. The included journal reference contains only the orbital quantities used for scoring. The period inputs use hours and the reported orbital lengths use kilometers.

All four experiments use a rendered game environment. The conclusions apply to the recorded capture and evaluation protocols. See [data provenance](data/README.md) for the records underlying the release.
