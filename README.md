# High-speed Imaging through Turbulence with Event-based Light Fields

**Yu-Hsiang Huang, Levi Burner, Sachin Shah, Ziyuan Qu, Adithya Pediredla, Christopher A. Metzler**

**ECCV 2026** &nbsp;·&nbsp; [arXiv:2603.14023](https://arxiv.org/abs/2603.14023)

Official implementation. If you use this code, please [cite the paper](#citation).

This repository builds on [Timo Stoffregen's `event_cnn_minimal`](https://github.com/TimoStoff/event_cnn_minimal)
(*Reducing the Sim-to-Real Gap for Event Cameras*, ECCV 2020) and the E2VID reconstruction
architecture. See [Acknowledgements](#acknowledgements).

---

## Contents
- [Installation](#installation)
- [Pretrained models](#pretrained-models)
- [Dataset](#dataset)
- [Training](#training)
- [Inference](#inference)
- [Evaluation](#evaluation)
- [Reproducing the paper's test sets](#reproducing-the-papers-test-sets)
- [Repository layout](#repository-layout)
- [Acknowledgements](#acknowledgements)
- [Citation](#citation)

---

## Installation

Clone the repository **with submodules**:

```bash
git clone --recursive git@github.com:justhowww/lf-event-turbulence.git
cd lf-event-turbulence
```

If you already cloned without `--recursive`:

```bash
git submodule update --init --recursive
```

Create the environment (conda recommended):

```bash
conda env create -f environment.yml
conda activate event_cnn
```

or with pip into an existing Python 3.9 environment:

```bash
pip install -r requirements.txt
```

Notes:
- For a specific CUDA build of `torch`/`torchvision`, install them following the
  [PyTorch selector](https://pytorch.org/get-started/locally/) before running the
  commands above.
- `pyiqa` (used by the evaluation script) downloads LPIPS weights from the network
  on first run.

## Pretrained models

Download the pretrained checkpoints and place them in `ckpts/`:

- `cv_best.pth` — center-view (single-view) model, trained for 256×256 event input
- `cv_high_res_best.pth` — center-view model for high-resolution (768×768) event input;
  used for the center-view numbers on the synthetic `test/` split (the `view_cv` view)
- `lf_best.pth` — light-field (multi-view) model (256×256 per view)

> **Download:** [Google Drive](https://drive.google.com/drive/folders/1Jxtz-sR44AT2iIo4VIXBIOZ-ujV7pwBr?usp=sharing)

## Dataset

Models are trained and evaluated on light-field event clips. Each clip is a directory of
`view_*` sub-aperture views plus ground-truth frames:

```
<clip>/
    images.npy            # ground-truth frames
    images_ts.npy
    dataset_config.json   # sensor_resolution, data_source
    view_00/ ... view_08/ # per-view events
```

> **Example inference data:** [Google Drive](https://drive.google.com/drive/folders/1AGbatGUOj0U4A3zW5o3tJV-NHEYpIPc4?usp=sharing)
> — a small, already-parsed clip to try inference end-to-end with no preprocessing
> (see [Inference](#inference)).
>
> **Full dataset:** [Google Drive](https://drive.google.com/drive/folders/1nuxdzA3fsgPwsNWyqt9LVE0Qh2Bu9Z-N?usp=sharing)

The **synthetic** splits (`train/`, `val/`, `test/`) ship **compact sources** — per-view
`events.h5` (from [v2e](https://github.com/SensorsINI/v2e)) plus ground truth — and must be
expanded once with `data_prep/parse_h5_to_memmap.py` into the `.npy` memmaps the loaders
read. The **real** split (`real_test/`) ships the expanded memmaps directly (no parsing).

The data-preparation commands live with the workflow that needs them: see
[Training](#training) for the train/val splits and
[Reproducing the paper's test sets](#reproducing-the-papers-test-sets) for `test/` and
`real_test/`. The example configs use placeholder paths (`/path/to/...`); point them at
your data by editing the config or via CLI overrides (shown below).

## Training

**Prepare the data.** Download the `train/` and `val/` splits, expand the compact
`events.h5` into memmaps, and build the CSV index the loaders read (`data_file` fields):

```bash
# 1. expand events.h5 -> per-view .npy memmaps (run on each split root)
python data_prep/parse_h5_to_memmap.py --data_root /path/to/lf_ev_turb_data/train
python data_prep/parse_h5_to_memmap.py --data_root /path/to/lf_ev_turb_data/val
# 2. build a clip-path index per split (repeat --clips_dir to combine roots)
python data_prep/make_csv.py --clips_dir /path/to/lf_ev_turb_data/train/lf \
    --output /path/to/lf_ev_turb_data/train.csv
python data_prep/make_csv.py --clips_dir /path/to/lf_ev_turb_data/val/lf \
    --output /path/to/lf_ev_turb_data/val.csv
```

**Train.** Training is config-driven. Pick a config from `config/` (each selects a model
architecture, data loaders, losses, and training schedule):

```bash
python train.py -c config/e2vid_center_view.json
```

Data and output paths can be overridden on the command line without editing the JSON:

```bash
python train.py -c config/e2vid_center_view.json \
    --data_file            /your/data/train.csv \
    --valid_data_file      /your/data/val.csv \
    --valid_real_data_file /your/data/real_data/val.csv \
    --save_dir             ./checkpoints/my_run
```

## Inference

The recommended entry point is the YAML-driven runner, which expands a config into
per-clip `inference.py` commands. Start from `config/inference/example.yaml` (a minimal
working config) and see `config/inference/template.yaml` for every available option.

**Quick start** with the [example inference data](#dataset): download and extract it, place
the checkpoints in `ckpts/`, then set the `glob_subdirs` field in `config/inference/example.yaml`
to the extracted `inference/` directory:

```yaml
datasets:
  example:
    glob_subdirs: /path/to/lf_ev_turb_data/inference   # every clip subdir is reconstructed
```

```bash
# preview the commands without running them:
python scripts/run_inference.py config/inference/example.yaml --dry-run
# run (writes frames to ./outputs/inference/{center_view,lf_view}/<clip>/output/):
python scripts/run_inference.py config/inference/example.yaml
```

To reproduce the paper's test-set numbers, see
[Reproducing the paper's test sets](#reproducing-the-papers-test-sets) below.

## Evaluation

Compute MSE / PSNR / SSIM / LPIPS (and optional MS-SSIM, temporal metrics) against the
ground-truth frames. Start from `config/evaluation/example.yaml` and see
`config/evaluation/template.yaml` for every available option:

```bash
python scripts/run_evaluation.py config/evaluation/example.yaml \
    --skip-initial 5 --save-metrics results/metrics.json
```

Useful flags: `--skip-initial N` (skip warmup frames), `--itf` / `--ewarp` (temporal
metrics), `--dry-run`. Run `python scripts/run_evaluation.py --help` for all options.

## Reproducing the paper's test sets

Set each config's `data_root` to your dataset root first (or edit the placeholder paths).
Inference writes to `output_root/output_subdir/<clip>/output/`; the matching eval config
reads the same location, so run inference then eval.

### Synthetic test (`test/`)

Each `test/` clip carries **both** model inputs at once — the 9 light-field views (256)
and a dedicated high-res center view (`view_cv`, 768). 

```
test/clip_243_medium/
    images.npy                # light-field GT, 256x256   (gt_view: "")
    dataset_config.json       # sensor_resolution: [256, 256]
    view_00/ ... view_08/     # 9 light-field views (256), events.h5
    view_cv/                  # dedicated center view (768)
        events.h5
        images.npy            # center-view GT, 768x768   (gt_view: "view_cv")
        dataset_config.json   # sensor_resolution: [768, 768]
```

```bash
python data_prep/parse_h5_to_memmap.py --data_root /path/to/lf_ev_turb_data/test
python scripts/run_inference.py  config/inference/test.yaml
python scripts/run_evaluation.py config/evaluation/test.yaml \
    --save-metrics results/test_metrics.json
```

`test.yaml` runs the high-res center-view model (`cv_high_res_best.pth`) on `view_cv` and
the light-field model (`lf_best.pth`) on the 9 views. Evaluation reports three conditions:
`center_view` (768), `center_view_downsampled` (768→256, comparable to LF), and `lf_view`
(256).

### Real test (`real_test/`)

`real_test/` holds **real captured** clips (172×172, 9 views). It ships expanded memmaps —
**no parsing needed**. Each clip pairs the event views with a temporal-aligned no-turbulence capture (and a side-by-side `vis.mp4` for inspection):

```
real_test/clip_243/
    dataset_config.json
    view_00/ ... view_08/        # INPUT: events_{xy,ts,p}.npy, image_event_indices.npy,
                                 #        images.npy, images_ts.npy
    reference/view_04/
        images.npy               # EVAL GT: no-turbulence reference (gt_view: reference/view_04)
        vis.mp4                  # turbulent input (left) | GT (right)
```

```bash
python scripts/run_inference.py  config/inference/real_test.yaml
python scripts/run_evaluation.py config/evaluation/real_test.yaml \
    --skip-initial 5 --bottom-align --save-metrics results/real_test_metrics.json
```

`real_test.yaml` runs `cv_best.pth` and `lf_best.pth` on the 172×172 clips with
`flip_voxels_vertical`; the eval scores against `reference/view_04/images.npy` with
`flip_gt` and a small `border_crop` to remove the padded-event border. `--bottom-align`
aligns the last predicted frame to the last GT frame (the real recon and reference differ
by a few warmup frames).

## Repository layout

```
config/            training (JSON) and inference/evaluation (YAML) configs
data_loader/       memmap / HDF5 datasets and data loaders
model/             model architectures and loss functions
trainer/           training loop
utils/             helpers (voxel formation, augmentation, metrics, ...)
scripts/           inference and evaluation runners
inference.py       single-clip inference entry point
train.py           training entry point
```

## Acknowledgements

This code is based on and reuses components from:
- [`event_cnn_minimal`](https://github.com/TimoStoff/event_cnn_minimal) — Timo Stoffregen et al.
- [`events_contrast_maximization`](https://github.com/TimoStoff/events_contrast_maximization) (bundled) and [`event_utils`](https://github.com/TimoStoff/event_utils) (submodule)
- [PerceptualSimilarity](https://github.com/cedric-scheerlinck/PerceptualSimilarity) (LPIPS; bundled with local modifications for packaging, modern scikit-image, and DDP)


## Citation

```bibtex
@misc{huang2026highspeedimagingturbulenceeventbased,
      title={High-speed Imaging through Turbulence with Event-based Light Fields}, 
      author={Yu-Hsiang Huang and Levi Burner and Sachin Shah and Ziyuan Qu and Adithya Pediredla and Christopher A. Metzler},
      year={2026},
      eprint={2603.14023},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2603.14023}, 
}
```

## License

See [LICENSE](LICENSE).
