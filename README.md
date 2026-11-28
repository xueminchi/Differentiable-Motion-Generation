# Safe Dynamic Motion Generation in Configuration Space Using Differentiable Distance Fields

[![ICRA 2025](https://img.shields.io/badge/ICRA-2025-blue.svg)](https://arxiv.org/abs/2412.16456)
[![arXiv](https://img.shields.io/badge/arXiv-2412.16456-b31b1b.svg)](https://arxiv.org/abs/2412.16456)
[![Project Page](https://img.shields.io/badge/Project-Website-green.svg)](https://sites.google.com/view/sdfcdf-tvcbfs-qp)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official open-source implementation of:

> **Safe Dynamic Motion Generation in Configuration Space Using Differentiable Distance Fields**  
> Xuemin Chi, Yiming Li, Jihao Huang, Bolun Dai, Zhitao Liu, and Sylvain Calinon  
> *IEEE International Conference on Robotics and Automation (ICRA), 2025*

<p align="center">
  <img src="docs/figures/fig1_distance_fields.png" width="100%" alt="CDF vs SDF Distance Fields"/>
</p>

## Overview

This repository provides a clean, modular, and fully reproducible PyTorch + CasADi (`qpOASES`) implementation of **CDF-TVCBF-QP** and **CDF-TVCBF-TVCLF-QP** for safety-critical reactive motion generation in dynamic environments:

- **Differentiable Configuration-Space Distance Fields (CDF)** vs. **Task-Space Signed Distance Fields (SDF)** for both a **2D 2-DoF planar manipulator** and a **7-DoF Franka Emika Panda** manipulator.
- **Unified N-DoF Safety-Critical QP Controller** (`dmg.control.SafetyCriticalQPController`) supporting:
  - `cdf_tvcbf_qp` / `sdf_tvcbf_qp`: Time-varying CBF-QP for dynamic point-to-point collision avoidance (~0.5–1.0 ms per solve).
  - `cdf_tvcbf_tvclf_qp` / `sdf_tvcbf_tvclf_qp`: Unified TVCBF–TVCLF-QP for simultaneous dynamic whole-body reaching and obstacle avoidance.
  - Baselines: `sdf_cbf_qp` (time-invariant CBF-QP), `cdf_sh_qp` / `sdf_sh_qp` (Separating Hyperplane QP).
- **Zero Heavy Dependencies**: Pure-PyTorch Franka Panda forward kinematics, Bernstein Polynomial whole-body SDF (`BP_8`), and vectorized Farthest Point Sampling (no `pytorch3d`, no `mesh_to_sdf`, no ROS required). Uses `pybullet_data`'s built-in Franka Panda URDF for both interactive GUI and headless server rendering.
- **Pretrained Weights & Exact Benchmark Suites Bundled**: Includes pretrained 2D/7D CDF & BP-SDF weights (`assets/models/`) and all six 100-trial dynamic obstacle benchmarks (`assets/benchmarks/`) to reproduce Paper Fig. 1–3 and Table II out of the box.

## Visual Highlights

### 2D Planar Arm — Dynamic Collision Avoidance (Fig. 2) & Whole-Body Reaching (Fig. 3)

<p align="center">
  <img src="docs/figures/fig2_velocity_sweep.png" width="78%" alt="Fig 2 Velocity Sweep"/>
</p>

<p align="center">
  <img src="docs/figures/fig3_whole_body_reaching.png" width="100%" alt="Fig 3 Whole-Body Reaching"/>
</p>

### 7-DoF Franka Emika Panda — Dynamic Collision Avoidance & Whole-Body Reaching (PyBullet)

<p align="center">
  <img src="docs/figures/7d_collision_avoidance_cdf_tvcbf_qp_snapshots.png" width="100%" alt="7D Franka Collision Avoidance"/>
</p>

<p align="center">
  <img src="docs/figures/7d_whole_body_cdf_tvcbf_tvclf_qp_snapshots.png" width="100%" alt="7D Franka Whole-Body Reaching"/>
</p>

---

## Installation

Python 3.10+ is recommended. Works on both CUDA GPUs and CPU.

```bash
git clone https://github.com/xueminchi/Differentiable-Motion-Generation.git
cd Differentiable-Motion-Generation

python3 -m venv .venv
source .venv/bin/activate

# Install PyTorch for your platform/CUDA version first (see https://pytorch.org/get-started/locally/),
# then install this package and its dependencies:
pip install -r requirements.txt
pip install -e . --no-deps
```

Verify your installation with the unit and end-to-end test suite:

```bash
pytest -v
```

---

## Quickstart

### 1. Reproduce Paper Figures (Fig. 1, Fig. 2, Fig. 3)

```bash
python scripts/plot_paper_figures.py --output-dir outputs/paper_figures
```

### 2. Run 2D Planar Arm Demos (with Optional GIF Export)

```bash
# Fig. 2: Dynamic collision avoidance across obstacle velocities [0.5, 1.5, 2.5, 4.5] m/s
python scripts/run_2d_demo.py --scenario fig2 --save-gif --output-dir outputs/demo_2d

# Fig. 3: Dynamic whole-body reaching + multi-obstacle avoidance (CDF-TVCBF-TVCLF-QP)
python scripts/run_2d_demo.py --scenario fig3 --save-gif --output-dir outputs/demo_2d
```

### 3. Run 7-DoF Franka Panda PyBullet Demos

```bash
# Dynamic multi-obstacle avoidance (headless offscreen snapshot + GIF)
python scripts/run_7d_demo.py --task collision_avoidance --save-gif --output-dir outputs/demo_7d

# Dynamic whole-body reaching + collision avoidance
python scripts/run_7d_demo.py --task whole_body --save-gif --output-dir outputs/demo_7d

# Pass --gui on a desktop machine to open an interactive PyBullet window
python scripts/run_7d_demo.py --task collision_avoidance --gui
```

---

## Reproducing Paper Table II Benchmarks

All six 100-trial dynamic obstacle benchmarks (`S1–S3` for 2D planar arm and `C1–C3` for 7-DoF Franka Panda) are stored in `assets/benchmarks/` with matching YAML configurations in `configs/`.

```bash
# 2D Benchmarks: S1 (1 obs), S2 (2 obs), S3 (3 obs) x 100 trials x 5 controllers
python scripts/run_2d_benchmark.py --output-dir outputs/benchmark_2d

# 7D Franka Panda Benchmarks: C1 (2 obs, P2P), C2 (1 fast obs, hold-still), C3 (6 obs, P2P) x 100 trials x 5 controllers
python scripts/run_7d_benchmark.py --output-dir outputs/benchmark_7d
```

You can also run a quick subset via `--scenarios s1 --methods cdf_tvcbf_qp sdf_tvcbf_qp --num-trials 20`.

### Verified Benchmark Results (100 Trials Each)

**2D Planar Manipulator (S1–S3)** — Success Rate (SR), Avg. Time to Reach ($T$), Mean QP Solve Time:

| Method | S1 (1 obs) SR / $T$ | S2 (2 obs) SR / $T$ | S3 (3 obs) SR / $T$ | Mean QP |
| :--- | :---: | :---: | :---: | :---: |
| **CDF-TVCBF-QP (Ours)** | **0.99** / **3.33 s** | **1.00** / **3.31 s** | 0.93 / 5.29 s | 0.54 ms |
| SDF-TVCBF-QP | 1.00 / 3.73 s | 0.72 / 8.12 s | **1.00** / **4.80 s** | 0.53 ms |
| CDF-SH-QP | 0.93 / 4.10 s | 0.73 / 7.61 s | 0.90 / 5.65 s | 0.57 ms |
| SDF-SH-QP | 0.77 / 7.00 s | 0.64 / 9.19 s | 0.98 / 4.68 s | 0.55 ms |
| SDF-CBF-QP | 0.18 / 16.87 s | 0.06 / 18.98 s | 0.13 / 17.91 s | 0.52 ms |

**7-DoF Franka Emika Panda (C1–C3)** — Success Rate (SR), Avg. Time ($T$), Avg. Path Length ($L$):

| Method | C1 (2 obs, P2P) SR / $T$ / $L$ | C2 (1 fast obs, hold) SR / $T$ | C3 (6 obs, P2P) SR / $T$ / $L$ | Mean QP |
| :--- | :---: | :---: | :---: | :---: |
| **CDF-TVCBF-QP (Ours)** | **0.99** / **3.11 s** / 3.48 rad | **0.85** / **4.43 s** | **0.94** / **6.68 s** / 4.93 rad | 0.86 ms |
| SDF-TVCBF-QP | 0.98 / 3.29 s / 3.48 rad | 0.83 / 4.66 s | 0.77 / 9.04 s / 4.86 rad | 0.82 ms |
| SDF-CBF-QP | 0.63 / 8.86 s / 2.37 rad | 0.00 / 20.00 s | 0.34 / 14.31 s / 2.79 rad | 0.80 ms |
| SDF-SH-QP | 0.63 / 9.13 s / 2.96 rad | 0.49 / 10.97 s | 0.23 / 16.33 s / 4.70 rad | 0.83 ms |
| CDF-SH-QP | 0.59 / 9.69 s / 2.26 rad | 0.04 / 19.24 s | 0.24 / 15.81 s / 2.32 rad | 0.84 ms |

*(Measured on an NVIDIA RTX 5090 with PyTorch 2.7 + CasADi `qpOASES`; minor 1–2% variance vs. paper Table II stems from deterministic circle surface sampling and pure-PyTorch kinematics.)*

---

## Training Neural CDFs from Scratch

Pretrained weights are already included under `assets/models/`. To regenerate the C-space zero-level-set datasets and train the neural CDF networks from scratch:

```bash
# 2D planar arm: generate 100x100 C-space lookup grid and train 2D neural CDF MLP
python scripts/train_cdf_2d.py --stage both --epochs 10000

# 7-DoF Franka Panda: solve L-BFGS zero-level-set contacts + FPS and train 7D neural CDF MLP
python scripts/train_cdf_7d.py --stage both --n-discrete 20 --batch-size 20000 --epochs 20000

# Quick GPU smoke test of the 7D pipeline (~10 seconds)
python scripts/train_cdf_7d.py --stage both --max-points 5 --batch-size 500 --epochs 20
```

---

## Repository Structure

```text
Differentiable-Motion-Generation/
├── assets/
│   ├── benchmarks/          # Exact 100-trial CSVs for Table II (2D S1–S3 & 7D C1–C3)
│   └── models/              # Pretrained weights (~18.4 MB total: 2D grid/MLP, 7D CDF, BP-8 SDF)
├── configs/                 # Clean YAML configs for all 2D/7D demos and Table II benchmarks
├── docs/figures/            # Verified reproduced paper figures & PyBullet snapshots
├── scripts/
│   ├── plot_paper_figures.py
│   ├── run_2d_demo.py
│   ├── run_2d_benchmark.py
│   ├── run_7d_demo.py
│   ├── run_7d_benchmark.py
│   ├── train_cdf_2d.py
│   └── train_cdf_7d.py
├── src/dmg/
│   ├── control/             # Unified CasADi/qpOASES SafetyCriticalQPController & obstacles
│   ├── distance_fields/     # 2D PlanarDistanceField, 7D PandaKinematics, BP-SDF, FrankaDistanceField
│   ├── models/              # NeRF-encoded MLPRegression architecture
│   ├── sim/                 # 2D & 7D closed-loop runners, matplotlib & PyBullet visualizers
│   └── training/            # Pure-PyTorch FPS, 2D & 7D CDF data generation and training
└── tests/                   # Pytest unit and end-to-end verification suite
```

---

## Acknowledgements & License

- Released under the [MIT License](LICENSE).
- The 7-DoF Franka Panda differentiable kinematics, Bernstein Polynomial whole-body SDF (`BP_8`), and NeRF-encoded MLP architecture are adapted from Idiap Research Institute's [RDF](https://github.com/yimingli1998/RDF) and [CDF](https://github.com/yimingli1998/CDF) repositories (MIT License, Copyright © 2023–2024 Idiap Research Institute).

## Citation

If you find this work useful in your research, please cite:

```bibtex
@inproceedings{chi2025safe,
  title={Safe Dynamic Motion Generation in Configuration Space Using Differentiable Distance Fields},
  author={Chi, Xuemin and Li, Yiming and Huang, Jihao and Dai, Bolun and Liu, Zhitao and Calinon, Sylvain},
  booktitle={IEEE International Conference on Robotics and Automation (ICRA)},
  year={2025},
  eprint={2412.16456},
  archivePrefix={arXiv},
  primaryClass={cs.RO}
}
```
