<h1 align="center">μ₀: A Scalable 3D Interaction-Trace World Model</h1>

<h3 align="center">CoRL 2026</h3>

<p align="center">
  🌐 <a href="https://mu0-wm.github.io">Project Page</a> ·
  📄 <a href="https://arxiv.org/abs/2606.13769">Paper</a> ·
  🤗 <a href="https://huggingface.co/collections/furonghuang-lab/mu0">Models</a>
</p>

<p align="center">
  <a href="https://sjlee.cc/">Seungjae Lee</a><sup>1*</sup>,
  <a href="https://yoonkyojung.com/">Yoonkyo Jung</a><sup>1*</sup>,
  <a href="https://ju-suk.github.io/">Jusuk Lee</a><sup>2</sup>,
  <a href="https://jhshin00.github.io/">Jonghun Shin</a><sup>2</sup>,
  <a href="https://amirshahid.github.io/">Amir Hossein Shahidzadeh</a><sup>1</sup>,<br>
  <a href="https://yaochih.github.io/">Yao-Chih Lee</a><sup>1</sup>,
  <a href="https://scholar.google.co.kr/citations?user=TLQUwIMAAAAJ&hl=en">H. Jin Kim</a><sup>2</sup>,
  <a href="https://jbhuang0604.github.io/">Jia-Bin Huang</a><sup>1†</sup>,
  <a href="https://furong-huang.com/">Furong Huang</a><sup>1†</sup><br>
  <sub><sup>*</sup>Equal contribution &nbsp;&nbsp; <sup>†</sup>Equal advising</sub><br>
  <sub><sup>1</sup>University of Maryland, College Park &nbsp;·&nbsp; <sup>2</sup>Seoul National University</sub>
</p>

<p align="center">
  <img src="docs/assets/thumbnail.png" alt="μ₀ Trace World Model overview" width="80%">
</p>

---

### 📢 News

- **[2026.10.07]** 🎉 **TraceExtract**, the data engine of μ₀, is now released! → [github.com/Yoonkyo/TraceExtract](https://github.com/Yoonkyo/TraceExtract)

---

**μ₀** is a **trace world model** that operates in **3D space** rather than pixel
or action space. Given an image, a language instruction, and a short history of
keypoints, μ₀ predicts the future **3D traces of semantic interaction points** —
objects, tools, hands, and contact regions — i.e. *what must move* to accomplish
a task. Because these traces are embodiment-agnostic, μ₀ can be **pretrained from
video alone** and transferred across robot embodiments.

<p align="center">
  <img src="docs/assets/rollout.gif" alt="μ₀ 3D interaction-trace rollout" width="60%">
</p>

This repository contains the training and evaluation code for μ₀. It is built on
top of 🤗[LeRobot](https://github.com/huggingface/lerobot) — we use its SmolVLA
backbone and dataset/training infrastructure (see
[Acknowledgements](#acknowledgements)).

## Method in one paragraph

μ₀ is 3D trace-based World Model: from
`(image, language, history of N keypoints)` it generates each keypoint's future
trajectory as B-spline control points in an anchor-relative, normalized 3D space
(image-plane `uv` + metric depth). Per-keypoint visual features (DINOv2) and a
metric-depth channel (rendered RGB) condition the prediction, and a per-keypoint
"done" head predicts stopping. At inference, traces are decoded from a single
image — depth and keypoints can be taken from the dataset or synthesized
on-the-fly (Depth-Anything-V2 + Grounded-SAM-2).

## Getting started

- **Training** → [`docs/release/TRAINING.md`](docs/release/TRAINING.md):
  environment setup, the golden single-GPU recipe, and the multi-GPU launch.
- **Evaluation** → [`docs/release/EVALUATION.md`](docs/release/EVALUATION.md):
  batch image-only trace prediction (with metrics) and the interactive GUI.
- **Policy Training & Evaluation** → [`docs/release/TRAINING_POLICY.md`](docs/release/TRAINING_POLICY.md):
  RoboCasa simulation-based mu0 robot policy training and evaluation.

```bash
# Clone this repo, then pull only the submodules you need:
git clone https://github.com/Yoonkyo/mu0 && cd mu0
#   full eval + interactive GUI (Depth-Anything-V2 + Grounded-SAM-2 synthesis):
git submodule update --init infer_helpers/Grounded-SAM-2 infer_helpers/Depth-Anything-V2
#   RoboCasa policy training / evaluation:
git submodule update --init third_party/robosuite third_party/robocasa
```

## Release artifacts

Weights, evaluation data, and normalization stats are not shipped in this repo.
They are hosted on the Hugging Face Hub
([`furonghuang-lab/mu0`](https://huggingface.co/furonghuang-lab/mu0)). Download the whole
release from the repository root:

```bash
pip install -U "huggingface_hub[hf_transfer]"
hf download furonghuang-lab/mu0 --local-dir mu0_release
tar -xf mu0_release/test_set.tar -C mu0_release    # only needed for evaluation
```

Inside `mu0_release/` you will find `final_ckpt/` (released checkpoint), `normalizer_stats.json`
(delta/depth normalization stats used in training and evaluation), and
`test_set.tar` (evaluation episodes; extracts to `test_set/`). You can also grab
individual files via their `resolve` URLs, e.g.
`https://huggingface.co/furonghuang-lab/mu0/resolve/main/final_ckpt/model.safetensors`.

See
[`docs/release/EVALUATION.md`](docs/release/EVALUATION.md) for usage. For
training on your own TraceExtract episodes, see
[`docs/release/TRAINING.md`](docs/release/TRAINING.md) §2.
For training and evaluating downstream control policies on μ₀'s predicted 3D traces, see
[`docs/release/TRAINING_POLICY.md`](docs/release/TRAINING_POLICY.md).



### Run on Intel GPU (XPU)

The evaluation in [`docs/release/EVALUATION.md`](docs/release/EVALUATION.md)
(batch prediction, with or without Depth-Anything-V2 and Grounded-SAM-2
synthesis) and the interactive GUI also run on Intel GPUs (Arc discrete and
Core Ultra integrated graphics) with the PyTorch XPU build. `pyproject.toml`
pins `torch>=2.7,<2.11`, and `pip install -e .` would replace the XPU build
with a CUDA wheel from PyPI, so install the project without dependencies and
add the rest from `requirements-xpu.txt`:

```bash
python3 -m venv .venv-xpu && source .venv-xpu/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/xpu
pip install -e . --no-deps
pip install -r requirements-xpu.txt   # pip warns that lerobot wants torch<2.11: expected

python src/lerobot/scripts/lerobot_predict_trace_mu0_image_only.py \
  --device=xpu \
  --checkpoint=mu0_release/final_ckpt \
  --test_dirs='[mu0_release/test_set/*/*]' \
  --delta_stats_path=mu0_release/normalizer_stats.json \
  --first_frame_only=true --first_frame_offset=[4,8,12] \
  --n_min=16 --n_max=16 \
  --use_kp_from_dataset=true --use_depth_from=none --no_provide_history=true \
  --num_samples_for_metrics=5 \
  --output_dir=outputs/eval_xpu --seed=0
```

For synthesized depth and keypoints (`--use_depth_from=pred`,
`--use_kp_from_dataset=false`) and the GUI, install the two helpers without
their CUDA builds (GroundingDINO then runs its PyTorch deformable attention,
and SAM 2 skips its optional CUDA op), and download the three checkpoints as
in [`docs/release/EVALUATION.md`](docs/release/EVALUATION.md):

```bash
git submodule update --init infer_helpers/Grounded-SAM-2 infer_helpers/Depth-Anything-V2
pip install matplotlib opencv-python "supervision==0.21.0" pycocotools nltk addict yapf timm viser
cd infer_helpers/Grounded-SAM-2
SAM2_BUILD_CUDA=0 pip install --no-build-isolation -e .
pip install --no-build-isolation -e grounding_dino
cd -

python -m lerobot.scripts.lerobot_trace_gui --device=xpu \
  --checkpoint=mu0_release/final_ckpt \
  --delta_stats_path=mu0_release/normalizer_stats.json \
  --port=8080
```

Without `--device`, both scripts pick the first available of CUDA, MPS, XPU
and CPU, and the default `--dtype=bfloat16` uses autocast on CUDA and XPU.
Training and the RoboCasa policy scripts are unchanged and were not tested
on XPU.

## Citation

```bibtex
@inproceedings{lee2026mu0,
  title={$\mu_0$: A Scalable 3D Interaction-Trace World Model},
  author={Lee, Seungjae and Jung, Yoonkyo and Lee, Jusuk and Shin, Jonghun and
          Shahidzadeh, Amir Hossein and Lee, Yao-Chih and Kim, H. Jin and
          Huang, Jia-Bin and Huang, Furong},
  booktitle={Conference on Robot Learning (CoRL)},
  year={2026}
}
```

## Acknowledgements

μ₀'s training, dataset, and policy infrastructure are built on
**[LeRobot](https://github.com/huggingface/lerobot)** (Apache-2.0) by Hugging
Face — in particular the **SmolVLA** policy and the LeRobot dataset/training
stack. We thank the LeRobot team and contributors. The upstream license is
retained in [`LICENSE`](LICENSE). If you use this code, please also cite LeRobot.
