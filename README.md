# Verbatim: Anchored Detail Transfer for Multi-View Image Restoration

[Project page](https://uwmilab.github.io/Verbatim/)

Verbatim restores a blurred photo with the help of three other views of the same scene. It projects each reference into the view of the target, keeps the references fixed while it generates the target, and learns in training which view to read at each place. The model is a LoRA on [Wan 2.1 VACE 1.3B](https://huggingface.co/Wan-AI/Wan2.1-VACE-1.3B-diffusers).

## Installation

Python 3.12 and an NVIDIA GPU with bfloat16 support.

```bash
git clone --depth 1 https://github.com/UWMILab/Verbatim.git
cd Verbatim
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
hf download Wan-AI/Wan2.1-VACE-1.3B-diffusers --include "transformer/*" --include "vae/*" --local-dir wan-base
```

## Inference

```bash
python infer.py examples/inputs outputs --base wan-base
```

This restores the three examples. Our results are in `examples/outputs`, the clean photos in `examples/clean`.

## Your own photos

Save four views, target first, in one NPZ file:

| Array | Shape | Content |
|---|---|---|
| `raw` | 4 x 3 x 512 x 512 | RGB, `uint8` |
| `K` | 4 x 3 x 3 | intrinsics, integer pixel centres |
| `T` | 4 x 4 x 4 | camera-to-world matrices, OpenCV axes |

The depth comes from [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3), which uses numpy 1, in an environment of its own:

```bash
python3.12 -m venv depth-env
depth-env/bin/pip install -r requirements-depth.txt --extra-index-url https://download.pytorch.org/whl/cu130
depth-env/bin/pip install --no-deps git+https://github.com/ByteDance-Seed/Depth-Anything-3.git@3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
```

Put the files in one folder, here `my_photos`, add the depth and restore them:

```bash
depth-env/bin/python estimate_depth.py my_photos data/my_photos
python infer.py data/my_photos outputs/my_photos --base wan-base
```

`estimate_depth.py` scales the depth to your cameras and saves it as `Z` (4 x 512 x 512). Its first run downloads the model DA3NESTED-GIANT-LARGE (6.8 GB).

## Training

```bash
python train.py --data data/train --base wan-base --out runs/verbatim
```

`data/train/inputs` holds four-view NPZ files with depth, a blurred target and clear references, and `data/train/clean` the clean target of each as a PNG file of the same name. Training continues from our weights, or from Wan 2.1 with `--scratch`.

## Experiments

[`data_index`](data_index/README.md) lists the data of every experiment in the paper with the original file names, crops, cameras, blur kernels and seeds, and where to download the data sets. Three scripts turn the downloads into inputs:

```bash
depth-env/bin/python experiments/prepare_realx3d.py raw/RealX3D data/RealX3D
depth-env/bin/python experiments/prepare_motion.py ETH3D raw/ETH3D data/ETH3D
depth-env/bin/python experiments/prepare_motion.py Hypersim raw/Hypersim data/Hypersim
depth-env/bin/python experiments/prepare_motion.py ScanNet++_iPhone raw/DA3-BENCH/scannetpp data/ScanNet++ --blurred raw/GARD-eval-bench/scannetpp
depth-env/bin/python experiments/prepare_text.py raw/STRinGS-360 data/text
```

Restore and score them, here RealX3D with clear references and the printed words:

```bash
pip install lpips DISTS-pytorch
python infer.py data/RealX3D/inputs outputs/RealX3D --base wan-base
python experiments/score_images.py outputs/RealX3D data/RealX3D/clean --setting clear
python infer.py data/text/inputs outputs/text --base wan-base
python experiments/read_words.py outputs/text
```

For the local regions, prepare the inputs with `--switch`, which clears one reference at a time. For the character edits, prepare them with `--edits`. Restore them in the same way, then score them:

```bash
python experiments/score_images.py outputs/RealX3D data/RealX3D/clean --setting visible --regions regions.csv
python experiments/read_words.py outputs/text --edits replaced
```

`score_images.py` reports LPIPS, DISTS and the recall and precision of contours. For MUSIQ and DreamSim, install `pyiqa` and `dreamsim` and add `--metrics musiq dreamsim`.

`score_geometry.py` reconstructs each restored target together with a clean held-out view using [VGGT](https://github.com/facebookresearch/vggt), and compares cameras and points with the depth of the data set. With `--stereo`, it matches the two views by plane sweeping instead:

```bash
pip install scipy h5py einops
pip install --no-deps git+https://github.com/facebookresearch/vggt.git@a288dd0f14786c93483e45524328726ab7b1b4ce
python experiments/score_geometry.py RealX3D outputs/RealX3D raw/RealX3D --setting clear
python experiments/score_geometry.py RealX3D outputs/RealX3D raw/RealX3D --setting clear --stereo
```

The ablations run on any input of `infer.py`:

```bash
python experiments/inference_variants.py examples/inputs outputs/variants --base wan-base
python experiments/block_attention.py examples/inputs outputs/blocked --base wan-base --reference 1 --region near
python experiments/view_weights.py examples/inputs outputs/view_weights --base wan-base
```

The first replaces one design choice, the second blocks the target from parts of a reference, and the third maps the view that the target reads at each place. `--help` explains the options of each script.

## Configuration

| Setting | Value |
|---|---|
| Views | 1 target and 3 references, 512 x 512 |
| Sampling | 25 Euler steps from t = 1/2, empty prompt |
| LoRA | rank 16, self-attention and feed-forward layers of the DiT and VACE blocks |
| Training data | 20,328 groups from 305 scenes of [Hypersim](https://github.com/apple/ml-hypersim) |
| Blur | motion, 10 to 100 px, or defocus, 4 to 14 px radius, drawn for each view |
| References | all blurred, one clear, all clear or complementary, in equal parts |
| View loss | attention of DiT blocks 20 to 29 |
| Training | AdamW, weight decay 0.01, 16 groups per update, 4,336 updates from Wan 2.1 |
| Learning rate | warm-up to 1e-4 over 100 updates, cosine from update 2,168 down to 1e-5 |

These are the settings of our weights, `weights/verbatim.safetensors`. `train.py` is a compact version of our training, and the appendix of the paper gives the full settings.

## License

[Apache License 2.0](LICENSE). Wan 2.1 and Depth Anything 3 have their own licenses. The example photos are from [RealX3D](https://huggingface.co/datasets/ToferFish/RealX3D) (MIT).

## Citation

```bibtex
@misc{verbatim2026,
  title  = {Verbatim: Anchored Detail Transfer for Multi-View Image Restoration},
  year   = {2026}
}
```
