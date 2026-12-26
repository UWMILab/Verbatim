# Verbatim: Anchored Detail Transfer for Multi-View Image Restoration

[Project page](https://vanilaaaaaaaa.github.io/Verbatim/)

Verbatim restores a blurred photo with the help of three other views of the same scene. It projects each reference into the view of the target, keeps the references fixed while it generates the target, and learns in training which view to read at each place. The model is a LoRA on [Wan 2.1 VACE 1.3B](https://huggingface.co/Wan-AI/Wan2.1-VACE-1.3B-diffusers).

## Installation

Python 3.12 and an NVIDIA GPU with bfloat16 support.

```bash
git clone --depth 1 https://github.com/VANILAAAAAAAA/Verbatim.git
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

`data/train/inputs` holds four-view NPZ files with depth and a blurred target, and `data/train/clean` the clean target of each as a PNG file of the same name. Training continues from our weights, or from Wan 2.1 with `--scratch`.

## Configuration

| Setting | Value |
|---|---|
| Views | 1 target and 3 references, 512 x 512 |
| Sampling | 25 Euler steps from t = 1/2, empty prompt |
| LoRA | rank 16, self-attention and feed-forward layers of the DiT and VACE blocks |
| Training data | [Hypersim](https://github.com/apple/ml-hypersim) |
| Training | AdamW, weight decay 0.01, 2 samples per update, about 3,000 updates |
| Learning rate | 3e-5, 2e-5 after 114 updates, 1.5e-5 after another 192 |

## License

[Apache License 2.0](LICENSE). Wan 2.1 and Depth Anything 3 have their own licenses. The example photos are from [RealX3D](https://huggingface.co/datasets/ToferFish/RealX3D) (MIT).

## Citation

```bibtex
@misc{chen2026verbatim,
  title  = {Verbatim: Anchored Detail Transfer for Multi-View Image Restoration},
  author = {Chen, Xisheng and Sha, Yetong and Cheng, Zhi-Qi},
  year   = {2026}
}
```
