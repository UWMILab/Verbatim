# Data index

These tables list the data of every experiment in the paper by the original file names of the data sets. The photos come from the official sources.

| Data set | Used for | Download | Terms |
|---|---|---|---|
| RealX3D | tests with real defocus | [ToferFish/RealX3D](https://huggingface.co/datasets/ToferFish/RealX3D): `data_4/data4_defocus_strong.tar.gz`, `data_4/data4_dynamic.tar.gz`; for the depth, the scenes of `pointclouds/`, extracted into a folder of this name | MIT |
| ETH3D | tests with motion blur | [eth3d.net](https://www.eth3d.net/datasets): `multi_view_training_dslr_undistorted.7z` | see the website |
| Hypersim | training, tests with motion blur | [apple/ml-hypersim](https://github.com/apple/ml-hypersim): `scene_cam_XX_final_hdf5/frame.XXXX.color.hdf5` of the listed scenes; for the depth, `depth_meters` and `render_entity_id` of the same frames in `scene_cam_XX_geometry_hdf5` | CC BY-SA 3.0 |
| ScanNet++ | tests with motion blur | access from [ScanNet++](https://scannetpp.mlsg.cit.tum.de/scannetpp/), then `scannetpp.zip` of [DA3-BENCH](https://huggingface.co/datasets/depth-anything/DA3-BENCH) for the clean iPhone frames and `scannetpp/` of [GARD-eval-bench](https://huggingface.co/datasets/jinlovespho/GARD-eval-bench) for the blurred ones | ScanNet++ Terms of Use |
| STRinGS-360 | text | [strings-official/STRinGS](https://github.com/strings-official/STRinGS) | see the project page |

## Experiments

| Experiment | Data | Tables |
|---|---|---|
| General restoration | 192 RealX3D, 130 ETH3D, 295 Hypersim and 500 ScanNet++ groups | `realx3d.csv`, `motion.csv`, setting `clear` |
| Text restoration | 1,514 words in 175 STRinGS-360 windows | `text.csv`, `text_words.csv` |
| Character edits | 400 of these words | `text_edits.csv`, `text_covers.csv` |
| Local regions | two regions on each of 186 RealX3D, 31 ETH3D and 162 Hypersim targets | `regions.csv` |
| Local contours | the same 186 RealX3D targets and reference pairs | `regions.csv` |
| Distractor regions | 369 regions on the same 186 RealX3D targets | `distractors.csv` |
| Two-view reconstruction | 192 RealX3D and 274 Hypersim targets | `reconstruction.csv` |
| Stereo depth, held-out photograph | the same 192 RealX3D targets and the local regions | `reconstruction.csv`, `regions.csv` |
| Ablation | the 186 RealX3D targets of the local regions and the 400 character edits | `regions.csv`, `text_edits.csv` |
| Attention blocking | 16 RealX3D targets, two references each | `attention.csv` |
| Training | 20,328 Hypersim groups in 305 scenes, none of them a test scene | `train.csv` |

## Tables

A group has one target and three references, `ref1` to `ref3`.

**`realx3d.csv`** lists each target once per setting. `blurred` uses the `defocus_strong` capture of every view, `one_clear` replaces the first reference with its `dynamic` capture, and `clear` replaces all three. Paths are relative to the extracted archives. The clean target is the file of the same name in `val/`. `realx3d_cameras.csv` gives the COLMAP cameras of the release.

**`motion.csv`** lists the views and the seed of each group. The setting `blurred` blurs all four views and `clear` only the target. ETH3D and Hypersim views refer to `views.csv`, and ScanNet++ views are paths below `scannetpp/`.

**`views.csv`** gives the official file of each 512 x 512 view, its square crop (`x`, `y`, `side`), the scale of Hypersim's official tone mapping, the intrinsics `k00` to `k22` after the crop and the camera-to-world matrix `t00` to `t23`.

**`kernels.npz`** holds the motion-blur kernel of each view of `motion.csv` (ETH3D and Hypersim) and of each target of `text.csv`.

**`regions.csv`** gives the upper left corner (`x`, `y`) of each 96 x 96 region in the target. `visible` is the reference that sees the region and `hidden` the one that does not. Both conditions clear one reference and keep the others blurred.

**`distractors.csv`** gives 96 x 96 regions in the same way. The clear capture of the reference `distractor` contains the object, and that of `other` sees the surface.

**`text.csv`** lists the photographs and the upper left corner of the 512 x 512 window in each (`x0`, `y0` for the target, `x1` to `y3` for the references). `text_cameras.csv` gives the camera of each photograph.

**`text_words.csv`** gives each word, its corners in the target window and the number of references that show it.

**`text_edits.csv`** gives the reference that is edited, the word it shows in each condition and the corners of the word in the target window. The homography `h00` to `h22` takes the word in the reference upright. There, `char` is the box of the edited character and `source` that of the character copied over it. `text_covers.csv` gives the polygons that cover the same character in the other references, with their padding and color.

**`reconstruction.csv`** gives the clean held-out view of each target.

**`attention.csv`** gives the two references whose attention is blocked in turn.

**`train.csv`** lists the four views of each group. The name of a view contains its crop: in `ai_001_006_cam00_f0097_t1`, `t1` is the left and `t2` the right square of frame 97 of `cam_00`, vertically centered. The squares have 512 pixels, except in these scenes:

| Side | Scenes |
|---|---|
| 513 | ai_027_010, ai_028_001, ai_039_008, ai_043_005 |
| 514 | ai_050_003, ai_052_002 |
| 515 | ai_030_010, ai_042_005 |
| 516 | ai_039_009 |
| 522 | ai_041_008 |
| 525 | ai_019_007 |
| 529 | ai_047_001 |

The cameras of the training views come from Hypersim's camera trajectories and `metadata_camera_parameters.csv`.
