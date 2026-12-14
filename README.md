# Indoor Planar Reconstruction

Detecting planes (walls, floor, ceiling) in a room from RGB images: the **VGGT** foundation model provides depth and cameras, then our aggregation pipeline extracts planes in every frame and merges them across views into a single set of room planes.
**Authors:** Olena Tumak, Yuliana Vus, Maxym Prokopets  
**Course:** Artificial Intelligence · UCU

---

## 1. Problem

Existing approaches to planar reconstruction have two main problems:

- they either produce weak 3D geometry, or require a separate planar segmentation as a prerequisite;
- there is no common dataset and evaluation protocol, so different methods are hard to compare, especially on both planar segmentation quality and 3D geometry quality.

This project's goals are to implement a planar reconstruction pipeline from images and to define a dataset and an evaluation protocol with separate metrics for planar segmentation and for 3D geometry quality.

In this project we use _feed-forward_ approach on top of VGGT. VGGT predicts depth and cameras, and our aggregation pipeline extracts planes from them.

### **Task**

Input: several RGB images of one room (different viewpoints). \
Output:

- for every frame, a mask of the pixels belonging to each plane;
- 3D parameters of every plane: normal `n` and offset `d` (plane equation `n·X + d = 0` in the camera coordinate system, units in mm);
- plane identifiers shared across all views of the room (the same wall seen in different frames gets the same ID).

## 2. Data

We use the **[Structured3D](https://structured3d-dataset.org/)** dataset: synthetic photo-realistic interiors with accurate room-layout annotations.

For each view we use:

| File           | Purpose                                   |
| -------------- | ----------------------------------------- |
| `rgb.png`      | method input                              |
| `depth.png`    | GT depth (for evaluation and GT masks)    |
| `semantic.png` | semantics (optional, for the GT protocol) |
| `layout.json`  | plane polygons: the basis of the GT       |
| `camera.txt`   | camera parameters                         |

**Plane GT** is built from `layout.json`, but a pixel enters the mask only if it **geometrically lies on the plane** according to GT depth (tolerance `max(20 mm, 1% of depth)`). Furniture, mirrors, and views through windows are therefore excluded from the GT planes.

**Split** (`split.json`, split by scene so that rooms from one scene never end up in different parts):

| train      | val       | test      |
| ---------- | --------- | --------- |
| 120 scenes | 30 scenes | 50 scenes |

The first 10 scenes are deliberately assigned to train, since the method was developed on them. Parameters are tuned on `val`; `test` is run once at the very end.

> The dataset itself is not included in this repository: get it separately from the official Structured3D website.

## 3. Approach

```
RGB (N views of a room)
   │
   ▼
VGGT-1B ──► depth, confidence, cameras (extr/intr)
   │
   ▼
scale to mm ──► 3D points of the frame
   │
   ▼
Sequential RANSAC ─► cleaning ─► merging pieces ─► boundary filter     (within a frame)
   │
   ▼
planes to world coordinates ─► merging across views                    (within a room)
   │
   ▼
evaluation against GT
```

**VGGT** (`vggt_model.py`). The pretrained VGGT-1B model (`facebook/VGGT-1B`) takes all views of a room together and returns depth, a confidence map, and cameras. Images are resized to 518×294, so plane masks are computed at that size and scaled back to the photo size for evaluation.

**Scale** (`pipeline.py`). VGGT depth is given in an arbitrary scale. Two modes:

- `self` (default, honest): the median depth of reliable pixels in the room is set to 2500 mm; GT is not used. The GT scale is applied **only** to plane offsets during evaluation, so that the scale error does not corrupt the distance metric;

**Planes in a frame** (`ransac.py`, `aggregation.py`):

1. drop the 30% of pixels with the lowest confidence (`--conf-pct`);
2. **Sequential RANSAC**: find the best plane, remove its points, repeat (up to 12 planes), refining each plane with PCA;
3. **Cleaning** (`clean_planes`): split into connected components, morphological opening, discard small fragments;
4. **Merging pieces** (`merge_coplanar`): merge fragments with nearly identical normal (< 5°) and offset;
5. **Boundary filter** (`filter_boundary`): keep only planes with almost no frame points behind them (≤ 3%). This removes furniture and other planes inside the room, leaving walls, floor, and ceiling.

**Merging across views** (`aggregation.to_world`, `merge_items`). Planes are transformed into world coordinates using the VGGT camera poses. Two planes from different frames are considered the same if the angle between normals is < 5°, the offset difference is < 100 mm, and their points touch (distance < 200 mm). Groups are built with union-find.

## 4. Metrics

Evaluation protocol (`metrics.py`):

- predicted planes are matched to GT with the Hungarian algorithm on **IoU**, threshold 0.5;
- IoU is computed only over pixels that GT considers planes (mirrors, doors, etc. are not penalized);
- GT planes smaller than 0.5% of the frame are ignored;
- **TP / FP / FN → Precision, Recall, F1** (aggregated over all frames), **mIoU** over matched pairs;
- 3D errors for matched pairs only: **normal angle** (°) and **offset error** (mm);
- **cross-view merging quality**: how many GT walls visible in 2+ frames were merged correctly, and how many groups wrongly merged different walls.

## 5. Current results

> All parameters are tuned on `val`. Final `test` numbers are added once, after the parameters are frozen.

### Ablation on val (`self` scale)

| Configuration                       | TP   | FP   | FN   | Precision | Recall | F1   | mIoU | Angle, ° | Offset, mm |
| ----------------------------------- | ---- | ---- | ---- | --------- | ------ | ---- | ---- | -------- | ---------- |
| RANSAC + cleaning                   | 1159 | 6363 | 1182 | 0.15      | 0.50   | 0.24 | 0.77 | 2.57     | 80.7       |
| + merging pieces                    | 1300 | 4395 | 1041 | 0.23      | 0.56   | 0.32 | 0.78 | 2.52     | 80.0       |
| + boundary filter (main method)     | 1029 | 1622 | 1312 | 0.39      | 0.44   | 0.41 | 0.78 | 1.77     | 69.9       |
| main method, GT scale (upper bound) | 1074 | 1688 | 1267 | 0.39      | 0.46   | 0.42 | 0.78 | 1.95     | 71.3       |

### Cross-view merging (val)

| Walls seen in 2+ frames | Merged correctly | Wrong merges |
| ----------------------- | ---------------- | ------------ |
| 279                     | 200 (72%)        | 0            |

Notebook: `notebooks/02-baseline-structured3d.ipynb`.

### Experiments with the baseline (first 20 val rooms)

Each experiment changes one thing; details in `notebooks/03-experiments-structured3d.ipynb`.

| Experiment                                                                       | Result                                                             |
| -------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| confidence threshold `conf_pct`                                                  | matters most: 10 % → F1 0.51 (default 30 %: 0.43)                  |
| minimal piece size `clean_min_frac`                                              | 0.02 → F1 0.48 (default 0.005: 0.43)                               |
| boundary filter threshold `max_behind`                                           | small effect (F1 0.42–0.44 for 0.01–0.08); without the filter 0.35 |
| boundary filter variants, opening / closing, bilateral filter, `ransac_min_frac` | no gain                                                            |
| scale from GT instead of our estimate                                            | F1 0.43 → 0.44: the scale is not a bottleneck                      |
| perfect semantics instead of the boundary filter (oracle)                        | F1 0.43 → 0.57: upper bound for the planar head                    |

Also tried and removed: cutting the frame into regions before RANSAC, CLAHE on the photos before VGGT.

## Baseline on real photos: ScanNet

**Data.** ScanNet v2, preprocessed subset `scannet_frames_25k` (every 100th video frame: photo, depth,
camera pose, NYU40 labels) and plane annotations from [PlaneRCNN](https://github.com/NVlabs/planercnn).
ScanNet access requires signing its Terms of Use; the data is not included in this repository.

**GT** (`scannet.py`): only walls, floor and ceiling (NYU40 class from `plane_info.npy`); the annotated
plane is refitted on the GT depth, and only pixels within max(30 mm, 1 % of depth) of it are kept.

**Evaluation:** 100 scenes of the official ScanNet val split, 3 consecutive frames per scene.

| Configuration                   | Precision | Recall | F1   | mIoU | Angle, ° | Offset, mm | Merged correctly | Wrong merges |
| ------------------------------- | --------- | ------ | ---- | ---- | -------- | ---------- | ---------------- | ------------ |
| without boundary filter         | 0.11      | 0.50   | 0.18 | 0.80 | 4.5      | 67         | 71/96            | 4            |
| with boundary filter (baseline) | 0.35      | 0.44   | 0.39 | 0.82 | 2.7      | 49         | 67/84            | 2            |

The method works on real photos with a small loss (Structured3D: F1 0.41). Real rooms have more flat
furniture: without the boundary filter there are 8 false planes per correct one.
Notebook: `notebooks/04-baseline-scannet.ipynb`.

### Limitations

- The `self` scale is heuristic (median depth = 2.5 m), so absolute distances are off (depth AbsRel 0.50 vs 0.125 with the GT scale). It does not affect which planes are found: with the GT scale F1 changes only 0.41 → 0.42.
- RANSAC, cleaning, and boundary-filter thresholds are set by hand and tuned on `val`.
- VGGT depth fails when the camera stands right next to a wall or a door frame, and on glass (it predicts the room behind it).

### Status and plans

The baseline above finds planes heuristically (RANSAC + filters). On top of it we trained a **planar head** on VGGT features on ScanNet (real photos). It tells RANSAC which pixels are wall, floor and ceiling and replaces the boundary filter. The head, the error analysis and the final results are described in the sections below (notebooks 05 to 07).

## 6. How to run

Tested in **Google Colab (GPU)**. An **NVIDIA GPU with CUDA** is required: VGGT is loaded onto `cuda`, so the code does not run on CPU or Mac. On first run the VGGT-1B weights (several GB) are downloaded from Hugging Face.

### Colab (quick start)

```python
from google.colab import drive
drive.mount('/content/drive')

!pip install -q "numpy>=2.1,<2.3" huggingface_hub safetensors einops
!pip install -q --no-deps git+https://github.com/facebookresearch/vggt.git
!rm -rf /content/planes && git clone -q https://github.com/vusu4242/indoor_planar_reconstruction.git /content/planes

!cd /content && python -m planes.main --root "/content/drive/MyDrive/AI project/dataset" --split val --limit 2
```

If Colab asks to restart the runtime after installing `numpy`, restart it and run the cell again.

### Locally

The repository **must be named `planes`** (the code uses `from planes import ...`), and you run it from the parent folder:

```bash
git clone https://github.com/vusu4242/indoor_planar_reconstruction.git planes
pip install -r planes/requirements.txt     # better to install torch separately for your CUDA version
python -m planes.main --root /path/to/Structured3D --split val
```

### Main `main` parameters

| Parameter                                    | Description                                           |
| -------------------------------------------- | ----------------------------------------------------- |
| `--root`                                     | dataset folder (`scene_*/room*/view*/...`)            |
| `--split {train,val,test}` or `--scenes ...` | which scenes to process                               |
| `--limit N`                                  | only the first N rooms (for a quick check)            |
| `--scale-mode {self,oracle}`                 | scale without GT (honest) or from GT (upper bound)    |
| `--ablation`                                 | compare RANSAC / + merging pieces / + boundary filter |
| `--conf-pct`                                 | percentage of least-confident pixels to drop          |
| `--no-merge`, `--no-boundary`                | turn off merging pieces / the boundary filter         |
| `--tag`, `--out`                             | run name / results folder                             |

All parameters: `python -m planes.main --help`.

### Run outputs

Saved to `results/<tag>/`:

| File          | Contents                                 |
| ------------- | ---------------------------------------- |
| `summary.csv` | overall metrics                          |
| `frames.csv`  | metrics for every frame                  |
| `merge.csv`   | merging of planes across views, per room |
| `config.json` | run parameters and the list of rooms     |

## 7. Repository structure

src/planes/
├── data.py Structured3D loading, cameras, back-projection
├── gt.py building GT planes from layout.json
├── scannet.py ScanNet + PlaneRCNN loading, GT, baseline runner
├── vggt_model.py running VGGT
├── ransac.py PCA plane fit and Sequential RANSAC
├── aggregation.py cleaning, merging pieces, boundary filter, cross-view merging
├── metrics.py evaluation metrics
├── pipeline.py full pipeline for a room
├── main.py command-line entry point
├── planar_head.py planar head: model, loss, planes from the head output
├── split.json train / val / test scene split
└── **init**.py
notebooks/
├── 01-data-exploration-structured3d.ipynb
├── 02-baseline-structured3d.ipynb
├── 03-experiments-structured3d.ipynb
├── 04-baseline-scannet.ipynb
├── 05-planar-head-run01.ipynb
├── 06-error-analysis-mask-growing.ipynb
└── 07-run02-and-confidence-intervals.ipynb

## 8. AI usage

| Tool               | What it was used for                                                   |
| ------------------ | ---------------------------------------------------------------------- |
| Claude (Anthropic) | Generating code for the pipeline; editing text for the project reports |

Also: the project uses the pretrained **VGGT-1B** model (Meta AI) without fine-tuning; the rest of the pipeline was written by us.

## 9. Contribution statement

Dataset preparation - Olena Tumak\
Baseline pipelinе(aggregation) - Yuliana Vus\
Experiments, parameter tuning - Yuliana Vus, Olena Tumak\
Confidence threshold experiments - Maksym Prokopets\
Planar head - Maksym Prokopets\

## 10. References and license

- **VGGT**: Wang et al., _VGGT: Visual Geometry Grounded Transformer_, CVPR 2025. <https://github.com/facebookresearch/vggt>
- **Structured3D**: Zheng et al., _Structured3D: A Large Photo-realistic Dataset for Structured 3D Modeling_, ECCV 2020. <https://structured3d-dataset.org/>

## Planar head

### Why we need it

The baseline finds planes only from geometry. RANSAC takes the 3D points from VGGT depth and finds flat areas, but it does not know what a wall is. On real rooms from ScanNet it finds a lot of tables, cupboards and shelves. Without the boundary filter the baseline has precision 0.11 and F1 0.18 on val. The boundary filter removes most of these planes, but it also removes some real walls.

The idea of the planar head is to tell the pipeline which pixels are wall, floor or ceiling before RANSAC starts. Then RANSAC only works on the right pixels and does not need to guess.

### How it works

VGGT stays frozen, we do not train it. We only train a small network on top of it. For every frame:

1. VGGT gives depth, confidence, cameras and its internal features. We take the features from 4 layers of VGGT (layers 4, 11, 17 and 23). Each layer gives a grid of 28 by 37 patches, each patch is a vector of size 2048.
2. The head turns each layer into a feature map of its own resolution and joins them step by step, from the deepest layer to the first one, until it gets one feature map with the full image size (518 by 392). This is the same idea as in the DPT depth model.
3. We also give the head a small hint from depth: normalized depth and how fast depth changes left to right and top to bottom. This helps to see where one surface ends and another starts.
4. From this the head predicts three things for every pixel:
   - class: other, wall, floor or ceiling;
   - normal of the surface;
   - a short vector of 8 numbers (embedding). Pixels from the same wall should get similar vectors, pixels from different walls should get different ones.

### How planes are built from the head output

1. We take only pixels that passed the VGGT confidence filter, have class wall, floor or ceiling, and the head is sure about the class (probability at least 0.45).
2. Walls: RANSAC runs only on wall pixels. Then small pieces of the same wall are joined if they have a similar normal, a similar distance and a similar embedding.
3. Floor and ceiling: RANSAC runs separately for each, at most 3 planes each.
4. Optionally the boundary filter from the baseline can be added on top.

The main difference from the baseline: semantics is used before RANSAC, as a mask of input pixels, and not after RANSAC as a filter of found planes. We checked that this matters. Even perfect classes from the ground truth, if used as a filter after RANSAC, give F1 0.51 on hold-out, while the head used before RANSAC gives 0.53.

### Training

The head learns from ScanNet labels. The loss has three parts: cross entropy for the class, cosine plus L1 error for the normal, and a pull and push loss for the embedding (it pulls pixels of one plane together and pushes different planes apart).

| Setting         | Value                                                                          |
| --------------- | ------------------------------------------------------------------------------ |
| Train data      | 300 ScanNet scenes, 3 frames each                                              |
| Class labels    | NYU40 labels turned into other, wall, floor, ceiling                           |
| Optimizer       | AdamW, learning rate 0.0003, weight decay 0.0001, 1 warm-up epoch, then cosine |
| Batch           | 1 scene (3 frames), gradient clipping 1.0                                      |
| Epochs          | 20, about 9.5 minutes each on a Kaggle T4 GPU                                  |
| Model selection | best epoch by semantic mIoU on the hold-out set                                |

To save time we run VGGT only once per scene and keep its features on disk (about 51 MB per scene). Building this cache took about 16 minutes for all 440 scenes.

## Notebook 05: training the head and first evaluation

### Data split

| Set      | Scenes                                                                | What for                              |
| -------- | --------------------------------------------------------------------- | ------------------------------------- |
| train    | 300                                                                   | training the head                     |
| hold-out | 40                                                                    | choosing the epoch and all thresholds |
| val      | first 100 scenes of the official ScanNet val (300 frames, 761 planes) | final numbers, run only once          |

The hold-out scenes are separated from train by room. In ScanNet one room can have several scans (for example scene0000_00, scene0000_01, scene0000_02), and all scans of one room always go to the same set.

### Training curve

| Epoch         | Train loss | Hold-out loss | mIoU | Wall | Floor | Ceiling |
| ------------- | ---------- | ------------- | ---- | ---- | ----- | ------- |
| 1             | 0.81       | 0.51          | 0.59 | 0.66 | 0.87  | 0.00    |
| 5             | 0.36       | 0.40          | 0.76 | 0.71 | 0.88  | 0.58    |
| 11 (selected) | 0.20       | 0.41          | 0.76 | 0.69 | 0.89  | 0.61    |
| 20            | 0.11       | 0.47          | 0.72 | 0.66 | 0.88  | 0.50    |

What we see:

- Floor is easy for the head from the first epoch. Walls stay at about 0.7. Ceiling is the hardest: the head learns it only after a few epochs, and the result jumps from epoch to epoch because there are few ceiling pixels in the frames.
- After about epoch 5 the head starts to overfit: train loss keeps going down, but hold-out loss goes up.
- Epochs 5 and 11 have almost the same mIoU (0.759 and 0.761), so which one is "best" is decided by noise. In our first run epoch 5 was selected, in the final run epoch 11.
- For the final F1 the epoch almost does not matter. On hold-out it is 0.55, 0.53, 0.53, 0.54 and 0.52 for epochs 5, 8, 11, 17 and 20. So 8 epochs would be enough.

### Results on hold-out

| Method                              | Precision | Recall | F1   | Angle, deg | Distance, mm |
| ----------------------------------- | --------- | ------ | ---- | ---------- | ------------ |
| Baseline (with boundary filter)     | 0.40      | 0.50   | 0.44 | 2.27       | 44.3         |
| Baseline without boundary filter    | 0.13      | 0.54   | 0.20 | 3.34       | 48.4         |
| GT classes as a filter after RANSAC | 0.54      | 0.49   | 0.51 | 2.32       | 45.5         |
| Head                                | 0.53      | 0.53   | 0.53 | 3.70       | 60.4         |
| Head with boundary filter           | 0.58      | 0.49   | 0.53 | 2.36       | 47.3         |

We also checked the thresholds on hold-out. The class probability threshold from 0.3 to 0.9 gives F1 between 0.52 and 0.53, so we kept 0.45. For the baseline we tried a stricter boundary filter (max_behind 0.01 instead of 0.03): it gives F1 0.46 instead of 0.44. We call it "baseline tuned" and use it as a fair comparison for the head.

### Results on val

| Method                              | Precision | Recall | F1   | Angle, deg | Distance, mm | Merged correctly |
| ----------------------------------- | --------- | ------ | ---- | ---------- | ------------ | ---------------- |
| Baseline                            | 0.36      | 0.44   | 0.40 | 2.64       | 46.4         | 67 of 87         |
| Baseline without boundary filter    | 0.11      | 0.50   | 0.18 | 3.57       | 59.8         | 73 of 96         |
| GT classes as a filter after RANSAC | 0.46      | 0.43   | 0.44 | 3.05       | 56.6         | 70 of 87         |
| Baseline tuned                      | 0.41      | 0.42   | 0.41 | 2.62       | 46.5         | 66 of 86         |
| Head                                | 0.51      | 0.51   | 0.51 | 2.85       | 52.7         | 76 of 108        |
| Head with boundary filter           | 0.57      | 0.47   | 0.51 | 2.76       | 52.1         | 68 of 99         |

The head gives F1 0.51 against 0.41 for the tuned baseline, so about 0.10 better. Results on hold-out and on val agree, so the thresholds were not fitted to the hold-out set. The cost is a bit worse geometry: the angle error goes from 2.6 to 2.9 degrees and the distance error from 46 to 53 mm.

## Notebook 06: error analysis and mask growing

In this notebook we tried to understand where the head still loses F1, and how to fix it. Every choice here was made on hold-out. Val was used only for the final table.

### The class map is good, the plane masks are not

When we look at the frames, the head predicts the class of almost every pixel correctly. But the planes built from it often cover only part of a wall.

The reason is the VGGT confidence filter. VGGT is very confident on chairs, edges and corners, but its confidence is almost zero on smooth, plain walls and floor. We drop the 30% least confident pixels, so from a big plain wall only thin stripes are left. Example for one wall in scene0420_00: the wall has 22116 pixels, RANSAC puts 15306 of them into one plane and the rest into small pieces, and after cleaning only 9960 pixels are left in the biggest plane.

We also compared what kind of planes the head finds, and what it would find with perfect classes from the ground truth (oracle):

| Predicted plane compared to GT (hold-out) | Head | Oracle |
| ----------------------------------------- | ---- | ------ |
| Matches a GT plane (IoU at least 0.5)     | 127  | 149    |
| Only a piece of one GT plane              | 56   | 51     |
| Covers several GT planes                  | 48   | 41     |
| Mostly where GT has no plane              | 44   | 26     |

With perfect classes there are almost as many pieces as with the head. So the pieces are not a problem of the classifier, they come from how the planes are built.

### How much better semantics could help (hold-out)

| Variant                                                      | Precision | Recall | F1   |
| ------------------------------------------------------------ | --------- | ------ | ---- |
| Head                                                         | 0.53      | 0.53   | 0.53 |
| Oracle classes from NYU40 labels                             | 0.62      | 0.59   | 0.61 |
| Head with mask growing                                       | 0.61      | 0.61   | 0.61 |
| Oracle NYU40 classes with mask growing                       | 0.72      | 0.69   | 0.70 |
| Oracle class only where a GT plane exists, with mask growing | 0.80      | 0.68   | 0.73 |

Perfect semantics would add about 0.09 to 0.12 F1 on top of the head. The last oracle has a lot fewer false planes. The reason is that the NYU40 labels mark as wall also places where the plane annotation (PlaneRCNN) has no plane, and the head learns exactly these labels. This was the idea for run02 (notebook 07).

### Mask growing

Mask growing is a simple step after the planes are found. The plane equation is still fitted only on reliable pixels. After that we add to the plane mask the pixels that were dropped by the confidence filter but lie close to this plane. Close means: the distance to the plane is smaller than 150 mm or 6% of the depth, whichever is bigger. For the head we also require that the pixel has the same class as the plane, with probability at least 0.45. For the baseline there are no classes, so this check is skipped. The plane equations do not change.

| Tolerance (hold-out, head) | F1   | mIoU | Angle, deg | Distance, mm |
| -------------------------- | ---- | ---- | ---------- | ------------ |
| No growing                 | 0.53 | 0.81 | 3.70       | 60.4         |
| 100 mm or 4%               | 0.60 | 0.89 | 3.95       | 64.0         |
| 150 mm or 6% (chosen)      | 0.61 | 0.89 | 4.63       | 76.4         |
| 250 mm or 10%              | 0.62 | 0.89 | 5.31       | 97.8         |

We chose 150 mm or 6% in our first run, where it gave the best balance. In the final run 100 mm or 4% gives almost the same F1 with better geometry, but we did not change the parameter after the fact, to keep the protocol honest.

To compare fairly, we added the same mask growing to the baseline too.

### Final results on val

| Method                                     | Precision | Recall | F1 (95% interval)   | Angle, deg | Distance, mm | Merged correctly |
| ------------------------------------------ | --------- | ------ | ------------------- | ---------- | ------------ | ---------------- |
| Baseline                                   | 0.36      | 0.44   | 0.40 (0.36 to 0.44) | 2.64       | 46.4         | 67 of 87         |
| Baseline tuned                             | 0.41      | 0.42   | 0.41 (0.37 to 0.46) | 2.62       | 46.5         | 66 of 86         |
| Baseline tuned with mask growing           | 0.54      | 0.55   | 0.55 (0.51 to 0.59) | 3.79       | 62.3         | 80 of 120        |
| Head                                       | 0.51      | 0.51   | 0.51 (0.47 to 0.56) | 2.85       | 52.7         | 76 of 108        |
| Head with mask growing                     | 0.66      | 0.65   | 0.65 (0.62 to 0.69) | 3.09       | 61.6         | 92 of 142        |
| Head with boundary filter and mask growing | 0.73      | 0.60   | 0.66 (0.62 to 0.70) | 2.95       | 59.7         | 82 of 128        |

The 95% intervals were computed with a bootstrap over scenes in notebook 07.

Main points:

- Mask growing alone adds about 0.14 F1, both for the baseline and for the head.
- With the same post-processing the head is still better than the baseline: 0.65 against 0.55. The intervals do not overlap, so the difference is not random.
- Compared to the original baseline, the best version finds 497 correct planes instead of 333, and makes 261 wrong ones instead of 587. With the boundary filter on top it makes only 167 wrong planes.
- The two best versions have the same F1. One has higher recall, the other higher precision and slightly better geometry.

### What did not help

| What we tried (hold-out)                             | Result                                                                              |
| ---------------------------------------------------- | ----------------------------------------------------------------------------------- |
| Confidence filter from 0% to 30% of dropped pixels   | head F1 0.53 to 0.55, lower values make the distance error much worse (up to 73 mm) |
| Class probability threshold from 0.3 to 0.9          | F1 0.52 to 0.53                                                                     |
| Larger RANSAC tolerance (up to 60 mm or 6%)          | head F1 0.52 to 0.54, baseline gets worse, geometry gets worse for both             |
| Average of 4 epochs (5, 8, 11, 14) with mask growing | F1 0.62 against 0.61, inside the noise                                              |

### Limitations

- Merging across views is worse with the head than with the baseline: 65% of walls seen in 2 or more frames are merged correctly, against 77% for the baseline. The merge thresholds were set by hand and we did not tune them.
- With mask growing the geometry becomes worse (angle about 3 degrees instead of 2.6, distance about 60 mm instead of 46 mm). Mask growing does not change the plane equations. The angle and distance are averaged only over matched planes, and with growing more hard planes get matched.
- The head learns NYU40 classes, but the metric uses PlaneRCNN planes. Some real walls have no plane in PlaneRCNN, so they count as errors for every method.
- Hold-out has only 40 scenes and we trained with one seed. The same code run twice gave a different best epoch (5 and 11) and final F1 from 0.65 to 0.69 for the head with mask growing. Differences of 0.01 to 0.02 F1 should not be taken seriously.
- Mask growing is written inside the notebooks (06 and 07) and is not yet a part of the code in src.

## Notebook 07: run02 (labels only where a plane exists) and confidence intervals

### Why we need it

In notebook 06 the best oracle was not "perfect NYU40 classes" but "perfect class only where PlaneRCNN has a plane": it reached F1 0.73 on hold-out with only 47 false planes (the head with mask growing: F1 0.61, 106 false planes). The head is trained on NYU40 labels, which mark as wall also places where the plane annotation has no plane. So the idea of run02 is simple: train the head on labels that exist only where a ground-truth plane exists, and it should stop proposing planes there.

The second goal of this notebook is statistics. All earlier tables are single numbers on 100 scenes, and our own reruns of run01 moved by 0.04 F1. Here we add 95% confidence intervals (bootstrap over scenes) for the main claims of the report.

### What was changed

Everything else (VGGT features, head architecture, loss, hold-out, val, metrics, plane building, mask growing 150 mm or 6%, thresholds) is the same as for run01. The hold-out and val sets are the same scenes: the baseline numbers on them are identical to notebooks 05 and 06 (for example 333 TP, 587 FP, 428 FN on val).

| Setting                   | run01                                         | run02                                                 |
| ------------------------- | --------------------------------------------- | ----------------------------------------------------- |
| Class labels              | NYU40 turned into other, wall, floor, ceiling | class only where a GT plane exists, otherwise "other" |
| Train scenes              | 300                                           | 600                                                   |
| Epochs                    | 20                                            | 8                                                     |
| Weight decay              | 0.0001                                        | 0.01                                                  |
| Epoch time on a Kaggle T4 | about 9.5 minutes                             | about 17.5 minutes                                    |
| Feature cache             | 26 GB                                         | 44 GB                                                 |

Three things changed at the same time (labels, data size, regularisation), so a difference between run01 and run02 cannot be assigned to the labels alone. We did not have time for the clean experiment (300 scenes, old weight decay, new labels).

### Training curve

| Epoch        | Train loss | Hold-out loss | mIoU | Wall | Floor | Ceiling |
| ------------ | ---------- | ------------- | ---- | ---- | ----- | ------- |
| 1            | 0.68       | 0.45          | 0.66 | 0.64 | 0.84  | 0.30    |
| 4 (selected) | 0.37       | 0.37          | 0.70 | 0.66 | 0.85  | 0.42    |
| 5            | 0.32       | 0.37          | 0.70 | 0.66 | 0.85  | 0.41    |
| 8            | 0.23       | 0.36          | 0.69 | 0.61 | 0.86  | 0.41    |

What we see:

- The overfitting is much weaker than in run01: hold-out loss stays between 0.36 and 0.40 from epoch 2 to 8, and the train loss at the end is 0.23 (0.11 for run01). More data and stronger weight decay did what they should.
- Epochs 4 and 5 have the same mIoU (0.701 and 0.699), so the selected epoch is again decided by noise.
- The mIoU of run02 (0.70) cannot be compared with run01 (0.76): they are measured against different labels. In run02 the "other" class contains also the walls without a GT plane, which are hard to predict. The normal error is comparable (7.1° at the selected epoch 4, 5.8° at epoch 8, against 6.7° for run01).

### Results on hold-out

| Method                                            | Precision | Recall | F1   | Angle, deg | Distance, mm | Merged correctly |
| ------------------------------------------------- | --------- | ------ | ---- | ---------- | ------------ | ---------------- |
| Baseline tuned with mask growing                  | 0.53      | 0.58   | 0.55 | 3.37       | 58.7         | 27 of 42         |
| run01: Head                                       | 0.53      | 0.53   | 0.53 | 3.70       | 60.4         | 28 of 45         |
| run01: Head with mask growing                     | 0.61      | 0.61   | 0.61 | 4.63       | 76.4         | 30 of 51         |
| run02: Head                                       | 0.59      | 0.51   | 0.55 | 2.66       | 48.9         | 24 of 41         |
| run02: Head with mask growing                     | 0.68      | 0.59   | 0.63 | 2.84       | 51.5         | 26 of 45         |
| run02: Head with boundary filter and mask growing | 0.72      | 0.56   | 0.63 | 2.46       | 49.6         | 27 of 43         |

On hold-out run02 looks a little better than run01 (0.63 against 0.61) and has clearly better geometry. The oracle from notebook 06 (0.73) is far away: run02 gets only about 0.02 of the 0.12 F1 that perfect "plane-only" labels could give.

### Results on val

The same val[:100] as before. It was used for run02 once.

| Method                                            | Precision | Recall | F1 (95% interval)   | Angle, deg | Distance, mm | Merged correctly |
| ------------------------------------------------- | --------- | ------ | ------------------- | ---------- | ------------ | ---------------- |
| Baseline                                          | 0.36      | 0.44   | 0.40 (0.36 to 0.44) | 2.64       | 46.4         | 67 of 87         |
| Baseline tuned                                    | 0.41      | 0.42   | 0.41 (0.37 to 0.46) | 2.62       | 46.5         | 66 of 86         |
| Baseline tuned with mask growing                  | 0.54      | 0.55   | 0.55 (0.51 to 0.59) | 3.79       | 62.3         | 80 of 120        |
| run01: Head                                       | 0.51      | 0.51   | 0.51 (0.47 to 0.56) | 2.85       | 52.7         | 76 of 108        |
| run01: Head with mask growing                     | 0.66      | 0.65   | 0.65 (0.62 to 0.69) | 3.09       | 61.6         | 92 of 142        |
| run01: Head with boundary filter and mask growing | 0.73      | 0.60   | 0.66 (0.62 to 0.70) | 2.95       | 59.7         | 82 of 128        |
| run02: Head                                       | 0.55      | 0.50   | 0.52 (0.48 to 0.57) | 2.98       | 49.8         | 79 of 100        |
| run02: Head with mask growing                     | 0.69      | 0.63   | 0.66 (0.62 to 0.70) | 3.06       | 52.7         | 92 of 133        |
| run02: Head with boundary filter and mask growing | 0.75      | 0.58   | 0.65 (0.61 to 0.69) | 2.79       | 50.1         | 84 of 122        |

Number of planes for the best versions with mask growing:

| Method                                            | Correct planes (TP) | Wrong planes (FP) | Missed planes (FN) |
| ------------------------------------------------- | ------------------- | ----------------- | ------------------ |
| Baseline                                          | 333                 | 587               | 428                |
| run01: Head with mask growing                     | 497                 | 261               | 264                |
| run02: Head with mask growing                     | 481                 | 213               | 280                |
| run02: Head with boundary filter and mask growing | 439                 | 150               | 322                |

### Confidence intervals

For every method we resampled the 100 val scenes with replacement 2000 times and recomputed F1 each time (the scene is the unit, because the 3 frames of one scene are not independent). For differences we resample the same scenes for both methods (paired), which is a stricter test than comparing two separate intervals.

| Difference in F1 (same scenes)                                     | Value  | 95% interval    |
| ------------------------------------------------------------------ | ------ | --------------- |
| run02 Head − Baseline tuned (no post-processing)                   | +0.111 | 0.078 to 0.145  |
| run02 Head with mask growing − Baseline tuned with mask growing    | +0.114 | 0.074 to 0.154  |
| run02 Head with mask growing − run02 Head (effect of mask growing) | +0.139 | 0.107 to 0.171  |
| run02 Head with mask growing − original Baseline                   | +0.265 | 0.224 to 0.306  |
| run02 − run01 (both with mask growing)                             | +0.007 | −0.019 to 0.034 |

Main points:

- The two main claims of the report are significant: the head is better than the baseline (+0.11 without post-processing and +0.11 with the same post-processing), and mask growing adds about +0.14 F1. None of the intervals touches zero.
- run02 is **not** better than run01. The difference is +0.007 and the interval contains zero. The only visible effect of the new labels is the balance between precision and recall: 48 fewer wrong planes (261 to 213, −18%) for 16 fewer correct planes (497 to 481, −3%).
- The geometry of run02 is better when mask growing is on (distance 52.7 mm against 61.6 mm on val, 51.5 against 76.4 mm on hold-out). We do not know if this is an effect of the labels or of the stronger regularisation. The averages are taken only over matched planes, so they depend on how many hard planes are matched.
- Merging across views does not change: 69% of walls seen in 2 or more frames are merged correctly with run02 (92 of 133), 65% with run01, 77% for the baseline. The number of wrong merges stays small (6 to 7).
- The hypothesis from notebook 06 is only weakly confirmed. A head that learns "wall only where PlaneRCNN has a plane" closes a small part of the gap to the oracle. Our explanation, which we did not test: whether a wall has a PlaneRCNN plane depends on the annotation and is not visible in the image, so the head cannot learn it fully.

### Which model is final

run01 stays the final model. run02 gives no significant gain, and run01 was fixed first. We also do not pick the model with the higher number on val: the val set has now been used to compare two models, and the difference (0.007) is much smaller than the difference between two runs of the same run01 code (F1 0.65 against 0.69). If someone needs fewer false planes more than recall, run02 is a fine alternative.

### Limitations

- The intervals describe only the choice of val scenes. They do not include the variation from training (seed, selected epoch). Our two runs of the same run01 code differ by 0.04 F1 on val, which is bigger than the width of the interval for the run02 − run01 difference (about ±0.03). So the true uncertainty of any comparison between two trained heads is larger than the tables show.
- run02 changes three things at once (see the table above), so the effect of the labels alone is unknown.
- Val[:100] (300 frames, 761 planes) is a small set, and the head-versus-baseline comparison is on one dataset only.
- The paired intervals were computed for run02 only. For the final model (run01) the report uses the unpaired intervals from the same bootstrap: head with mask growing 0.65 (0.62 to 0.69) against baseline tuned with mask growing 0.55 (0.51 to 0.59). They do not overlap, but the paired difference for run01 should be added (see the fixes list).
- Mask growing and the bootstrap are written inside notebook 07 and are not yet part of the code in src.
