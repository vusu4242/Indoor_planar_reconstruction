# Indoor Planar Reconstruction

Reconstructing architectural planes (walls, floors and ceilings) from multiple RGB images using the pretrained **VGGT** foundation model. We implement two approaches: a geometric baseline and a learned Planar Head pipeline with semantic-guided RANSAC, mask growing and cross-view merging. The final Run01 pipeline achieves F1 = 0.65 on 100 ScanNet validation scenes, compared with 0.40 for the original baseline and 0.55 for the tuned baseline with mask growing.
**Authors:** Olena Tumak, Yuliana Vus, Maxym Prokopets  
**Course:** Artificial Intelligence · UCU

---

## 1. Problem

Two challenges motivate this project:

- they either produce weak 3D geometry, or require a separate planar segmentation as a prerequisite;
- differences in datasets and evaluation protocols make comparisons of segmentation and 3D geometry quality difficult.

This project's goals are to implement a planar reconstruction pipeline from images and to define a dataset and an evaluation protocol with separate metrics for planar segmentation and for 3D geometry quality.

We use frozen VGGT predictions as input to geometric plane extraction, with an optional learned semantic head.

### **Task**

Input: several RGB images of one room (different viewpoints). \
Output:

- for every frame, a mask of the pixels belonging to each plane;
- 3D parameters of every plane: normal `n` and offset `d` (plane equation `n·X + d = 0` in the camera coordinate system, estimated millimetre scale);
- plane identifiers shared across all views of the room (the same wall seen in different frames gets the same ID).

## 2. Datasets

### Structured3D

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

### ScanNet and PlaneRCNN

**Data.** ScanNet v2, preprocessed subset `scannet_frames_25k` (every 100th video frame: photo, depth,
camera pose, NYU40 labels) and plane annotations from [PlaneRCNN](https://github.com/NVlabs/planercnn).
ScanNet access requires signing its Terms of Use; the data is not included in this repository.

**GT** (`scannet.py`): only walls, floor and ceiling (NYU40 class from `plane_info.npy`); the annotated
plane is refitted on the GT depth, and only pixels within max(30 mm, 1 % of depth) of it are kept.

**Evaluation:** 100 scenes of the official ScanNet val split, 3 consecutive frames per scene.

### ScanNet data split

| Set      | Scenes                                                                | What for                              |
| -------- | --------------------------------------------------------------------- | ------------------------------------- |
| train    | 300                                                                   | training the head                     |
| hold-out | 40                                                                    | choosing the epoch and all thresholds |
| val      | first 100 scenes of the official ScanNet val (300 frames, 761 planes) | final evaluation and comparison       |

The hold-out scenes are separated from train by room. In ScanNet one room can have several scans (for example scene0000_00, scene0000_01, scene0000_02), and all scans of one room always go to the same set.

## 3. Architecture and methodology

### Geometric baseline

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

**VGGT** (`vggt_model.py`). The pretrained VGGT-1B model (`facebook/VGGT-1B`) takes all views of a room together and returns depth, a confidence map, and cameras. For the Structured3D images used here, preprocessing produces 518×294 images, so plane masks are computed at that size and scaled back to the photo size for evaluation.

**Scale** (`pipeline.py`). VGGT depth is given in an arbitrary scale. Two modes:

- `self` (default): the median depth of reliable pixels in the room is set to 2500 mm; GT is not used. The GT scale is applied **only** to plane offsets during evaluation, so the reported offset error is scale-aligned.
- `oracle`: uses GT depth to estimate scale before plane extraction; this is a diagnostic configuration, not a deployable method.

**Planes in a frame** (`ransac.py`, `aggregation.py`):

1. drop the 30% of pixels with the lowest confidence (`--conf-pct`);
2. **Sequential RANSAC**: find the best plane, remove its points, repeat (up to 12 planes), refining each plane with PCA;
3. **Cleaning** (`clean_planes`): split into connected components, morphological opening, discard small fragments;
4. **Merging pieces** (`merge_coplanar`): merge fragments with nearly identical normal (< 5°) and offset;
5. **Boundary filter** (`filter_boundary`): keep only planes with almost no frame points behind them (≤ 3%). This aims to remove furniture and other interior planes, but can also remove architectural planes.

**Merging across views** (`aggregation.to_world`, `merge_items`). Planes are transformed into world coordinates using the VGGT camera poses. Two planes from different frames are considered the same if the angle between normals is < 5°, the offset difference is < 100 mm, and their points touch (distance < 200 mm). Groups are built with union-find.

### Full Planar Head pipeline

The baseline finds planes only from geometry. RANSAC takes the 3D points from VGGT depth and finds flat areas, but it does not know what a wall is. On real rooms from ScanNet it finds a lot of tables, cupboards and shelves. Without the boundary filter the baseline has precision 0.11 and F1 0.18 on val. The boundary filter removes most of these planes, but it also removes some real walls.

The idea of the planar head is to tell the pipeline which pixels are wall, floor or ceiling before RANSAC starts. RANSAC is restricted to pixels predicted to belong to the corresponding architectural class.

### How it works

VGGT stays frozen, we do not train it. We only train a small network on top of it. For every frame:

1. VGGT gives depth, confidence, cameras and its internal features. We take the features from 4 layers of VGGT (layers 4, 11, 17 and 23). Each layer gives a grid of 28 by 37 patches, each patch is a vector of size 2048.
2. The head turns each layer into a feature map of its own resolution and joins them step by step, from the deepest layer to the first one, until it gets one feature map with the preprocessed ScanNet image size (518 by 392). This is the same idea as in the DPT depth model.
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

```mermaid
flowchart TD
    A[RGB views] --> B[Frozen VGGT]
    B --> C[Depth, confidence, cameras]
    B --> D[Multi-layer features]
    D --> E[Planar Head]
    C --> F[Scaled 3D points]
    C --> E
    E --> G[Class-guided RANSAC and fragment aggregation]
    F --> G
    G --> H[Mask growing]
    H --> I[Cross-view merging]
    I --> J[Plane masks, parameters and shared IDs]
```

The final configuration uses Run01 with mask growing and no boundary filter. The implementation is in `src/planes/planar_pipeline.py`; `src/planes/main_head.py` provides the evaluation CLI.

### Mask growing

Mask growing is a simple step after the planes are found. The plane equation is still fitted only on reliable pixels. After that we add to the plane mask the pixels that were dropped by the confidence filter but lie close to this plane. Close means: the distance to the plane is smaller than 150 mm or 6% of the depth, whichever is bigger. For the head we also require that the pixel has the same class as the plane, with probability at least 0.45. For the baseline there are no classes, so this check is skipped. The plane equations do not change.

## 4. Metrics

Evaluation protocol (`metrics.py`):

- predicted planes are matched to GT with the Hungarian algorithm on **IoU**, threshold 0.5;
- IoU is computed only over pixels that GT considers planes (mirrors, doors, etc. are not penalized);
- GT planes smaller than 0.5% of the frame are ignored;
- **TP / FP / FN → Precision, Recall, F1** (aggregated over all frames), **matched plane mIoU** (mean of per-frame matched-pair IoUs, excluding frames without matches);
- 3D errors for matched pairs only (per-frame means averaged across frames with matches): **normal angle** (°) and **offset error** (mm);
- **cross-view merging quality**: among GT IDs with at least two matched predictions, count IDs whose predictions all share one group; also count groups containing multiple distinct matched GT IDs. The denominator is method-dependent, and the implementation does not explicitly require distinct frame IDs when counting matched predictions.

## 5. Experiments

### Structured3D baseline ablations

> All parameters are tuned on `val`. The reported Structured3D results are validation results; no test results are reported here.

### Ablation on val (`self` scale)

| Configuration                       | TP   | FP   | FN   | Precision | Recall | F1   | mIoU | Angle, ° | Offset, mm |
| ----------------------------------- | ---- | ---- | ---- | --------- | ------ | ---- | ---- | -------- | ---------- |
| RANSAC + cleaning                   | 1159 | 6363 | 1182 | 0.15      | 0.50   | 0.24 | 0.77 | 2.57     | 80.7       |
| + merging pieces                    | 1300 | 4395 | 1041 | 0.23      | 0.56   | 0.32 | 0.78 | 2.52     | 80.0       |
| + boundary filter (main method)     | 1029 | 1622 | 1312 | 0.39      | 0.44   | 0.41 | 0.78 | 1.77     | 69.9       |
| main method, GT scale (upper bound) | 1074 | 1688 | 1267 | 0.39      | 0.46   | 0.42 | 0.78 | 1.95     | 71.3       |

### Cross-view merging (val)

| GT IDs with 2+ matches | Merged correctly | Wrong merges |
| ---------------------- | ---------------- | ------------ |
| 279                    | 200 (72%)        | 0            |

### Experiments with the baseline (first 20 val rooms)

Each experiment changes one thing; on the same subset.

| Experiment                                                                       | Result                                                             |
| -------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| confidence threshold `conf_pct`                                                  | matters most: 10 % → F1 0.51 (default 30 %: 0.43)                  |
| minimal piece size `clean_min_frac`                                              | 0.02 → F1 0.48 (default 0.005: 0.43)                               |
| boundary filter threshold `max_behind`                                           | small effect (F1 0.42–0.44 for 0.01–0.08); without the filter 0.35 |
| boundary filter variants, opening / closing, bilateral filter, `ransac_min_frac` | no gain                                                            |
| scale from GT instead of our estimate                                            | F1 0.43 → 0.44: the scale is not a bottleneck                      |
| perfect semantics instead of the boundary filter (oracle)                        | F1 0.43 → 0.57: demonstrates the potential benefit of semantics    |

Also tried and removed: cutting the frame into regions before RANSAC, CLAHE on the photos before VGGT.

### Initial baseline evaluation on ScanNet

| Configuration                   | Precision | Recall | F1   | mIoU | Angle, ° | Offset, mm | Merged correctly | Wrong merges |
| ------------------------------- | --------- | ------ | ---- | ---- | -------- | ---------- | ---------------- | ------------ |
| without boundary filter         | 0.11      | 0.50   | 0.18 | 0.80 | 4.5      | 67         | 71/96            | 4            |
| with boundary filter (baseline) | 0.35      | 0.44   | 0.39 | 0.82 | 2.7      | 49         | 67/84            | 2            |

The method works on real photos with a small loss (Structured3D: F1 0.41). Real rooms have more flat
furniture: without the boundary filter there are 8 false planes per correct one.

This initial evaluation uses a different selection of photographs from the later Planar Head comparisons. The numbers are therefore not directly interchangeable with the baseline results in the final comparison.

### Run01 training

The head learns from ScanNet labels. The loss has three parts: cross entropy for the class, cosine plus L1 error for the normal, and a pull and push loss for the embedding (it pulls pixels of one plane together and pushes different planes apart).

| Setting         | Value                                                                          |
| --------------- | ------------------------------------------------------------------------------ |
| Train data      | 300 ScanNet scenes, 3 frames each                                              |
| Class labels    | NYU40 labels turned into other, wall, floor, ceiling                           |
| Optimizer       | AdamW, learning rate 0.0003, weight decay 0.0001, 1 warm-up epoch, then cosine |
| Batch           | 1 scene (3 frames), gradient clipping 1.0                                      |
| Epochs          | 20, about 9.5 minutes each on a Kaggle T4 GPU                                  |
| Model selection | best epoch by semantic mIoU (4 classes) on the hold-out set                    |

VGGT features were cached for training to avoid repeated backbone inference.

### Training curve

| Epoch         | Train loss | Hold-out loss | Semantic mIoU (4 classes) | Wall | Floor | Ceiling |
| ------------- | ---------- | ------------- | ------------------------- | ---- | ----- | ------- |
| 1             | 0.81       | 0.51          | 0.59                      | 0.66 | 0.87  | 0.00    |
| 5             | 0.36       | 0.40          | 0.76                      | 0.71 | 0.88  | 0.58    |
| 11 (selected) | 0.20       | 0.41          | 0.76                      | 0.69 | 0.89  | 0.61    |
| 20            | 0.11       | 0.47          | 0.72                      | 0.66 | 0.88  | 0.50    |

What we see:

- Floor is easy for the head from the first epoch. Walls stay at about 0.7. Ceiling is the hardest: the head learns it only after a few epochs, and the result jumps from epoch to epoch because there are few ceiling pixels in the frames.
- After about epoch 5 the head starts to overfit: train loss keeps going down, but hold-out loss goes up.
- Epochs 5 and 11 have almost the same mIoU (0.759 and 0.761), so their measured performance is very similar. In our first run epoch 5 was selected, in the final run epoch 11.
- For the final F1 the epoch almost does not matter. On hold-out it is 0.55, 0.53, 0.53, 0.54 and 0.52 for epochs 5, 8, 11, 17 and 20. This suggests that shorter training may be sufficient, but does not establish an optimal training duration.

### Results on hold-out

| Method                              | Precision | Recall | F1   | Normal error, ° | Offset error, mm |
| ----------------------------------- | --------- | ------ | ---- | --------------- | ---------------- |
| Baseline (with boundary filter)     | 0.40      | 0.50   | 0.44 | 2.27            | 44.3             |
| Baseline without boundary filter    | 0.13      | 0.54   | 0.20 | 3.34            | 48.4             |
| GT classes as a filter after RANSAC | 0.54      | 0.49   | 0.51 | 2.32            | 45.5             |
| Head                                | 0.53      | 0.53   | 0.53 | 3.70            | 60.4             |
| Head with boundary filter           | 0.58      | 0.49   | 0.53 | 2.36            | 47.3             |

We also checked the thresholds on hold-out. The semantic probability threshold was set to 0.45. For the baseline we tried a stricter boundary filter (max_behind 0.01 instead of 0.03): it gives F1 0.46 instead of 0.44. We call it "baseline tuned" and use it as a fair comparison for the head.

Using GT classes after RANSAC yields F1 0.51 on hold-out, compared with 0.53 for the learned head before RANSAC. These configurations differ in more than the placement of semantics, so this comparison is not an isolated test of placement.

### Error analysis and oracle experiments

We investigated the remaining plane detection errors on hold-out.

### The class map is good, the plane masks are not

When we look at the frames, the head produces reasonably accurate semantic maps. But the planes built from it often cover only part of a wall.

A major contributor is the VGGT confidence filter. VGGT is very confident on chairs, edges and corners, but its confidence is almost zero on smooth, plain walls and floor. We drop the 30% least confident pixels, so from a big plain wall only thin stripes are left. Example for one wall in scene0420_00: the wall has 22116 pixels, RANSAC puts 15306 of them into one plane and the rest into small pieces, and after cleaning only 9960 pixels are left in the biggest plane.

We also compared what kind of planes the head finds, and what it would find with perfect classes from the ground truth (oracle):

| Predicted plane compared to GT (hold-out) | Head | Oracle |
| ----------------------------------------- | ---- | ------ |
| Matches a GT plane (IoU at least 0.5)     | 127  | 149    |
| Only a piece of one GT plane              | 56   | 51     |
| Covers several GT planes                  | 48   | 41     |
| Mostly where GT has no plane              | 44   | 26     |

With perfect classes there are almost as many pieces as with the head. This suggests that fragmentation cannot be explained by classification errors alone.

### How much better semantics could help (hold-out)

| Variant                                                      | Precision | Recall | F1   |
| ------------------------------------------------------------ | --------- | ------ | ---- |
| Head                                                         | 0.53      | 0.53   | 0.53 |
| Oracle classes from NYU40 labels                             | 0.62      | 0.59   | 0.61 |
| Head with mask growing                                       | 0.61      | 0.61   | 0.61 |
| Oracle NYU40 classes with mask growing                       | 0.72      | 0.69   | 0.70 |
| Oracle class only where a GT plane exists, with mask growing | 0.80      | 0.68   | 0.73 |

The oracle experiments suggest further potential gains from improved semantics. The plane-only oracle also motivated Run02, described below.

### Mask growing ablation

| Tolerance (hold-out, head) | F1   | Matched plane mIoU | Normal error, ° | Offset error, mm |
| -------------------------- | ---- | ------------------ | --------------- | ---------------- |
| No growing                 | 0.53 | 0.81               | 3.70            | 60.4             |
| 100 mm or 4%               | 0.60 | 0.89               | 3.95            | 64.0             |
| 150 mm or 6% (chosen)      | 0.61 | 0.89               | 4.63            | 76.4             |
| 250 mm or 10%              | 0.62 | 0.89               | 5.31            | 97.8             |

We chose 150 mm or 6% in our first run, where it gave the best balance. In the final run 100 mm or 4% gives almost the same F1 with better geometry, but we did not change the parameter after the fact, to retain the previously selected configuration.

To compare fairly, we added the same mask growing to the baseline too.

### What did not help

| What we tried (hold-out)                             | Result                                                                              |
| ---------------------------------------------------- | ----------------------------------------------------------------------------------- |
| Confidence filter from 0% to 30% of dropped pixels   | head F1 0.53 to 0.55, lower values make the distance error much worse (up to 73 mm) |
| Class probability threshold from 0.3 to 0.9          | F1 0.52 to 0.53                                                                     |
| Larger RANSAC tolerance (up to 60 mm or 6%)          | head F1 0.52 to 0.54, baseline gets worse, geometry gets worse for both             |
| Average of 4 epochs (5, 8, 11, 14) with mask growing | F1 0.62 against 0.61, inside the noise                                              |

### Alternative training configuration (Run02)

In the oracle experiments the best oracle was not "perfect NYU40 classes" but "perfect class only where PlaneRCNN has a plane": it reached F1 0.73 on hold-out with only 47 false planes (the head with mask growing: F1 0.61, 106 false planes). The head is trained on NYU40 labels, which mark as wall also places where the plane annotation has no plane. So the idea of run02 is simple: train the head on labels that exist only where a ground-truth plane exists, to test whether this reduces predictions outside annotated planes.

### What was changed

Everything else (VGGT features, head architecture, loss, hold-out, val, metrics, plane building, mask growing 150 mm or 6%, thresholds) is the same as for run01. The hold-out and val sets use the same scenes and frame selections as the later Run01 comparisons: the baseline numbers on them are identical to notebooks 05 and 06 (for example 333 TP, 587 FP, 428 FN on val).

| Setting                   | run01                                         | run02                                                 |
| ------------------------- | --------------------------------------------- | ----------------------------------------------------- |
| Class labels              | NYU40 turned into other, wall, floor, ceiling | class only where a GT plane exists, otherwise "other" |
| Train scenes              | 300                                           | 600                                                   |
| Epochs                    | 20                                            | 8                                                     |
| Weight decay              | 0.0001                                        | 0.01                                                  |
| Epoch time on a Kaggle T4 | about 9.5 minutes                             | about 17.5 minutes                                    |
| Feature cache             | 26 GB                                         | 44 GB                                                 |

Four training settings changed at the same time (labels, data size, regularisation and epoch count), so a difference between run01 and run02 cannot be assigned to the labels alone. We did not have time for the clean experiment (300 scenes, old weight decay, new labels).

### Training curve

| Epoch        | Train loss | Hold-out loss | Semantic mIoU (4 classes) | Wall | Floor | Ceiling |
| ------------ | ---------- | ------------- | ------------------------- | ---- | ----- | ------- |
| 1            | 0.68       | 0.45          | 0.66                      | 0.64 | 0.84  | 0.30    |
| 4 (selected) | 0.37       | 0.37          | 0.70                      | 0.66 | 0.85  | 0.42    |
| 5            | 0.32       | 0.37          | 0.70                      | 0.66 | 0.85  | 0.41    |
| 8            | 0.23       | 0.36          | 0.69                      | 0.61 | 0.86  | 0.41    |

What we see:

- The overfitting is much weaker than in run01: hold-out loss stays between 0.36 and 0.40 from epoch 2 to 8, and the train loss at the end is 0.23 (0.11 for run01). The observed loss curves suggest less overfitting, but the individual effects of the changed settings were not isolated.
- Epochs 4 and 5 have the same mIoU (0.701 and 0.699), so their measured mIoU is very similar.
- The mIoU of run02 (0.70) cannot be compared with run01 (0.76): they are measured against different labels. In run02 the "other" class contains also the walls without a GT plane, which are hard to predict. The normal error is comparable (7.1° at the selected epoch 4, 5.8° at epoch 8, against 6.7° for run01).

### Results on hold-out

| Method                                            | Precision | Recall | F1   | Normal error, ° | Offset error, mm | Merged correctly |
| ------------------------------------------------- | --------- | ------ | ---- | --------------- | ---------------- | ---------------- |
| Baseline tuned with mask growing                  | 0.53      | 0.58   | 0.55 | 3.37            | 58.7             | 27 of 42         |
| run01: Head                                       | 0.53      | 0.53   | 0.53 | 3.70            | 60.4             | 28 of 45         |
| run01: Head with mask growing                     | 0.61      | 0.61   | 0.61 | 4.63            | 76.4             | 30 of 51         |
| run02: Head                                       | 0.59      | 0.51   | 0.55 | 2.66            | 48.9             | 24 of 41         |
| run02: Head with mask growing                     | 0.68      | 0.59   | 0.63 | 2.84            | 51.5             | 26 of 45         |
| run02: Head with boundary filter and mask growing | 0.72      | 0.56   | 0.63 | 2.46            | 49.6             | 27 of 43         |

On hold-out run02 looks a little better than run01 (0.63 against 0.61) and has clearly better geometry. The plane-only oracle (0.73) is far away: run02 gets only about 0.02 of the 0.12 F1 that perfect "plane-only" labels could give.

## 6. Final evaluation results

All configurations below are evaluated on the same selection of ScanNet validation frames (100 scenes, 300 frames, 761 eligible GT planes). Model selection and threshold tuning were performed on hold-out; the validation subset was used to compare the selected configurations.

| Method                                            | Precision | Recall | F1 (95% interval)   | Normal error, ° | Offset error, mm | Correctly merged / eligible GT IDs |
| ------------------------------------------------- | --------- | ------ | ------------------- | --------------- | ---------------- | ---------------------------------- |
| Baseline                                          | 0.36      | 0.44   | 0.40 (0.36 to 0.44) | 2.64            | 46.4             | 67 of 87                           |
| Baseline tuned                                    | 0.41      | 0.42   | 0.41 (0.37 to 0.46) | 2.62            | 46.5             | 66 of 86                           |
| Baseline tuned with mask growing                  | 0.54      | 0.55   | 0.55 (0.51 to 0.59) | 3.79            | 62.3             | 80 of 120                          |
| run01: Head                                       | 0.51      | 0.51   | 0.51 (0.47 to 0.56) | 2.85            | 52.7             | 76 of 108                          |
| **run01: Head with mask growing (final)**         | 0.66      | 0.65   | 0.65 (0.62 to 0.69) | 3.09            | 61.6             | 92 of 142                          |
| run01: Head with boundary filter and mask growing | 0.73      | 0.60   | 0.66 (0.62 to 0.70) | 2.95            | 59.7             | 82 of 128                          |
| run02: Head                                       | 0.55      | 0.50   | 0.52 (0.48 to 0.57) | 2.98            | 49.8             | 79 of 100                          |
| run02: Head with mask growing                     | 0.69      | 0.63   | 0.66 (0.62 to 0.70) | 3.06            | 52.7             | 92 of 133                          |
| run02: Head with boundary filter and mask growing | 0.75      | 0.58   | 0.65 (0.61 to 0.69) | 2.79            | 50.1             | 84 of 122                          |

Number of planes for the best versions with mask growing:

| Method                                            | Correct planes (TP) | Wrong planes (FP) | Missed planes (FN) |
| ------------------------------------------------- | ------------------- | ----------------- | ------------------ |
| Baseline                                          | 333                 | 587               | 428                |
| **run01: Head with mask growing (final)**         | 497                 | 261               | 264                |
| run02: Head with mask growing                     | 481                 | 213               | 280                |
| run02: Head with boundary filter and mask growing | 439                 | 150               | 322                |

Run01 with mask growing improves F1 from 0.40 to 0.65 compared with the original baseline, and from 0.55 to 0.65 compared with the tuned baseline using the same post-processing. Mask growing improves detection for both approaches. The boundary-filter variant trades recall for precision.

### Confidence intervals

For every method we resampled the 100 val scenes with replacement 2000 times and recomputed F1 each time (the scene is the unit, because the 3 frames of one scene are not independent). For differences we resample the same scenes for both methods (paired), which is a stricter test than comparing two separate intervals.

| Difference in F1 (same scenes)                                     | Value  | 95% interval    |
| ------------------------------------------------------------------ | ------ | --------------- |
| run02 Head − Baseline tuned (no post-processing)                   | +0.111 | 0.078 to 0.145  |
| run02 Head with mask growing − Baseline tuned with mask growing    | +0.114 | 0.074 to 0.154  |
| run02 Head with mask growing − run02 Head (effect of mask growing) | +0.139 | 0.107 to 0.171  |
| run02 Head with mask growing − original Baseline                   | +0.265 | 0.224 to 0.306  |
| run02 − run01 (both with mask growing)                             | +0.007 | −0.019 to 0.034 |

The paired intervals for Run02 versus the tuned baseline and for the Run02 mask-growing effect exclude zero. Run01 and the tuned baseline with growing have non-overlapping individual intervals; a paired interval for this specific comparison has not been computed. Run02 does not demonstrate a statistically significant F1 improvement over Run01. It has fewer false positives and lower recall, but these differences cannot be attributed to the labels alone.

### Which model is final

run01 stays the final model. run02 does not demonstrate a statistically significant F1 gain, and run01 was fixed first. We also do not pick the model with the higher number on val: the val set has now been used to compare two models, and the difference (0.007) is much smaller than the difference between two runs of the same run01 code (F1 0.65 against 0.69). If someone needs fewer false planes more than recall, run02 is a fine alternative.

## 7. Limitations and future work

- The `self` scale is heuristic (median depth = 2.5 m), so absolute distances are off (depth AbsRel 0.50 vs 0.125 with the GT scale). Its effect on aggregate detection F1 is small: with the GT scale F1 changes only 0.41 → 0.42.
- RANSAC, cleaning, and boundary-filter thresholds are set by hand and tuned on `val`.
- VGGT depth fails when the camera stands right next to a wall or a door frame, and on glass (it predicts the room behind it).

- The conditional merging rate is lower with the head than with the baseline: 65% of GT IDs with at least two matched predictions are merged correctly, against 77% for the baseline. The merge thresholds were set by hand and we did not tune them.
- With mask growing the average error over matched planes increases (angle about 3 degrees instead of 2.6, distance about 60 mm instead of 46 mm). Mask growing does not change the plane equations. The angle and distance are averaged only over matched planes, and with growing more hard planes get matched.
- The head learns NYU40 classes, but the metric uses PlaneRCNN planes. Some real walls have no plane in PlaneRCNN, so they count as errors for every method.
- Hold-out has only 40 scenes and we trained with one seed. The same code run twice gave a different best epoch (5 and 11) and final F1 from 0.65 to 0.69 for the head with mask growing. Differences of 0.01 to 0.02 F1 should not be taken seriously.

- The intervals quantify uncertainty from resampling validation scenes. They do not include the variation from training (seed, selected epoch). Our two runs of the same run01 code differ by 0.04 F1 on val, which is bigger than the approximate half-width of the interval for the run02 − run01 difference (about ±0.03). So the true uncertainty of any comparison between two trained heads is larger than the tables show.
- run02 changes four training settings at once (see the Run02 settings), so the effect of the labels alone is unknown.
- Val[:100] (300 frames, 761 planes) is a small set, and the head-versus-baseline comparison is on one dataset only.
- The paired comparisons against the baseline were computed for Run02 only. For the final model (run01) the report uses the unpaired intervals from the same bootstrap: head with mask growing 0.65 (0.62 to 0.69) against baseline tuned with mask growing 0.55 (0.51 to 0.59). They do not overlap, but the paired difference for run01 should be added (future work).

- Bootstrap analysis remains in the research notebooks; mask growing is implemented in the new source pipeline.
- The source CLI requires an end-to-end GPU reproduction check against the reported results.

## 8. Installation and usage

### Installation

A Python environment with a CUDA-enabled GPU and a compatible PyTorch installation is recommended.

Clone the repository and navigate to its root directory. Install the project dependencies and the local Python package:

```bash
pip install -r requirements.txt
pip install -e .
```

The `requirements.txt` file specifies the required dependencies, including VGGT. The `pyproject.toml` file configures the installation of the local `planes` package, allowing both pipelines to be launched directly from the command line.

Pretrained VGGT weights are downloaded on first use.

### Geometric baseline (Structured3D)

The geometric baseline is implemented in `src/planes/pipeline.py`, with `src/planes/main.py` providing a command-line entry point.

**Required inputs:**

- Structured3D dataset, downloaded separately from the official website.
- Dataset split provided in `src/planes/split.json`.

Run a quick evaluation on two rooms:

```bash
python -m planes.main --root /path/to/Structured3D --split val --limit 2
```

To evaluate the full validation split, run:

```bash
python -m planes.main --root /path/to/Structured3D --split val
```

The ScanNet baseline evaluation utilities are implemented in `src/planes/scannet.py`.

#### Baseline CLI parameters

| Parameter                    | Description                                                  |
| ---------------------------- | ------------------------------------------------------------ |
| `--root`                     | Path to the Structured3D dataset (`scene_*/room*/view*/...`) |
| `--split {train,val,test}`   | Dataset split to evaluate                                    |
| `--scenes ...`               | Specific scenes to process                                   |
| `--limit N`                  | Process only the first N rooms                               |
| `--scale-mode {self,oracle}` | Estimate scale without GT or using GT depth                  |
| `--ablation`                 | Compare RANSAC, merging pieces, and boundary filtering       |
| `--conf-pct`                 | Percentage of least-confident pixels to discard              |
| `--no-merge`                 | Disable merging of plane fragments                           |
| `--no-boundary`              | Disable the boundary filter                                  |
| `--tag`                      | Experiment name                                              |
| `--out`                      | Output directory                                             |

For the complete list of available parameters:

```bash
python -m planes.main --help
```

### Full Planar Head pipeline (ScanNet)

The final learned pipeline combines frozen VGGT features, a trained Planar Head (Run01), semantic-guided RANSAC, mask growing, and cross-view plane merging.

The implementation is available in `src/planes/planar_pipeline.py`, with `src/planes/main_head.py` providing a command-line entry point.

**Required inputs:**

- Preprocessed ScanNet frames (`scannet_frames_25k`).
- PlaneRCNN plane annotations (`ScanNet_planes_25k.zip`).
- A trained Run01 checkpoint (`runs/run01/best.pt`).
- The official ScanNet validation scene list (`scannetv2_val.txt`).
- A CUDA-enabled GPU.

The datasets and trained Planar Head weights are not included in the repository. The Run01 checkpoint can be obtained by following the training procedure provided in `notebooks/05-planar-head-run01.ipynb`.

The pipeline extracts VGGT features directly from the input images, so a precomputed feature cache is not required for inference.

#### Default configuration

| Parameter                       | Value    |
| ------------------------------- | -------- |
| Frames per scene                | 3        |
| Validation scenes               | 100      |
| Confidence percentile           | 30       |
| Semantic probability threshold  | 0.45     |
| Mask growing absolute tolerance | 150 mm   |
| Mask growing relative tolerance | 0.06     |
| Boundary filter                 | Disabled |
| Scale estimation                | Self     |

#### Running the pipeline

```bash
python -m planes.main_head \
    --frames-root /path/to/scannet_frames_25k \
    --planes-zip /path/to/ScanNet_planes_25k.zip \
    --checkpoint /path/to/run01/best.pt \
    --scenes-file /path/to/scannetv2_val.txt
```

Replace the placeholder paths with the actual locations of the datasets and checkpoint.

Add `--limit 2` to perform a quick evaluation on two scenes before running the full validation subset.

To reproduce the reported final results, use the selected Run01 checkpoint, the original validation scene and frame selection, and the corresponding evaluation configuration.

For the complete list of available parameters:

```bash
python -m planes.main_head --help
```

### Evaluation outputs

Both command-line interfaces save evaluation outputs to `results/<tag>/` by default (`final_run01` for the Full Planar Head pipeline).

| File          | Contents                                     |
| ------------- | -------------------------------------------- |
| `summary.csv` | Overall evaluation metrics                   |
| `frames.csv`  | Per-frame detection and geometry metrics     |
| `merge.csv`   | Cross-view plane merging results             |
| `config.json` | Run parameters and evaluated rooms or scenes |

### Saved experimental results

The [`results/`](results/) directory contains saved experimental outputs supporting the quantitative results reported in this README:

- Geometric baseline evaluations on Structured3D and ScanNet.
- Ablation studies and parameter tuning experiments.
- Planar Head training histories and configurations for Run01 and Run02.
- Mask growing experiments.
- Final model comparisons on ScanNet.
- Bootstrap confidence intervals and paired comparisons.

The [`notebooks/`](notebooks/) directory contains the training procedures, ablation studies, error analysis, and statistical evaluation used throughout the project.

Both reconstruction pipelines are implemented in `src/planes/` and can be launched independently of the research notebooks once the required datasets and model weights are available.

## 9. Repository structure

```text
indoor_planar_reconstruction/
├── notebooks/               # Research experiments
├── results/                 # Experimental results and evaluation metrics
├── src/
│   └── planes/
│       ├── __init__.py
│       ├── aggregation.py    # Plane cleaning and merging
│       ├── data.py           # Structured3D data loading
│       ├── gt.py             # Ground-truth plane construction
│       ├── main.py           # Geometric baseline CLI
│       ├── main_head.py      # Full Planar Head CLI
│       ├── metrics.py        # Evaluation metrics
│       ├── pipeline.py       # Geometric baseline pipeline
│       ├── planar_head.py    # Planar Head architecture and training
│       ├── planar_pipeline.py # Full Planar Head pipeline
│       ├── ransac.py         # Plane fitting and Sequential RANSAC
│       ├── scannet.py        # ScanNet loading and evaluation
│       ├── split.json        # Structured3D dataset split
│       └── vggt_model.py     # VGGT inference
├── requirements.txt         # Project dependencies
├── pyproject.toml           # Python package configuration
└── README.md                # Project documentation
```

The `src/planes/` package contains the implementation
of both reconstruction pipelines. The `notebooks/`
directory contains training experiments, ablation
studies, error analysis and statistical evaluation.
The `results/` directory stores the corresponding
experimental outputs.

## 10. AI usage

| Tool               | What it was used for                                                   |
| ------------------ | ---------------------------------------------------------------------- |
| Claude (Anthropic) | Generating code for the pipeline; editing text for the project reports |

Also: the project uses the pretrained **VGGT-1B** model (Meta AI) without fine-tuning.

## 11. Contribution statement

Dataset preparation - Olena Tumak\
Baseline pipeline (aggregation) - Yuliana Vus\
Experiments, parameter tuning for baseline - Yuliana Vus, Olena Tumak\
Confidence threshold experiments for baseline - Maksym Prokopets\
Planar head - Maksym Prokopets\
Experiments and training Planar Head - Olena Tumak, Maxym Prokopets\
Final pipeline - Olena Tumak

## 12. References

- **VGGT**: Wang et al., _VGGT: Visual Geometry Grounded Transformer_, CVPR 2025. <https://github.com/facebookresearch/vggt>
- **Structured3D**: Zheng et al., _Structured3D: A Large Photo-realistic Dataset for Structured 3D Modeling_, ECCV 2020. <https://structured3d-dataset.org/>

- **ScanNet**: Dai et al., _ScanNet: Richly-annotated 3D Reconstructions of Indoor Scenes_, CVPR 2017. <https://www.scan-net.org/>
- **PlaneRCNN**: Liu et al., _PlaneRCNN: 3D Plane Detection and Reconstruction from a Single Image_, CVPR 2019. <https://github.com/NVlabs/planercnn>
- **DPT**: Ranftl et al., _Vision Transformers for Dense Prediction_, ICCV 2021.
