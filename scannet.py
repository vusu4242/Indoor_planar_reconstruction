"""
ScanNet (frames 25k) + PlaneRCNN plane annotations.

Data on disk:
    FRAMES_ROOT/sceneXXXX_YY/
        color/000100.jpg      photo, 1296x968
        depth/000100.png      depth, mm, uint16, 640x480
        pose/000100.txt       4x4 camera -> scene
        label/000100.png      NYU40 class per pixel, 1296x968
        intrinsics_depth.txt  K for the depth image
    PLANES_ZIP (ScanNet_planes.zip, read directly, not unpacked):
        ScanNet/scans/sceneXXXX_YY/annotation/
            planes.npy            plane n*d in scene coordinates, metres (n.X = d)
            plane_info.npy        per plane: [(instance, NYU40 class, ...), ...]
            segmentation/100.png  plane id per pixel, encoded in RGB, 640x480

Everything is returned at depth resolution (480x640), in mm, in the same plane convention
as the rest of the package: n.X + d = 0, normal towards the camera (d > 0).

Frame name in code: "scene0000_00/100".
"""
import io
import os
import zipfile

import cv2
import numpy as np

from .ransac import fit_plane_pca

FRAMES_ROOT = "/content/scannet/frames/scannet_frames_25k"
PLANES_ZIP = "/content/ScanNet_planes.zip"

NYU_TO_CLASS = {1: 1, 2: 2, 22: 3}          # NYU40 wall / floor / ceiling -> our classes 1 / 2 / 3
CLASS_TYPE = {1: "wall", 2: "floor", 3: "ceiling"}
NO_PLANE = (-1, 167771)                      # segmentation values meaning "no plane"

_zip = None


def set_paths(frames_root=None, planes_zip=None):
    """Where the frames folder and ScanNet_planes.zip are."""
    global FRAMES_ROOT, PLANES_ZIP, _zip
    FRAMES_ROOT = frames_root or FRAMES_ROOT
    PLANES_ZIP = planes_zip or PLANES_ZIP
    _zip = None


def _zf():
    global _zip
    if _zip is None:
        _zip = zipfile.ZipFile(PLANES_ZIP)
    return _zip


def _ann(scene, rel):
    return _zf().read(f"ScanNet/scans/{scene}/annotation/{rel}")


def list_scenes():
    """Scenes in the frames folder (sceneXXXX_YY)."""
    return sorted(d for d in os.listdir(FRAMES_ROOT) if d.startswith("scene"))


def scene_frames(scene):
    """Frame names of a scene: ["scene0000_00/0", "scene0000_00/100", ...]."""
    idx = sorted(int(f.split(".")[0]) for f in os.listdir(f"{FRAMES_ROOT}/{scene}/color"))
    return [f"{scene}/{i}" for i in idx]


def rgb_path(name):
    """Path to the photo of a frame (for VGGT)."""
    scene, i = name.split("/")
    return f"{FRAMES_ROOT}/{scene}/color/{int(i):06d}.jpg"


def load_frame(name):
    """Everything for one frame, at depth resolution (480x640). None if the camera pose is invalid."""
    scene, i = name.split("/")
    i = int(i)
    base = f"{FRAMES_ROOT}/{scene}"
    pose = np.loadtxt(f"{base}/pose/{i:06d}.txt")
    if not np.isfinite(pose).all():
        return None
    depth = cv2.imread(f"{base}/depth/{i:06d}.png", cv2.IMREAD_UNCHANGED).astype(np.float64)   # mm
    h, w = depth.shape
    rgb = cv2.cvtColor(cv2.imread(f"{base}/color/{i:06d}.jpg"), cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
    label = cv2.imread(f"{base}/label/{i:06d}.png", cv2.IMREAD_UNCHANGED)
    label = cv2.resize(label, (w, h), interpolation=cv2.INTER_NEAREST)
    K = np.loadtxt(f"{base}/intrinsics_depth.txt")[:3, :3]
    raw = cv2.imdecode(np.frombuffer(_ann(scene, f"segmentation/{i}.png"), np.uint8),
                       cv2.IMREAD_UNCHANGED).astype(np.int64)
    seg = (raw[:, :, 2] * 65536 + raw[:, :, 1] * 256 + raw[:, :, 0]) // 100 - 1
    if seg.shape != (h, w):
        seg = cv2.resize(seg.astype(np.int32), (w, h), interpolation=cv2.INTER_NEAREST).astype(np.int64)
    return {"name": name, "scene": scene, "rgb": rgb, "depth": depth, "label": label,
            "seg": seg, "K": K, "pose": pose}


def semantic_classes(f):
    """NYU40 labels -> 0 other, 1 wall, 2 floor, 3 ceiling (same as gt.semantic_classes)."""
    cls = np.zeros(f["label"].shape, np.uint8)
    for nyu, c in NYU_TO_CLASS.items():
        cls[f["label"] == nyu] = c
    return cls


def backproject(depth, K):
    """Depth (mm) -> 3D points in camera coordinates (H, W, 3), mm."""
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    return np.stack([(u - K[0, 2]) / K[0, 0] * depth, (v - K[1, 2]) / K[1, 1] * depth, depth], -1)


def _plane_to_camera(p_w, pose):
    """Annotated plane (vector n*d in scene coordinates, metres, n.X = d) -> (n, d) in camera
    coordinates, mm, our convention n.X + d = 0 with d > 0."""
    off = np.linalg.norm(p_w)
    n_w = p_w / off
    E = np.linalg.inv(pose)                              # scene -> camera
    n = E[:3, :3] @ n_w
    d = -(off + n @ E[:3, 3]) * 1000                     # n.X = off_c  ->  n.X + d = 0
    return (-n, -d) if d < 0 else (n, d)


_INFO_CACHE = {}


def _plane_info(scene):
    if scene not in _INFO_CACHE:
        planes = np.load(io.BytesIO(_ann(scene, "planes.npy")))
        info = np.load(io.BytesIO(_ann(scene, "plane_info.npy")), allow_pickle=True)
        _INFO_CACHE[scene] = (planes, info)
    return _INFO_CACHE[scene]


def gt_frame(f, tol_mm=30, tol_rel=0.01, min_inliers=0.5, min_pixels=500, layout_only=True):
    """GT planes of a frame, cleaned.

    For every annotated plane of the frame:
      - planes with an empty (zero) vector in planes.npy are dropped;
      - layout_only=True keeps only walls, floor and ceiling (NYU40 class from plane_info);
      - plane parameters are refitted with PCA on the GT depth of its pixels
        (planes.npy is fitted to the whole scene and can be off by ~10 cm in a frame);
      - only pixels lying on the plane (|n.X + d| < max(tol_mm, tol_rel * depth)) are kept;
      - a plane is dropped if fewer than min_inliers of its pixels lie on it.
    Returns {"mask", "planes", "points", "valid"} like gt.gt_frame, so metrics.evaluate works as is."""
    planes_w, info = _plane_info(f["scene"])
    P = backproject(f["depth"], f["K"])
    valid = f["depth"] > 0
    tol = np.maximum(tol_mm, tol_rel * f["depth"])
    mask = np.zeros(f["seg"].shape, np.int32)
    planes = []
    for pid in np.unique(f["seg"]):
        if pid in NO_PLANE or pid >= len(planes_w) or np.linalg.norm(planes_w[pid]) < 1e-4:
            continue
        nyu = int(info[pid][0][1])
        cls = NYU_TO_CLASS.get(nyu, 0)
        if layout_only and cls == 0:
            continue
        m = (f["seg"] == pid) & valid
        if m.sum() < min_pixels:
            continue
        X, t = P[m], tol[m]
        # start from the annotated plane (moved into the camera frame): it can be off by ~10 cm,
        # but it is not tilted by furniture inside the mask, as a PCA over all pixels would be
        n, d = _plane_to_camera(planes_w[pid], f["pose"])
        on = np.abs(X @ n + d) < np.maximum(150, 0.05 * X[:, 2])   # loose: 15 cm or 5 % of depth
        if on.sum() < 3:
            on = np.ones(len(X), bool)
        for _ in range(3):                                 # refit on inliers, tighten
            n, d = fit_plane_pca(X[on])
            on = np.abs(X @ n + d) < t
            if on.sum() < 3:
                break
        if on.mean() < min_inliers:
            continue
        keep = m & (np.abs(P @ n + d) < tol)
        k = len(planes) + 1
        mask[keep] = k
        planes.append({"label": k, "id": int(pid), "type": CLASS_TYPE.get(cls, "other"),
                       "nyu": nyu, "n": n, "d": float(d), "pixels": int(keep.sum())})
    return {"mask": mask, "planes": planes, "points": P, "valid": valid}
