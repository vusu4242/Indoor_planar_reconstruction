"""ScanNet Planar Head evaluation pipeline, extracted from notebooks 05–07.
Uses the same feature precision, mask growing and evaluation protocol.
"""
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from . import aggregation, metrics, pipeline, scannet, planar_head as ph

def load_head(path, device="cuda"):
    """Load a trusted checkpoint produced by notebooks 05 or 07."""
    s = torch.load(path, map_location=device, weights_only=False)
    h = ph.PlanarHead(**{k: s["cfg"][k] for k in ("features", "emb_dim", "use_depth")}).to(device)
    h.load_state_dict(s["model"])
    return h.eval(), s["epoch"]

def extract(model, names):
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    imgs = load_and_preprocess_images([scannet.rgb_path(n) for n in names]).to(next(model.parameters()).device)
    store = {}
    hook = model.aggregator.register_forward_hook(lambda m, i, o: store.update(agg=o[0], psi=o[1]))
    try:
        with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
            pr = model(imgs)
    finally:
        hook.remove()
    ex, ik = pose_encoding_to_extri_intri(pr["pose_enc"], imgs.shape[-2:])
    psi = store["psi"]
    out = {"tokens": [store["agg"][i][0, :, psi:, :].to(torch.bfloat16).cpu() for i in ph.LAYER_IDS],
           "depth": pr["depth"][0, ..., 0].float().cpu().numpy(),
           "conf": pr["depth_conf"][0].float().cpu().numpy(),
           "extr": ex[0].float().cpu().numpy(),
           "intr": ik[0].float().cpu().numpy(),
           "hw": tuple(int(x) for x in imgs.shape[-2:])}
    del pr, imgs, store
    torch.cuda.empty_cache()
    return out

@torch.no_grad()
def head_maps(head, c):
    dev = next(head.parameters()).device
    head.eval()
    tokens = [t.to(dev).float() for t in c["tokens"]]
    depth = torch.from_numpy(c["depth"]).float().to(dev)
    out = head(tokens, c["hw"], depth=depth)
    prob, cls = F.softmax(out["sem_logits"], 1).max(1)
    return {"sem_cls": cls.cpu().numpy().astype(np.uint8),
            "sem_prob": prob.cpu().numpy().astype(np.float16),
            "normal": out["normal"].permute(0, 2, 3, 1).cpu().numpy().astype(np.float16),
            "emb": out["embedding"].permute(0, 2, 3, 1).cpu().numpy().astype(np.float16)}

CLS_OF = {"wall": 1, "floor": 2, "ceiling": 3}

def find_planes_head_grow(P, z, valid, head_maps, prob_thr=0.45,
                          grow_tol_mm=150, grow_tol_rel=0.06, **kw):
    lab, planes = ph.find_planes_head(P, z, valid, head_maps, prob_thr=prob_thr, **kw)
    if not planes:
        return lab, planes
    sem, prob = head_maps["sem_cls"], head_maps["sem_prob"]
    cand = (~valid) & (lab == 0) & (z > 0) & (prob >= prob_thr)
    tol = np.maximum(grow_tol_mm, grow_tol_rel * z)
    best_d = np.full(lab.shape, np.inf)
    best_k = np.zeros(lab.shape, np.int32)
    for p in planes:
        dist = np.abs(P @ p["n"] + p["d"])
        m = cand & (sem == CLS_OF[p["type"]]) & (dist < tol) & (dist < best_d)
        best_d[m] = dist[m]
        best_k[m] = p["label"]
    lab = lab.copy()
    lab[best_k > 0] = best_k[best_k > 0]
    return lab, planes

def eval_scene(c, maps, conf_pct=30, scale_mode="self", boundary=False, head_kw=None, return_labs=False):
    head_kw = dict(head_kw or {})
    S = len(c["names"])
    loaded = [{"depth": c["gt_depth"][s].astype(np.float64)} for s in range(S)]
    v = {k: c[k] for k in ("depth", "conf", "extr", "intr")}
    sc, eval_fix = pipeline._scales(v, loaded, scale_mode, conf_pct)
    H, W = c["gt_mask"].shape[-2:]
    rows, items, labs = [], [], []
    for s in range(S):
        z = c["depth"][s] * sc
        P = pipeline.data.backproject(z, c["intr"][s])
        valid = c["conf"][s] > np.percentile(c["conf"][s], conf_pct)
        ms = {k: maps[k][s].astype(np.float32) for k in ("sem_prob", "normal", "emb")}
        ms["sem_cls"] = maps["sem_cls"][s]
        lab, planes = find_planes_head_grow(P, z, valid, ms, boundary=boundary, **head_kw)
        lab_full = cv2.resize(lab, (W, H), interpolation=cv2.INTER_NEAREST)
        g = {"mask": c["gt_mask"][s].astype(np.int32), "planes": c["gt_planes"][s]}
        m = metrics.evaluate(lab_full, [{**p, "d": p["d"] * eval_fix} for p in planes], g)
        gt_id = {q["label"]: q["id"] for q in g["planes"]}
        match = {a: gt_id[b] for a, b, _, _ in m.pop("pairs")}
        rows.append({"кадр": c["names"][s], **m})
        R, t = c["extr"][s][:, :3], c["extr"][s][:, 3] * sc
        for it in aggregation.to_world(planes, lab, P, R, t):
            items.append({**it, "frame": s, "gt_id": match.get(it["label"])})
        if return_labs:
            labs.append(lab_full)
    gid = aggregation.merge_items(items)
    merge = {"кімната": c["scene"], "кадрів": S, "масштаб_помилка": round(eval_fix, 3),
             "площин_до": len(items), "площин_після": max(gid) if gid else 0,
             **metrics.merge_consistency(items, gid)}
    return (rows, merge, labs) if return_labs else (rows, merge)


def process_scene(scene, model, head, n_frames=3, start=0, **kw):
    """Extract features, predict planes and evaluate one ScanNet scene."""
    names = scannet.pick_frames(scene, n_frames, start)
    if len(names) < 2:
        raise ValueError(f"{scene}: fewer than two valid frames")
    c = extract(model, names)
    loaded = [scannet.load_frame(n) for n in names]
    gts = [scannet.gt_frame(f) for f in loaded]
    c.update(scene=scene, names=names,
             gt_depth=np.stack([f["depth"] for f in loaded]).astype(np.uint16),
             gt_mask=np.stack([g["mask"] for g in gts]).astype(np.int16),
             gt_planes=[g["planes"] for g in gts])
    return eval_scene(c, head_maps(head, c), **kw)


def run_all(model, head, scenes, n_frames=3, start=0, **kw):
    rows, merges = [], []
    for i, scene in enumerate(scenes, 1):
        print(f"[{i}/{len(scenes)}] {scene}", flush=True)
        r, m = process_scene(scene, model, head, n_frames, start, **kw)
        rows.extend(r)
        merges.append(m)
    if not rows:
        raise ValueError("No evaluated frames")
    summ = metrics.summarize(rows)
    mg = pd.DataFrame(merges)
    summ["злито_правильно"] = f'{mg["злито_правильно"].sum()}/{mg["стін_на_2+_кадрах"].sum()}'
    summ["злито_різні"] = int(mg["злито_різні"].sum())
    return summ, pd.DataFrame(rows), mg
