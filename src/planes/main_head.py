"""Run ScanNet Planar Head + mask growing from the command line."""
import argparse
import json
import time
from pathlib import Path
import pandas as pd
from . import planar_pipeline, scannet, vggt_model


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--frames-root', required=True)
    ap.add_argument('--planes-zip', required=True)
    ap.add_argument('--checkpoint', required=True, help='Trusted Run01 best.pt')
    ap.add_argument('--scenes-file', required=True, help='Official ScanNet validation list')
    ap.add_argument('--limit', type=int, default=100)
    ap.add_argument('--n-frames', type=int, default=3)
    ap.add_argument('--conf-pct', type=float, default=30)
    ap.add_argument('--prob-thr', type=float, default=0.45)
    ap.add_argument('--grow-tol-mm', type=float, default=150)
    ap.add_argument('--grow-tol-rel', type=float, default=0.06)
    ap.add_argument('--boundary', action='store_true')
    ap.add_argument('--max-behind', type=float, default=0.03)
    ap.add_argument('--tag', default='final_run01')
    ap.add_argument('--out', default=None)
    return ap.parse_args()


def main():
    args = parse_args()
    if args.limit < 1 or args.n_frames < 2 or not 0 <= args.conf_pct < 100 or not 0 <= args.prob_thr <= 1 or min(args.grow_tol_mm, args.grow_tol_rel) < 0:
        raise SystemExit('Invalid evaluation parameters')
    for path in (args.frames_root, args.planes_zip, args.checkpoint, args.scenes_file):
        if not Path(path).exists():
            raise SystemExit(f'Missing input: {path}')
    scannet.set_paths(args.frames_root, args.planes_zip)
    available = set(scannet.list_scenes())
    requested = [s.strip() for s in Path(args.scenes_file).read_text().splitlines() if s.strip()]
    scenes = [s for s in requested if s in available][:args.limit]
    if not scenes:
        raise SystemExit('No requested scenes found')
    if len(scenes) < args.limit:
        print(f'Warning: only {len(scenes)} scenes available')
    out = Path(args.out or f'results/{args.tag}')
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    model = vggt_model.load_model()
    head, epoch = planar_pipeline.load_head(args.checkpoint)
    summ, frames, merges = planar_pipeline.run_all(
        model, head, scenes, n_frames=args.n_frames, conf_pct=args.conf_pct,
        boundary=args.boundary, head_kw=dict(prob_thr=args.prob_thr,
        grow_tol_mm=args.grow_tol_mm, grow_tol_rel=args.grow_tol_rel,
        max_behind=args.max_behind))
    summ.update(frames=len(frames), scenes=len(scenes), time_s=round(time.time()-t0))
    pd.DataFrame([summ]).to_csv(out/'summary.csv', index=False)
    frames.to_csv(out/'frames.csv', index=False)
    merges.to_csv(out/'merge.csv', index=False)
    (out/'config.json').write_text(json.dumps({**vars(args), 'scenes': scenes, 'epoch': int(epoch), 'scale_mode': 'self'}, indent=2))
    print(pd.DataFrame([summ]).to_string(index=False))
    print(f'Results saved to {out}')


if __name__ == '__main__':
    main()
