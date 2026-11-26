#!/usr/bin/env python3
"""Does better matching fix SfM on foliage? Reconstruct real DJI photos with COLMAP.

  python run_sfm.py --images DIR                       # sift baseline + loftr
  python run_sfm.py --images DIR --methods loftr,lightglue --pair-dist 40

sift      : COLMAP's own SIFT extraction + exhaustive matching (its best case)
loftr / lightglue : learned matches on GPS-neighbour pairs (rotated upright via metadata
            yaw), merged into per-image keypoints, verified and mapped by COLMAP.
Writes <out>/<method>/{database.db, sparse/N, summary.json} and <out>/summary.csv.
"""
import argparse
import csv
import glob
import json
import os
import time

import cv2

from foliage import dji_meta, matchers, sfm


def mapper_options(pycolmap):
    opts = pycolmap.IncrementalPipelineOptions()
    opts.multiple_models = True  # report fragmentation instead of hiding it
    return opts


def reconstruct(db, image_dir, out, pycolmap):
    os.makedirs(out, exist_ok=True)
    recs = pycolmap.incremental_mapping(db, image_dir, out, mapper_options(pycolmap))
    return sorted(recs.values(), key=lambda r: -r.num_reg_images())


def run_sift(image_dir, names, work, pycolmap):
    db = os.path.join(work, "database.db")
    if os.path.exists(db):
        os.remove(db)
    pycolmap.extract_features(db, image_dir, names, pycolmap.CameraMode.SINGLE,
                              device=pycolmap.Device.cpu)
    pycolmap.match_exhaustive(db, device=pycolmap.Device.cpu)
    return db


def run_learned(kind, image_dir, names, metas, pairs, work, args, pycolmap):
    db = os.path.join(work, "database.db")
    matcher = matchers.LearnedMatcher(kind, args.device, max_side=args.match_side)
    imgs = [cv2.imread(os.path.join(image_dir, n)) for n in names]
    bank, matches = sfm.match_pairs(imgs, metas, pairs, matcher, grid=args.grid)
    del imgs
    sfm.write_database(db, image_dir, names, bank, matches, pycolmap)
    pairs_txt = os.path.join(work, "pairs.txt")
    sfm.write_pairs(pairs_txt, names, pairs)
    pycolmap.verify_matches(db, pairs_txt)
    return db


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", default="results_sfm")
    ap.add_argument("--methods", default="sift,loftr")
    ap.add_argument("--pair-dist", type=float, default=30, help="GPS distance (m) for pairing")
    ap.add_argument("--match-side", type=int, default=1024, help="learned matcher resolution")
    ap.add_argument("--grid", type=float, default=2.0, help="keypoint merge grid (full-res px)")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    import pycolmap

    image_dir = os.path.abspath(args.images)
    names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(image_dir, "*"))
                   if p.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff")))
    metas = [dji_meta.read_dji_meta(os.path.join(image_dir, n)) for n in names]
    pairs = sfm.gps_pairs(metas, args.pair_dist)
    print(f"{len(names)} images, {len(pairs)} GPS-neighbour pairs (<= {args.pair_dist} m)")

    rows = []
    for method in [m.strip() for m in args.methods.split(",")]:
        print(f"\n=== {method} ===")
        work = os.path.join(args.out, method)
        os.makedirs(work, exist_ok=True)
        t0 = time.perf_counter()
        if method == "sift":
            db = run_sift(image_dir, names, work, pycolmap)
        else:
            db = run_learned(method, image_dir, names, metas, pairs, work, args, pycolmap)
        t_match = time.perf_counter() - t0
        recs = reconstruct(db, image_dir, os.path.join(work, "sparse"), pycolmap)
        stats = [sfm.summarize(r, names, metas) for r in recs]
        dbh = pycolmap.Database.open(db)
        row = {"method": method, "images": len(names), "models": len(recs),
               "largest_model": stats[0]["registered"] if stats else 0,
               "verified_pairs": dbh.num_verified_image_pairs(),
               "inlier_matches": dbh.num_inlier_matches(),
               **{k: v for k, v in (stats[0] if stats else {}).items() if k != "registered_names"},
               "match_s": round(t_match, 1), "total_s": round(time.perf_counter() - t0, 1)}
        dbh.close()
        rows.append(row)
        with open(os.path.join(work, "summary.json"), "w") as f:
            json.dump({"row": row, "models": stats}, f, indent=2)
        print(json.dumps(row, indent=2))

    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(args.out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"\n{'':<10}" + "".join(f"{k:>15}" for k in keys[1:]))
    for r in rows:
        print(f"{r['method']:<10}" + "".join(f"{str(r.get(k, '')):>15}" for k in keys[1:]))


if __name__ == "__main__":
    main()
