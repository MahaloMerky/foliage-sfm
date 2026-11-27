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
import functools
import glob
import json
import os
import pickle
import time

import cv2
import numpy as np

from foliage import dji_meta, matchers, sfm


def mapper_options(pycolmap, gps_prior_std):
    opts = pycolmap.IncrementalPipelineOptions()
    opts.multiple_models = True  # report fragmentation instead of hiding it
    opts.use_prior_position = gps_prior_std > 0
    return opts


def set_prior_std(db_path, std, pycolmap):
    """Give the EXIF GPS pose priors a covariance; COLMAP imports them with NaN (ignored)."""
    db = pycolmap.Database.open(db_path)
    for p in db.read_all_pose_priors():
        p.position_covariance = np.eye(3) * std ** 2
        db.update_pose_prior(p)
    db.close()


def reconstruct(db, image_dir, out, args, pycolmap):
    os.makedirs(out, exist_ok=True)
    if args.gps_prior_std > 0:
        set_prior_std(db, args.gps_prior_std, pycolmap)
    recs = pycolmap.incremental_mapping(db, image_dir, out,
                                        mapper_options(pycolmap, args.gps_prior_std))
    return sorted(recs.values(), key=lambda r: -r.num_reg_images())


def run_sift(image_dir, names, pairs, work, args, pycolmap):
    db = os.path.join(work, "database.db")
    if os.path.exists(db):
        os.remove(db)
    ext = pycolmap.FeatureExtractionOptions()
    ext.num_threads = args.sift_threads  # CPU SIFT on 12 MP images needs GBs per thread
    pycolmap.extract_features(db, image_dir, names, pycolmap.CameraMode.SINGLE,
                              extraction_options=ext, device=pycolmap.Device.cpu)
    if args.sift_pairs == "exhaustive":
        pycolmap.match_exhaustive(db, device=pycolmap.Device.cpu)
    else:  # same GPS-neighbour pairs as the learned matchers
        pairs_txt = os.path.join(work, "pairs.txt")
        sfm.write_pairs(pairs_txt, names, pairs)
        popts = pycolmap.ImportedPairingOptions()
        popts.match_list_path = pairs_txt
        pycolmap.match_image_pairs(db, pairing_options=popts, device=pycolmap.Device.cpu)
    return db


class LazyImages:
    """Index -> full-res BGR image, loaded on demand with a small LRU cache.

    Holding a whole flight in memory (600 x 36 MB) would not fit in RAM.
    """

    def __init__(self, image_dir, names, keep=160):
        self.paths = [os.path.join(image_dir, n) for n in names]
        self.get = functools.lru_cache(maxsize=keep)(lambda k: cv2.imread(self.paths[k]))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, k):
        return self.get(k)


def load_match_cache(path):
    """{(name_a, name_b): (pts_a, pts_b)}; also reads the older index-keyed format."""
    if not os.path.exists(path):
        return {}
    with open(path, "rb") as f:
        c = pickle.load(f)
    if "by_name" in c:
        return c["by_name"]
    old_names = c["key"][0]
    return {(old_names[i], old_names[j]): v for (i, j), v in c["raw"].items()}


def save_match_cache(path, by_name):
    with open(path + ".tmp", "wb") as f:
        pickle.dump({"by_name": by_name}, f)
    os.replace(path + ".tmp", path)  # never leave a half-written cache behind


def run_learned(kind, image_dir, names, metas, pairs, work, args, pycolmap):
    db = os.path.join(work, "database.db")
    cache = os.path.join(work, f"raw_matches_{args.match_side}.pkl")
    by_name = load_match_cache(cache)
    todo = [(i, j) for i, j in pairs if (names[i], names[j]) not in by_name]
    print(f"  {len(pairs) - len(todo)} pairs cached, {len(todo)} to match")
    if todo:
        matcher = matchers.LearnedMatcher(kind, args.device, max_side=args.match_side)

        def checkpoint(raw):  # matching takes hours on CPU; keep progress across crashes
            by_name.update({(names[i], names[j]): v for (i, j), v in raw.items()})
            save_match_cache(cache, by_name)

        sfm.match_pairs_raw(LazyImages(image_dir, names), metas, todo, matcher,
                            checkpoint=checkpoint, checkpoint_every=100)
        del matcher
    raw = {(i, j): by_name[(names[i], names[j])] for i, j in pairs}
    bank, matches = sfm.build_bank(raw, len(names), args.grid)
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
    ap.add_argument("--gps-prior-std", type=float, default=0,
                    help="constrain bundle adjustment to EXIF GPS with this std (m); 0 = off.\n"
                         "Removes the 'doming' of nadir-only strips, but then gps_rmse_m is no\n"
                         "longer an independent accuracy check")
    ap.add_argument("--sift-pairs", choices=["exhaustive", "gps"], default="exhaustive",
                    help="SIFT matching: all pairs (best case, O(n^2)) or the GPS pairs")
    ap.add_argument("--sift-threads", type=int, default=4,
                    help="COLMAP SIFT extraction threads (-1 = all; may exhaust RAM)")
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
            db = run_sift(image_dir, names, pairs, work, args, pycolmap)
        else:
            db = run_learned(method, image_dir, names, metas, pairs, work, args, pycolmap)
        t_match = time.perf_counter() - t0
        recs = reconstruct(db, image_dir, os.path.join(work, "sparse"), args, pycolmap)
        stats = [sfm.summarize(r, names, metas) for r in recs]
        dbh = pycolmap.Database.open(db)
        row = {"method": method, "gps_prior_std": args.gps_prior_std, "images": len(names), "models": len(recs),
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
