"""Readers for OpenMVS outputs."""
import numpy as np


def read_openmvs_ply(path):
    """xyz (float64 Nx3) and rgb (uint8 Nx3) from an OpenMVS dense PLY.

    OpenMVS writes binary PLY with per-vertex view lists of varying length, which generic
    PLY readers choke on, so the records are walked one by one.
    """
    with open(path, "rb") as f:
        data = f.read()
    hdr_end = data.index(b"end_header\n") + len(b"end_header\n")
    n = int(data[:hdr_end].split(b"element vertex ")[1].split()[0])
    buf = np.frombuffer(data, np.uint8, offset=hdr_end)
    xyz, rgb = np.empty((n, 3), np.float32), np.empty((n, 3), np.uint8)
    off = 0
    for k in range(n):  # 12 B xyz, 3 B rgb, 12 B normal, then two length-prefixed lists
        xyz[k] = buf[off:off + 12].view(np.float32)
        rgb[k] = buf[off + 12:off + 15]
        off += 27
        off += 1 + 4 * int(buf[off])
        off += 1 + 4 * int(buf[off])
    if off != len(buf):
        raise ValueError(f"PLY parse ended at byte {off} of {len(buf)}")
    return xyz.astype(np.float64), rgb
