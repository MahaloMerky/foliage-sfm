"""One HTML viewer that steps through every stage of the reconstruction.

usage: python make_stages_viewer.py --sparse results_full/loftr/sparse/0 \
           --dense results_full/mvs/scene_dense.ply --mesh results_full/mvs/web/web.obj \
           --ortho results_full/ortho/orthophoto.jpg --out results_full/viewer_stages.html

Stages: cameras, sparse points, dense cloud, bare surface, textured surface, flat map.
Only --sparse is required; stages whose inputs are missing are greyed out. All data is
embedded, so the page opens from disk. Open with #dense (or any stage key) to start there.
"""
import argparse
import base64
import json
import os

import numpy as np
import pycolmap

from foliage.mvs_io import read_openmvs_ply

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
ap.add_argument("--sparse", required=True, help="COLMAP model folder")
ap.add_argument("--dense", help="OpenMVS dense PLY")
ap.add_argument("--mesh", help="decimated mesh (.obj/.ply), e.g. run_mvs.sh's web/web.obj")
ap.add_argument("--ortho", help="orthophoto.jpg from make_ortho.py (needs its _frame.json)")
ap.add_argument("--max-dense", type=int, default=1_500_000, help="subsample the dense cloud")
ap.add_argument("--out", required=True)
args = ap.parse_args()

b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def trim(P, *rest, q=0.5):
    """Drop far outliers so they don't wreck the initial zoom."""
    lo, hi = np.percentile(P, q, axis=0), np.percentile(P, 100 - q, axis=0)
    pad = (hi - lo) * 0.1
    keep = np.all((P >= lo - pad) & (P <= hi + pad), axis=1)
    return (P[keep],) + tuple(r[keep] for r in rest)


r = pycolmap.Reconstruction(args.sparse)
cams = np.array([im.projection_center() for im in r.images.values() if im.has_pose])
centre = np.array([*cams[:, :2].mean(0), cams[:, 2].mean() - 60])  # ~ground under the flight
data, info = {"cams": b64((cams - centre).astype(np.float32))}, {"cams": len(cams)}

sp = np.array([p.xyz for p in r.points3D.values()])
sc = np.array([p.color for p in r.points3D.values()], np.uint8)
sp, sc = trim(sp, sc)
data.update(sparse_pos=b64((sp - centre).astype(np.float32)), sparse_col=b64(sc))
info["sparse"] = len(sp)

if args.dense:
    dp, dc = read_openmvs_ply(args.dense)
    dp, dc = trim(dp, dc, q=0.2)
    info["dense_total"] = len(dp)
    if len(dp) > args.max_dense:
        sel = np.random.default_rng(0).choice(len(dp), args.max_dense, replace=False)
        dp, dc = dp[sel], dc[sel]
    data.update(dense_pos=b64((dp - centre).astype(np.float32)), dense_col=b64(dc))
    info["dense"] = len(dp)

img_b64 = ""
if args.mesh:
    import trimesh
    m = trimesh.load(args.mesh, force="mesh", process=False)
    m.merge_vertices(merge_tex=True, merge_norm=True)  # drop OBJ seam duplicates; UVs are recomputed
    V, F = np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.uint32)
    data.update(mesh_pos=b64((V - centre).astype(np.float32)), mesh_idx=b64(F))
    info["faces"] = len(F)
    if args.ortho:
        fr = json.load(open(os.path.splitext(args.ortho)[0] + "_frame.json"))
        uv = np.stack([(V[:, 0] - fr["x0"]) / (fr["width"] * fr["gsd"]),
                       (fr["y1"] - V[:, 1]) / (fr["height"] * fr["gsd"])], 1)
        data["mesh_uv"] = b64(uv.astype(np.float32))
        img_b64 = base64.b64encode(open(args.ortho, "rb").read()).decode()

html = r"""<!doctype html><html><head><meta charset="utf-8"><title>Reconstruction stages</title>
<style>
body{margin:0;background:#16201b;color:#dde5df;font:14px system-ui,sans-serif;overflow:hidden}
#panel{position:absolute;top:10px;left:10px;width:330px;background:#0c120fdd;padding:12px 14px;border-radius:8px}
#panel h1{font-size:16px;margin:0 0 8px;color:#fff}
.stage{display:block;width:100%;text-align:left;margin:3px 0;padding:7px 10px;border:1px solid #2f4238;
  border-radius:6px;background:#1b2822;color:#dde5df;font:inherit;cursor:pointer}
.stage:hover{background:#24362d}.stage.on{background:#e8a33d;color:#13201a;border-color:#e8a33d;font-weight:600}
.stage:disabled{opacity:.35;cursor:default}
#desc{margin:10px 0 8px;line-height:1.4;min-height:40px}#stat{color:#9fb3a7;font-size:12px}
.row{margin-top:8px;display:flex;align-items:center;gap:8px;font-size:13px}.row input[type=range]{flex:1}
#nav{margin-top:8px;display:flex;gap:6px}#nav button{flex:1;padding:5px;background:#1b2822;color:#dde5df;
  border:1px solid #2f4238;border-radius:6px;cursor:pointer}
#help{position:absolute;bottom:10px;left:10px;color:#9fb3a7;font-size:12px}
#load{position:absolute;inset:0;display:grid;place-items:center;font-size:17px;background:#16201b}
</style></head><body>
<div id="load">loading…</div>
<div id="panel"><h1>Reconstruction stages</h1><div id="stages"></div>
<div id="desc"></div><div id="stat"></div>
<div class="row"><label><input id="cv" type="checkbox"> show cameras</label></div>
<div class="row">point size <input id="ps" type="range" min="0.3" max="4" step="0.1" value="1"></div>
<div class="row">height &times; <input id="ex" type="range" min="1" max="4" step="0.5" value="1"></div>
<div id="nav"><button id="top">top view</button><button id="obl">oblique</button></div></div>
<div id="help">drag = rotate &middot; right-drag = pan &middot; wheel = zoom &middot; keys 1&ndash;6 = stages, &larr; &rarr; = step</div>
<script type="importmap">{"imports":{"three":"https://unpkg.com/three@0.160.0/build/three.module.js",
"three/addons/":"https://unpkg.com/three@0.160.0/examples/jsm/"}}</script>
<script type="module">
import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
const load = document.getElementById('load');
const fail = m => { load.style.display = 'grid'; load.textContent = 'error: ' + m; };
addEventListener('error', e => fail(e.message)); addEventListener('unhandledrejection', e => fail(e.reason));
const D = %(data)s, INFO = %(info)s, IMG = "%(img)s";
// native base64 decoding via a data: URL (a per-character JS loop is far too slow at this size)
const dec = s => fetch('data:application/octet-stream;base64,' + s).then(r => r.arrayBuffer());
const keys = Object.keys(D), buf = {};
await Promise.all(keys.map(async k => { buf[k] = await dec(D[k]); }));

const scene = new THREE.Scene(); scene.background = new THREE.Color(0x16201b);
const cam = new THREE.PerspectiveCamera(45, innerWidth / innerHeight, 0.5, 5000); cam.up.set(0, 0, 1);
const ren = new THREE.WebGLRenderer({antialias: true}); ren.setSize(innerWidth, innerHeight);
ren.setPixelRatio(devicePixelRatio); ren.outputColorSpace = THREE.SRGBColorSpace;
document.body.appendChild(ren.domElement);
const ctl = new OrbitControls(cam, ren.domElement);
scene.add(new THREE.HemisphereLight(0xffffff, 0x445544, 1.6));
const sun = new THREE.DirectionalLight(0xffffff, 2.2); sun.position.set(-0.4, -0.6, 1); scene.add(sun);
const world = new THREE.Group(); scene.add(world);

function points(pos, col, size) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(pos), 3));
  if (col) g.setAttribute('color', new THREE.BufferAttribute(new Uint8Array(col), 3, true));
  const m = new THREE.PointsMaterial({size, vertexColors: !!col, color: col ? 0xffffff : 0xff4433});
  m.userData.base = size;
  const p = new THREE.Points(g, m); p.visible = false; world.add(p); return p;
}
const L = {};
L.cams = points(buf.cams, null, 2.5);
L.sparse = points(buf.sparse_pos, buf.sparse_col, 0.35);
if (buf.dense_pos) L.dense = points(buf.dense_pos, buf.dense_col, 0.12);
if (buf.mesh_pos) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(buf.mesh_pos), 3));
  g.setIndex(new THREE.BufferAttribute(new Uint32Array(buf.mesh_idx), 1));
  g.computeVertexNormals();
  L.mesh = new THREE.Mesh(g, new THREE.MeshStandardMaterial({color: 0xc9cdbf, roughness: 0.9, side: THREE.DoubleSide}));
  L.mesh.visible = false; world.add(L.mesh);
  if (buf.mesh_uv && IMG) {
    g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(buf.mesh_uv), 2));
    load.textContent = 'loading orthophoto texture…';
    const img = new Image(); img.src = 'data:image/jpeg;base64,' + IMG; await img.decode();
    const max = ren.capabilities.maxTextureSize; let src = img;
    if (Math.max(img.width, img.height) > max) {  // shrink to what this GPU can hold
      const s = max / Math.max(img.width, img.height), c = document.createElement('canvas');
      c.width = Math.floor(img.width * s); c.height = Math.floor(img.height * s);
      c.getContext('2d').drawImage(img, 0, 0, c.width, c.height); src = c;
    }
    const tex = new THREE.Texture(src); tex.colorSpace = THREE.SRGBColorSpace; tex.flipY = false;
    tex.anisotropy = ren.capabilities.getMaxAnisotropy(); tex.needsUpdate = true;
    L.tex = new THREE.Mesh(g, new THREE.MeshBasicMaterial({map: tex, side: THREE.DoubleSide}));
    L.tex.visible = false; world.add(L.tex);
  }
}
const fmt = n => n >= 1e6 ? (n / 1e6).toFixed(1) + ' million' : n.toLocaleString();
const STAGES = [
  {key: 'cams', layer: 'cams', name: 'Cameras',
   desc: 'Where the drone was for each photo, worked out from matching the photos and their GPS.',
   stat: () => `${INFO.cams} photos`},
  {key: 'sparse', layer: 'sparse', name: 'Sparse points',
   desc: 'Spots matched between photos, triangulated into 3D. The first rough sketch (COLMAP).',
   stat: () => `${fmt(INFO.sparse)} points`},
  {key: 'dense', layer: 'dense', name: 'Dense cloud',
   desc: 'The depth of every pixel in every photo, merged into one cloud (OpenMVS).',
   stat: () => INFO.dense ? `${fmt(INFO.dense_total)} points` + (INFO.dense < INFO.dense_total ? ` (showing ${fmt(INFO.dense)})` : '') : ''},
  {key: 'mesh', layer: 'mesh', name: 'Surface',
   desc: 'A continuous surface stretched over the dense points, shown without colour.',
   stat: () => INFO.faces ? `${fmt(INFO.faces)} triangles` : ''},
  {key: 'textured', layer: 'tex', name: 'Textured surface',
   desc: 'The orthophoto draped over the surface. Tops look right; steep sides stretch.',
   stat: () => INFO.faces ? `${fmt(INFO.faces)} triangles + orthophoto` : ''},
  {key: 'map', layer: 'tex', flat: true, name: 'Map (orthophoto)',
   desc: 'The orthophoto laid flat: every pixel seen from straight above, like a map.',
   stat: () => 'flattened view'},
];
const box = document.getElementById('stages'); let cur = -1;
STAGES.forEach((s, i) => {
  const b = document.createElement('button'); b.className = 'stage'; b.textContent = `${i + 1} · ${s.name}`;
  b.disabled = !L[s.layer]; b.onclick = () => show(i); box.appendChild(b); s.btn = b;
});
function applyScale() { world.scale.z = STAGES[cur].flat ? 0.002 : +ex.value; }
function show(i) {
  if (!L[STAGES[i].layer]) return;
  cur = i; const s = STAGES[i];
  for (const k in L) L[k].visible = k === s.layer || (k === 'cams' && cv.checked);
  STAGES.forEach((t, j) => t.btn.classList.toggle('on', j === i));
  desc.textContent = s.desc; stat.textContent = s.stat();
  applyScale(); history.replaceState(null, '', '#' + s.key);
  if (s.flat) topView();
}
const step = d => { for (let j = cur + d; j >= 0 && j < STAGES.length; j += d) if (L[STAGES[j].layer]) return show(j); };
cv.onchange = () => show(cur);
ps.oninput = () => { for (const k of ['cams', 'sparse', 'dense']) if (L[k]) L[k].material.size = L[k].material.userData.base * ps.value; };
ex.oninput = applyScale;
addEventListener('keydown', e => {
  if (e.key >= '1' && e.key <= '6') show(+e.key - 1);
  if (e.key === 'ArrowRight') step(1); if (e.key === 'ArrowLeft') step(-1);
});

const bb = new THREE.Box3().setFromObject(L.dense || L.sparse), sz = bb.getSize(new THREE.Vector3());
const R = Math.max(sz.x, sz.y) / 2; ctl.target.copy(bb.getCenter(new THREE.Vector3()));
function topView() { const t = ctl.target; cam.position.set(t.x, t.y - 0.01, t.z + R * 2.2); ctl.update(); }
function oblique() { const t = ctl.target; cam.position.set(t.x + R * 0.5, t.y - R * 0.8, t.z + R * 0.55); ctl.update(); }
document.getElementById('top').onclick = topView; obl.onclick = oblique;
addEventListener('resize', () => { cam.aspect = innerWidth / innerHeight; cam.updateProjectionMatrix();
  ren.setSize(innerWidth, innerHeight); });
oblique();
const want = STAGES.findIndex(s => '#' + s.key === location.hash);
show(want >= 0 && L[STAGES[want].layer] ? want : STAGES.findLastIndex(s => L[s.layer] && !s.flat));
load.remove();
(function loop() { requestAnimationFrame(loop); ren.render(scene, cam); })();
</script></body></html>"""
html = html.replace("%(data)s", json.dumps(data)).replace("%(info)s", json.dumps(info)).replace("%(img)s", img_b64)
with open(args.out, "w", encoding="utf-8") as f:
    f.write(html)
print(f"wrote {args.out} ({len(html) / 1e6:.1f} MB): " + ", ".join(f"{k} {v:,}" for k, v in info.items()))
