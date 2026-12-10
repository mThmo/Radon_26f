"""3D views of the 3D kernel reconstructions (bd blkMgc-8eq): a small numpy ray-caster, no 3D library needed.

Input: the NV³ volumes written by experiments/kr3d_volume.jl (output/kr3d/volume<NV>_<level>_<method>.f32).
Output (output/kr3d/figures/):
  kr3d_cutaway_<level>.png   the head as a solid with the octant facing the camera removed: the outer surface is shaded,
                             the three cut faces show the slice values (grey 0-0.45, as in kr3d_slices). Rows: two views;
                             columns: truth / KR / KR-PG.
  kr3d_inside_<level>.png    see-through head (translucent outer surface) with the interior structures as opaque surfaces:
                             ventricles (f < 0.1, blue) and dense blobs (f > 0.25, orange), each the same threshold for all.
  kr3d_<level>.html          interactive version (plotly): rotate / zoom, slider-free isosurfaces with caps, one tab per method.
Every rendered image is also saved on its own in figures/panels/<figure>/ with scales.csv (figure rule).
Run from yun_RKHS:  python experiments/kr3d_render.py [level] [NV]
"""
import os, sys
import numpy as np
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LEVEL = sys.argv[1] if len(sys.argv) > 1 else "lodopab_s0"
NV = int(sys.argv[2]) if len(sys.argv) > 2 else 128
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "output", "kr3d"); FIG = os.path.join(OUT, "figures")
METHODS = ["truth", "KR", "KR-PG"]
GREY = (0.0, 0.45)                       # slice window, as in kr3d_slices
HEAD_THR, VENT_THR, BLOB_THR = 0.1, 0.1, 0.25
VIEWS = [(-50.0, 28.0), (140.0, 35.0)]   # (azimuth, elevation) in degrees; z is up, the face points to -y
IMG = 520                                # rendered image size in pixels


def load(m):
    v = np.fromfile(os.path.join(OUT, f"volume{NV}_{LEVEL}_{m}.f32"), dtype=np.float32)
    return v.reshape((NV, NV, NV), order="F").astype(np.float64)       # [ix, iy, iz], as in Julia


def head_field(V):
    """Smoothed indicator of the head: {f > HEAD_THR}, largest component, holes filled. Its 0.5 level is the outer surface."""
    lab, k = ndi.label(V > HEAD_THR)
    big = lab == (1 + np.argmax(ndi.sum(np.ones_like(V), lab, range(1, k + 1))))
    return ndi.gaussian_filter(ndi.binary_fill_holes(big).astype(np.float64), 1.6)


def interior(H, depth=0.12):
    """Points of the head at least `depth` inside the outer surface (excludes the skull and its blur)."""
    dist = ndi.distance_transform_edt(H > 0.5) * (2.0 / NV)
    return dist > depth


def sample(F, P, order=1, cval=0.0):
    """Trilinear interpolation of the grid field F at points P (..., 3) in [-1, 1]³."""
    idx = ((P + 1.0) * NV - 1.0) / 2.0
    return ndi.map_coordinates(F, np.moveaxis(idx, -1, 0).reshape(3, -1), order=order, cval=cval, mode="constant").reshape(P.shape[:-1])


def grad(F, P):
    G = np.stack(np.gradient(F), axis=-1)
    return np.stack([sample(G[..., i], P) for i in range(3)], axis=-1)


class Camera:
    """Orthographic camera on the unit sphere looking at the origin."""
    def __init__(self, az, el):
        a, e = np.deg2rad(az), np.deg2rad(el)
        self.e = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])   # towards the camera
        self.d = -self.e
        self.r = np.cross(self.d, [0, 0, 1.0]); self.r /= np.linalg.norm(self.r)
        self.u = np.cross(self.r, self.d)
        self.light = self.e + 0.5 * self.u - 0.3 * self.r; self.light /= np.linalg.norm(self.light)

    def rays(self, half=1.05):
        n, steps = IMG, 2 * NV + 40
        s = np.linspace(half, -half, n)
        X, Y = np.meshgrid(-s, s)                                         # image rows top to bottom
        t = np.linspace(0.0, 2.3, steps)
        P0 = X[..., None] * self.r + Y[..., None] * self.u + 1.15 * self.e       # (n, n, 3)
        return P0, t

    def cut(self, P):
        """The octant facing the camera (top half, camera side in x and y)."""
        sx, sy = np.sign(self.e[0]), np.sign(self.e[1])
        return (P[..., 0] * sx > 0) & (P[..., 1] * sy > 0) & (P[..., 2] > 0)


def shade(N, cam, base):
    lam = np.clip(np.sum(N * cam.light, axis=-1), 0, 1)
    h = cam.light + cam.e; h /= np.linalg.norm(h)
    spec = np.clip(np.sum(N * h, axis=-1), 0, 1) ** 30
    return np.clip(base * (0.28 + 0.72 * lam[..., None]) + 0.25 * spec[..., None], 0, 1)


def first_hit(cam, inside, chunk=40):
    """For each pixel: depth index of the first sample where inside(P) is True (or -1), plus the sample points and the previous point."""
    P0, t = cam.rays()
    n = P0.shape[0]; hit = np.full((n, n, 3), np.nan); prev = np.full((n, n, 3), np.nan)
    for i in range(0, n, chunk):
        P = P0[i:i + chunk, :, None, :] + t[None, None, :, None] * cam.d       # (rows, n, steps, 3)
        ins = inside(P)
        k = np.argmax(ins, axis=-1); ok = ins.any(axis=-1)
        rr, cc = np.nonzero(ok); kk = k[ok]
        hit[i + rr, cc] = P[rr, cc, kk]; prev[i + rr, cc] = P[rr, cc, np.maximum(kk - 1, 0)]
    return hit, prev


def render_cutaway(V, H, cam):
    hit, prev = first_hit(cam, lambda P: (sample(H, P) > 0.5) & ~cam.cut(P))
    img = np.ones(hit.shape)                                              # white background
    ok = ~np.isnan(hit[..., 0]); P = hit[ok]
    on_cut = sample(H, prev[ok]) > 0.5                                    # entered the solid from the removed octant
    # outer surface: shaded ivory, normal = -grad H
    N = -grad(H, P); N /= np.linalg.norm(N, axis=-1, keepdims=True) + 1e-12
    col = shade(N, cam, np.array([0.93, 0.89, 0.80]))
    # cut faces: slice values in grey, lightly shaded so the three planes read as planes
    g = np.clip((sample(V, P) - GREY[0]) / (GREY[1] - GREY[0]), 0, 1)
    face_n = np.zeros_like(P)                                              # the cut plane just crossed: x, y or z = 0
    face_n[np.arange(len(P)), np.argmin(np.abs(P) / (np.abs(cam.d) + 1e-9), axis=-1)] = 1.0
    face_n *= np.sign(cam.e)
    lam = 0.80 + 0.20 * np.clip(np.sum(face_n * cam.light, axis=-1), 0, 1)
    col[on_cut] = (g[on_cut] * lam[on_cut])[:, None] * np.ones(3)
    img[ok] = col
    return img


def render_inside(V, H, inner, cam):
    """Translucent outer surface over opaque ventricle and blob surfaces (depth-sorted first hits)."""
    img = np.ones((IMG, IMG, 3))
    layers = []
    for _, F, colour, _ in surface_fields(V, H, inner)[1:]:
        base = np.array([int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)])
        hit, _ = first_hit(cam, lambda P, F=F: sample(F, P) > 0.5)
        ok = ~np.isnan(hit[..., 0]); col = np.zeros((IMG, IMG, 3)); dep = np.full((IMG, IMG), np.inf)
        N = -grad(F, hit[ok]); N /= np.linalg.norm(N, axis=-1, keepdims=True) + 1e-12
        col[ok] = shade(N, cam, base); dep[ok] = hit[ok] @ cam.d
        layers.append((col, dep, ok))
    # opaque interior: nearest of the two surfaces
    (c1, d1, o1), (c2, d2, o2) = layers
    use2 = o2 & (~o1 | (d2 < d1)); interior_col = np.where(use2[..., None], c2, c1); any_in = o1 | o2
    img[any_in] = interior_col[any_in]
    # translucent head on top
    hit, _ = first_hit(cam, lambda P: sample(H, P) > 0.5)
    ok = ~np.isnan(hit[..., 0])
    N = -grad(H, hit[ok]); N /= np.linalg.norm(N, axis=-1, keepdims=True) + 1e-12
    skin = shade(N, cam, np.array([0.80, 0.80, 0.80]))
    rim = 1 - np.abs(np.sum(N * cam.e, axis=-1))                          # more opaque at grazing angles (silhouette)
    a = (0.12 + 0.55 * rim ** 2)[:, None]
    img[ok] = (1 - a) * img[ok] + a * skin
    return img


def save_panel(pdir, name, img, scales, note):
    os.makedirs(pdir, exist_ok=True)
    plt.imsave(os.path.join(pdir, f"{name}.png"), np.clip(img, 0, 1))
    scales.append(f"{name},{note}")


def figure(kind, imgs, title):
    fig, axs = plt.subplots(len(VIEWS), len(METHODS), figsize=(3.2 * len(METHODS), 3.2 * len(VIEWS) + 0.5))
    for (vi, mi), img in imgs.items():
        ax = axs[vi, mi]; ax.imshow(img); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_visible(False)
        if vi == 0: ax.set_title(METHODS[mi], fontsize=11)
        if mi == 0: ax.set_ylabel("az %.0f°, el %.0f°" % VIEWS[vi], fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"kr3d_{kind}_{LEVEL}.png"), dpi=150); plt.close(fig)


def surface_fields(V, H, inner):
    """The three surfaces of the 'inside' view, as smoothed indicators (each surface is the 0.5 level)."""
    return [("outer surface", H, "#c8c8c8", 0.15),
            ("ventricles", ndi.gaussian_filter(((V < VENT_THR) & inner).astype(np.float64), 1.6), "#3373d9", 1.0),
            ("dense regions", ndi.gaussian_filter(((V > BLOB_THR) & inner).astype(np.float64), 1.6), "#ed852e", 1.0)]


def interactive(vols, heads, inner):
    """Plotly HTML with the 'inside' surfaces as triangle meshes (marching cubes): drag to rotate, scroll to zoom."""
    import plotly.graph_objects as go
    from skimage.measure import marching_cubes
    fig = go.Figure(); owner = []
    for i, m in enumerate(METHODS):
        for name, F, colour, alpha in surface_fields(vols[m], heads[m], inner):
            vtx, tri, _, _ = marching_cubes(F, 0.5, step_size=2)
            p = (-1 + (2 * vtx + 1) / NV).astype(np.float32)
            fig.add_trace(go.Mesh3d(x=p[:, 0], y=p[:, 1], z=p[:, 2], i=tri[:, 0], j=tri[:, 1], k=tri[:, 2], color=colour,
                                    opacity=alpha, name=f"{m}: {name}", visible=(i == 0), flatshading=False,
                                    lighting=dict(ambient=0.35, diffuse=0.8, specular=0.3, roughness=0.5), hoverinfo="name"))
            owner.append(i)
    fig.update_layout(title=dict(text=f"3D kernel reconstruction ({LEVEL}): ventricles f < {VENT_THR} (blue), dense regions f > {BLOB_THR}"
                                      " (orange). Drag to rotate, scroll to zoom.", y=0.98, yanchor="top"),
                      updatemenus=[dict(type="buttons", direction="right", x=0.5, y=1.0, xanchor="center", yanchor="bottom",
                                        buttons=[dict(label=m, method="update", args=[{"visible": [o == i for o in owner]}])
                                                 for i, m in enumerate(METHODS)])],
                      scene=dict(aspectmode="cube", xaxis=dict(range=[-1, 1]), yaxis=dict(range=[-1, 1]), zaxis=dict(range=[-1, 1])),
                      margin=dict(l=0, r=0, t=100, b=0), showlegend=True)
    fig.write_html(os.path.join(FIG, f"kr3d_{LEVEL}.html"), include_plotlyjs=True)


if __name__ == "__main__":
    vols = {m: load(m) for m in METHODS}
    heads = {m: head_field(vols[m]) for m in METHODS}
    inner = interior(heads["truth"])          # same interior region for all three, from the truth's outer surface
    cams = [Camera(*v) for v in VIEWS]
    for kind, fn, title, note in [
        ("cutaway", lambda m, c: render_cutaway(vols[m], heads[m], c),
         f"Cut-away views, {LEVEL}: outer surface f = {HEAD_THR}; cut faces show f (grey {GREY[0]}-{GREY[1]}, truth range 0-1)",
         f"rgb render; cut faces grey {GREY[0]}-{GREY[1]}"),
        ("inside", lambda m, c: render_inside(vols[m], heads[m], inner, c),
         f"Inside the head, {LEVEL}: ventricles f < {VENT_THR} (blue), dense regions f > {BLOB_THR} (orange), translucent outer surface",
         f"rgb render; blue f<{VENT_THR}; orange f>{BLOB_THR}")]:
        pdir = os.path.join(FIG, "panels", f"kr3d_{kind}_{LEVEL}"); scales = ["panel,colormap,lo,hi"]
        imgs = {}
        for vi, cam in enumerate(cams):
            for mi, m in enumerate(METHODS):
                imgs[(vi, mi)] = fn(m, cam)
                save_panel(pdir, f"{m}_view{vi + 1}", imgs[(vi, mi)], scales, note.replace(";", " |") + ",,")
                print(kind, m, "view", vi + 1, flush=True)
        with open(os.path.join(pdir, "scales.csv"), "w") as fh:
            fh.writelines(s + "\n" for s in scales)
        figure(kind, imgs, title)
    interactive(vols, heads, inner)
    print("DONE")
