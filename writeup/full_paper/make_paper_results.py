"""Tables, numbers and figures of the paper (full_paper/MAIN_DRAFT.tex) from the study's raw results. Rerun after more of the study
has finished, then recompile the paper; nothing else needs editing.

    python make_paper_results.py            (from writeup/full_paper; system Python with numpy, pandas, matplotlib, Pillow)

Reads   ../../yun_RKHS/output/krpg_study_lowres/   (2048 rays, several noise draws)   and   ../../yun_RKHS/output/krpg_study/
        (8192 rays, one draw): results.csv and recon/<sample>/*.npy, written by yun_RKHS/experiments/krpg_study.jl.
Writes  generated/*.tex (tables and \\newcommand numbers), figures/*.png, and every image of every figure as its own panel in
        figures/panels/<figure>/<panel>.png (one file pixel per image pixel) with scales.csv (colormap and range per panel).
Averaging: noise draws of one image x level are averaged first; means +- standard errors are then over images (each image counts
once). Paired differences compare the methods on the same data.
"""
import os, csv, datetime
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "..", "yun_RKHS", "output")
LOW, FULL = os.path.join(RUNS, "krpg_final_lowres"), os.path.join(RUNS, "krpg_final_full")
GEN, FIG = os.path.join(HERE, "generated"), os.path.join(HERE, "figures")
os.makedirs(GEN, exist_ok=True); os.makedirs(FIG, exist_ok=True)
import sys
sys.path.insert(0, os.path.join(HERE, "..", "..", "yun_RKHS", "src"))
import hvs_metrics                      # PSNR-HVS (Egiazarian et al.): the same function the study uses

LEVELS = ["lodopab_s0", "lodopab_s30", "ultra_low_s0", "ultra_low_s30"]
LEVEL_TEX = {"lodopab_s0": r"$4096$ & $0$", "lodopab_s30": r"$4096$ & $0.3$",
             "ultra_low_s0": r"$1000$ & $0$", "ultra_low_s30": r"$1000$ & $0.3$"}
IMAGE_TEX = {"chest_bench": "chest (Kaggle)", "chest_lodopab_10": "chest A (LoDoPaB)", "chest_lodopab_45": "chest B (LoDoPaB)",
             "abdomen_lodopab_100": "abdomen (LoDoPaB)", "head_ct": "head", "shepp_logan": "Shepp--Logan",
             "apple_31101_214": "apple", "cell": "cell", "amoeba": "amoebas"}
ORDER = ["chest_bench", "chest_lodopab_10", "chest_lodopab_45", "abdomen_lodopab_100", "head_ct", "shepp_logan",
         "apple_31101_214", "cell", "amoeba"]
M = ["FBP", "KR", "KR-PG"]


def load(run):
    f = os.path.join(run, "results.csv")
    if not os.path.isfile(f):
        return pd.DataFrame()
    r = pd.read_csv(f)
    if not set(M) <= set(r.method):
        return pd.DataFrame()
    w = r.pivot_table(index=["image", "level", "seed"], columns="method",
                      values=["nrmse", "nrmse_edge", "nrmse_smooth", "psnr_hvs", "uqi_hvs", "seconds", "gram_seconds"])
    w.columns = [f"{v}_{m}" for v, m in w.columns]
    w = w.dropna(subset=[f"nrmse_{m}" for m in M]).reset_index()
    if len(w):
        w["gain"] = 100 * (w["nrmse_KR"] - w["nrmse_KR-PG"]) / w["nrmse_KR"]       # % NRMSE reduction of KR-PG over KR
        w["gain_fbp"] = 100 * (w["nrmse_FBP"] - w["nrmse_KR"]) / w["nrmse_FBP"]    # % NRMSE reduction of KR over FBP
        w["win"] = w["nrmse_KR-PG"] < w["nrmse_KR"]
        par = r[r.method != "FBP"].set_index(["image", "level", "seed", "method"])["params"]
        w["params_KR"] = [par.get((a, b, c, "KR"), "") for a, b, c in zip(w.image, w.level, w.seed)]
        w["params_PG"] = [par.get((a, b, c, "KR-PG"), "") for a, b, c in zip(w.image, w.level, w.seed)]
    return w


low, full = load(LOW), load(FULL)
se = lambda x: x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
def pm(x, d=3):
    x = pd.Series(x).dropna()
    if len(x) == 0: return "--"
    return f"${x.mean():.{d}f}\\pm{se(x):.{d}f}$" if len(x) > 1 else f"${x.mean():.{d}f}$"
key = lambda s: ORDER.index(s) if s in ORDER else 99

# ------------------------------------------------------------------ numbers for the text
mac = {}
def setm(name, val): mac[name] = val
setm("dataStamp", datetime.datetime.now().strftime("%d %B %Y, %H:%M"))
done = lambda run, word: os.path.isfile(os.path.join(run, "progress.txt")) and word in open(os.path.join(run, "progress.txt"), encoding="utf-8").read()
setm("studyStatus", "The results below are final" if done(LOW, "ALL DONE") and done(FULL, "schedule finished")
     else "The study was still running when this version was compiled; it contains")
for tag, w in (("Low", low), ("Full", full)):
    setm(f"n{tag}Samples", str(len(w)))
    setm(f"n{tag}Images", str(w.image.nunique()) if len(w) else "0")
    setm(f"n{tag}Draws", str(w.seed.nunique()) if len(w) else "0")
    setm(f"n{tag}Wins", str(int(w.win.sum())) if len(w) else "0")
    if len(w):
        img = w.groupby(["image", "level"]).mean(numeric_only=True)
        setm(f"{tag}GainMean", f"{img.gain.mean():.1f}"); setm(f"{tag}GainSE", f"{se(img.gain):.1f}" if len(img) > 1 else "--")
        setm(f"{tag}GainMin", f"{w.gain.min():.1f}"); setm(f"{tag}GainMax", f"{w.gain.max():.1f}")
        dps = img["psnr_hvs_KR-PG"] - img["psnr_hvs_KR"]                       # PSNR-HVS gain of KR-PG over KR, dB (higher is better)
        setm(f"{tag}PsnrGainMean", f"{dps.mean():.2f}"); setm(f"{tag}PsnrGainSE", f"{se(dps):.2f}" if len(dps) > 1 else "--")
        setm(f"n{tag}PsnrWins", str(int((w["psnr_hvs_KR-PG"] > w.psnr_hvs_KR).sum())))
        setm(f"{tag}FbpGainMean", f"{img.gain_fbp.mean():.1f}")
        setm(f"n{tag}KrBeatsFbp", str(int((w.nrmse_KR < w.nrmse_FBP).sum())))
        setm(f"n{tag}PgBeatsFbp", str(int((w["nrmse_KR-PG"] < w.nrmse_FBP).sum())))
        tkr, tpg = w.gram_seconds_KR + w.seconds_KR, w.gram_seconds_KR + w["seconds_KR-PG"]   # the Gram matrices are shared
        setm(f"{tag}TimeKR", f"{tkr.median():.0f}"); setm(f"{tag}TimePG", f"{tpg.median():.0f}")
        setm(f"{tag}TimeRatio", f"{(tpg / tkr).median():.1f}")
        for lv in LEVELS:
            s = img.xs(lv, level="level") if lv in img.index.get_level_values("level") else None
            nm = lv.replace("_", "").replace("lodopab", "Lodo").replace("ultralow", "Ultra").replace("s0", "Pois").replace("s30", "Mix")
            setm(f"{tag}Gain{nm}", f"{s.gain.mean():.1f}" if s is not None else "--")
    else:
        for k in ("GainMean", "GainSE", "GainMin", "GainMax", "FbpGainMean", "TimeKR", "TimePG", "TimeRatio"):
            setm(f"{tag}{k}", "--")
        setm(f"n{tag}KrBeatsFbp", "0"); setm(f"n{tag}PgBeatsFbp", "0")
        setm(f"{tag}PsnrGainMean", "--"); setm(f"{tag}PsnrGainSE", "--"); setm(f"n{tag}PsnrWins", "0")
        for nm in ("LodoPois", "LodoMix", "UltraPois", "UltraMix"):
            setm(f"{tag}Gain{nm}", "--")
# paired sign test: probability of at least this many wins if each sample were a fair coin
if len(low):
    from math import comb
    img_level = low.groupby(["image", "level"]).mean(numeric_only=True)
    n, k = len(img_level), int((img_level.gain > 0).sum())
    setm("nLowUnits", str(n)); setm("nLowUnitWins", str(k))
    pv = sum(comb(n, j) for j in range(k, n + 1)) / 2 ** n
    setm("LowSignP", "<0.001" if pv < 0.001 else f"={pv:.3f}")
else:
    setm("nLowUnits", "0"); setm("nLowUnitWins", "0"); setm("LowSignP", "--")
with open(os.path.join(GEN, "numbers.tex"), "w", encoding="utf-8") as fh:
    fh.write("% generated by make_paper_results.py -- do not edit\n")
    for k, v in mac.items():
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

# ------------------------------------------------------------------ Table: low resolution, by dose level
def level_table(w, fname, note):
    T = [r"\begin{tabular}{cc c ccc ccc c c}", r"\toprule",
         r"$I_0$ & share $s$ & images & \multicolumn{3}{c}{NRMSE} & \multicolumn{3}{c}{PSNR-HVS (dB)} & gain of KR-PG & KR-PG better \\",
         r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}", r" & & & FBP$^*$ & KR & KR-PG & FBP$^*$ & KR & KR-PG & over KR (\%) & than KR \\", r"\midrule"]
    ph = lambda s_: f"{pm(s_.psnr_hvs_FBP, 2)} & {pm(s_.psnr_hvs_KR, 2)} & {pm(s_['psnr_hvs_KR-PG'], 2)}"
    if len(w):
        img = w.groupby(["image", "level"]).mean(numeric_only=True).reset_index()
        for lv in LEVELS:
            s, ws = img[img.level == lv], w[w.level == lv]
            if len(s) == 0: continue
            T.append(f"{LEVEL_TEX[lv]} & {s.image.nunique()} & {pm(s.nrmse_FBP)} & {pm(s.nrmse_KR)} & {pm(s['nrmse_KR-PG'])} & {ph(s)} & "
                     f"{pm(s.gain, 1)} & {int(ws.win.sum())}/{len(ws)} \\\\")
        T.append(r"\midrule")
        T.append(f"\\multicolumn{{2}}{{c}}{{all}} & {img.image.nunique()} & {pm(img.nrmse_FBP)} & {pm(img.nrmse_KR)} & "
                 f"{pm(img['nrmse_KR-PG'])} & {ph(img)} & {pm(img.gain, 1)} & {int(w.win.sum())}/{len(w)} \\\\")
    else:
        T.append(r"\multicolumn{11}{c}{\emph{" + note + r"}} \\")
    T += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(GEN, fname), "w", encoding="utf-8").write("% generated by make_paper_results.py\n" + "\n".join(T) + "\n")

level_table(low, "tab_low_levels.tex", "no low-resolution results yet")

# ------------------------------------------------------------------ Table: low resolution, by image
T = [r"\begin{tabular}{l c ccc c c}", r"\toprule",
     r"image & levels & \multicolumn{3}{c}{NRMSE (mean over levels)} & gain of KR-PG & KR-PG better \\", r"\cmidrule(lr){3-5}",
     r" & & FBP$^*$ & KR & KR-PG & over KR (\%) & than KR \\", r"\midrule"]
if len(low):
    img = low.groupby(["image", "level"]).mean(numeric_only=True).reset_index()
    for i in sorted(img.image.unique(), key=key):
        s, ws = img[img.image == i], low[low.image == i]
        T.append(f"{IMAGE_TEX.get(i, i)} & {len(s)} & ${s.nrmse_FBP.mean():.3f}$ & ${s.nrmse_KR.mean():.3f}$ & "
                 f"${s['nrmse_KR-PG'].mean():.3f}$ & {pm(s.gain, 1)} & {int(ws.win.sum())}/{len(ws)} \\\\")
else:
    T.append(r"\multicolumn{7}{c}{\emph{no low-resolution results yet}} \\")
T += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(GEN, "tab_low_images.tex"), "w", encoding="utf-8").write("% generated by make_paper_results.py\n" + "\n".join(T) + "\n")

# ------------------------------------------------------------------ Table: full resolution, every sample
def gam(p):  # "log2γ=8.0 log2ν=-5.0" -> "8"
    try: return f"{float(p.split()[0].split('=')[1]):.0f}"
    except Exception: return "--"
# One row per image x level: the mean over its noise draws (column "draws"); log2 gamma is that of the first draw.
T = [r"\begin{tabular}{l cc c ccc ccc cc}", r"\toprule",
     r"image & $I_0$ & $s$ & draws & \multicolumn{3}{c}{NRMSE} & \multicolumn{3}{c}{PSNR-HVS (dB)} & \multicolumn{2}{c}{$\log_2\gamma$} \\",
     r"\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-12}",
     r" & & & & FBP$^*$ & KR & KR-PG & FBP$^*$ & KR & KR-PG & KR & KR-PG \\", r"\midrule"]
if len(full):
    cells = sorted({(a, b) for a, b in zip(full.image, full.level)}, key=lambda t: (key(t[0]), LEVELS.index(t[1])))
    for im, lv in cells:
        g = full[(full.image == im) & (full.level == lv)].sort_values("seed"); x = g.mean(numeric_only=True)
        nv = [x.nrmse_FBP, x.nrmse_KR, x["nrmse_KR-PG"]]; pv_ = [x.psnr_hvs_FBP, x.psnr_hvs_KR, x["psnr_hvs_KR-PG"]]
        bn = lambda v: f"$\\mathbf{{{v:.3f}}}$" if v == min(nv) else f"${v:.3f}$"
        bp = lambda v: f"$\\mathbf{{{v:.2f}}}$" if v == max(pv_) else f"${v:.2f}$"
        T.append(f"{IMAGE_TEX.get(im, im)} & {LEVEL_TEX[lv]} & {len(g)} & {bn(nv[0])} & {bn(nv[1])} & {bn(nv[2])} & "
                 f"{bp(pv_[0])} & {bp(pv_[1])} & {bp(pv_[2])} & {gam(g.params_KR.iloc[0])} & {gam(g.params_PG.iloc[0])} \\\\")
else:
    T.append(r"\multicolumn{12}{c}{\emph{no full-resolution results yet}} \\")
T += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(GEN, "tab_full.tex"), "w", encoding="utf-8").write("% generated by make_paper_results.py\n" + "\n".join(T) + "\n")

# ------------------------------------------------------------------ Table: run time
T = [r"\begin{tabular}{l c c cc}", r"\toprule",
     r"scan & samples & Gram matrices & \multicolumn{2}{c}{tuning + fit} \\", r"\cmidrule(lr){4-5}",
     r" & & (shared) & KR & KR-PG \\", r"\midrule"]
for tag, w, rays in (("low", low, 2048), ("full", full, 8192)):
    if len(w):
        T.append(f"{rays} rays & {len(w)} & ${w.gram_seconds_KR.median():.0f}$ & ${w.seconds_KR.median():.0f}$ & "
                 f"${w['seconds_KR-PG'].median():.0f}$ \\\\")
T += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(GEN, "tab_time.tex"), "w", encoding="utf-8").write("% generated by make_paper_results.py\n" + "\n".join(T) + "\n")

# ------------------------------------------------------------------ figures with images (+ panels)
def save_panel(fig_name, panel, A, mask, cmap, lo, hi, rows):
    d = os.path.join(FIG, "panels", fig_name); os.makedirs(d, exist_ok=True)
    rgba = plt.get_cmap(cmap)(np.clip((A - lo) / (hi - lo), 0, 1))
    rgba[~mask] = 1.0
    Image.fromarray((255 * rgba[..., :3]).astype(np.uint8)).save(os.path.join(d, f"{panel}.png"))
    rows.append([f"{panel}.png", cmap, lo, hi])

def write_scales(fig_name, rows):
    with open(os.path.join(FIG, "panels", fig_name, "scales.csv"), "w", newline="") as fh:
        wr = csv.writer(fh); wr.writerow(["panel", "colormap", "min", "max"]); wr.writerows(rows)

def recon(run, tag):
    d = os.path.join(run, "recon", tag)
    if not os.path.isfile(os.path.join(d, "KR-PG.npy")): return None
    return {k: np.load(os.path.join(d, f"{k}.npy")).astype(float) for k in ["truth"] + M}

def nrmse(A, T, m): return np.linalg.norm((A - T)[m]) / np.linalg.norm(T[m])

def comparison_figure(run, tag, fig_name, title):
    R = recon(run, tag)
    if R is None: return False
    T = R["truth"]; n = T.shape[0]; g = -1 + np.arange(n) / (n / 2); disc = np.hypot(*np.meshgrid(g, g)) < 1
    hi, emax = T.max(), 0.25 * T.max(); rows = []
    fig, ax = plt.subplots(2, 4, figsize=(10, 5.3))
    for c, k in enumerate(["truth"] + M):
        A = R[k]; ax[0, c].imshow(np.where(disc, A, np.nan), cmap="gray", vmin=0, vmax=hi)
        ax[0, c].set_title(k if k == "truth" else f"{'FBP*' if k == 'FBP' else k}\nNRMSE {nrmse(A, T, disc):.3f},  "
                           f"PSNR-HVS {hvs_metrics.metrics(T, A, disc)['psnr_hvs']:.2f} dB", fontsize=9)
        save_panel(fig_name, k, A, disc, "gray", 0.0, hi, rows)
        if k != "truth":
            E = np.abs(A - T); ax[1, c].imshow(np.where(disc, E, np.nan), cmap="inferno", vmin=0, vmax=emax)
            save_panel(fig_name, f"error_{k}", E, disc, "inferno", 0.0, emax, rows)
    ax[1, 0].text(0.5, 0.5, f"absolute error\n(colour scale\n0 to {emax:.1f})", ha="center", va="center", fontsize=10,
                  transform=ax[1, 0].transAxes)
    for a in ax.flat: a.axis("off")
    fig.suptitle(title, fontsize=11); fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"{fig_name}.png"), dpi=200); plt.close(fig); write_scales(fig_name, rows)
    return True

ok_full = comparison_figure(FULL, "chest_bench_lodopab_s30_seed1", "fig_full_chest",
                            r"Chest slice, $I_0=4096$, Gaussian share 0.3, 8192 rays")
open(os.path.join(GEN, "flags.tex"), "w").write(f"\\newif\\iffullfig\\fullfig{'true' if ok_full else 'false'}\n")
# further full-resolution comparison figures (not referenced by flags; include them in the paper or slides by hand)
for tag_, name_, title_ in (
        ("shepp_logan_lodopab_s30_seed1", "fig_full_shepp", r"Shepp--Logan phantom, $I_0=4096$, Gaussian share 0.3, 8192 rays"),
        ("shepp_logan_ultra_low_s30_seed1", "fig_full_shepp_ultralow", r"Shepp--Logan phantom, $I_0=1000$, Gaussian share 0.3, 8192 rays"),
        ("chest_bench_ultra_low_s30_seed1", "fig_full_chest_ultralow", r"Chest slice, $I_0=1000$, Gaussian share 0.3, 8192 rays")):
    comparison_figure(FULL, tag_, name_, title_)

# gallery: every image at the hardest level, low resolution, first noise draw
gal = [i for i in sorted(low.image.unique(), key=key)] if len(low) else []
gal = [i for i in gal if recon(LOW, f"{i}_ultra_low_s30_seed1") is not None]
if gal:
    fig_name = "fig_gallery_low"; rows = []
    fig, ax = plt.subplots(len(gal), 4, figsize=(8, 2.05 * len(gal)))
    ax = np.atleast_2d(ax)
    for r_, i in enumerate(gal):
        R = recon(LOW, f"{i}_ultra_low_s30_seed1"); T = R["truth"]; n = T.shape[0]
        g = -1 + np.arange(n) / (n / 2); disc = np.hypot(*np.meshgrid(g, g)) < 1; hi = T.max()
        for c, k in enumerate(["truth"] + M):
            ax[r_, c].imshow(np.where(disc, R[k], np.nan), cmap="gray", vmin=0, vmax=hi); ax[r_, c].axis("off")
            if r_ == 0: ax[r_, c].set_title("FBP*" if k == "FBP" else k, fontsize=10)
            if k != "truth": ax[r_, c].text(0.0, 0.0, f"{nrmse(R[k], T, disc):.3f}\n{hvs_metrics.metrics(T, R[k], disc)['psnr_hvs']:.1f} dB",
                                             color="0.15", fontsize=7,
                                             transform=ax[r_, c].transAxes, va="bottom")
            save_panel(fig_name, f"{i}_{k}", R[k], disc, "gray", 0.0, hi, rows)
        ax[r_, 0].text(-0.05, 0.5, IMAGE_TEX.get(i, i).replace("--", "-"), rotation=90, ha="right", va="center",
                       fontsize=9, transform=ax[r_, 0].transAxes)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"{fig_name}.png"), dpi=170); plt.close(fig); write_scales(fig_name, rows)
open(os.path.join(GEN, "flags.tex"), "a").write(f"\\newif\\ifgallery\\gallery{'true' if gal else 'false'}\n")

# chart (no images): paired gain of KR-PG over KR per image x level, low resolution
if len(low):
    img = low.groupby(["image", "level"]).mean(numeric_only=True).reset_index()
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    ax.axhline(0, color="0.55", lw=1)
    for x, lv in enumerate(LEVELS):
        s = img[img.level == lv]
        if len(s) == 0: continue
        jit = np.linspace(-0.18, 0.18, len(s)) if len(s) > 1 else [0.0]
        ax.scatter(x + np.asarray(jit), s.gain, s=22, color="#2a6fbb", edgecolor="white", linewidth=0.6, zorder=3)
        ax.plot([x - 0.28, x + 0.28], [s.gain.mean()] * 2, color="#1b1b1b", lw=2, zorder=4)
    ax.set_xticks(range(4)); ax.set_xticklabels(["$I_0=4096$\nPoisson", "$I_0=4096$\n30% Gaussian", "$I_0=1000$\nPoisson",
                                                 "$I_0=1000$\n30% Gaussian"], fontsize=9)
    ax.set_ylabel("NRMSE reduction of\nKR-PG over KR (%)", fontsize=9)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.grid(axis="y", color="0.9", lw=0.8); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_gain_low.png"), dpi=220); plt.close(fig)
open(os.path.join(GEN, "flags.tex"), "a").write(f"\\newif\\ifgainfig\\gainfig{'true' if len(low) else 'false'}\n")
print(f"low-res samples: {len(low)}, full-res samples: {len(full)}; gallery images: {len(gal)}; full figure: {ok_full}")
print({k: v for k, v in mac.items() if k.startswith(('n', 'Low', 'Full'))})
