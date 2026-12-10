"""Tables from experiments/krpg_study.jl (bd blkMgc-ga2). Safe to run while the study is still going (uses what is done).

    python experiments/krpg_study_tables.py [output/krpg_study]

Writes <out>/tables/: summary.md (readable), per_sample.csv (one row per image × level × seed, the three methods side by side),
tab_study_levels.tex and tab_study_images.tex (LaTeX, booktabs).
Averaging: noise draws (seeds) of one image × level are averaged first; means ± standard errors are then taken over images, so
each image counts once. Paired differences compare methods on the same data (same image, level and noise draw).
"""
import os, sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import pandas as pd

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "output", "krpg_study")
TAB = os.path.join(OUT, "tables"); os.makedirs(TAB, exist_ok=True)
M = ["FBP", "KR", "KR-PG"]
LEVEL_ORDER = ["lodopab_s0", "lodopab_s30", "ultra_low_s0", "ultra_low_s30"]
LEVEL_TEX = {"lodopab_s0": r"$I_0{=}4096$, Poisson", "lodopab_s30": r"$I_0{=}4096$, 30\% Gaussian",
             "ultra_low_s0": r"$I_0{=}1000$, Poisson", "ultra_low_s30": r"$I_0{=}1000$, 30\% Gaussian"}

r = pd.read_csv(os.path.join(OUT, "results.csv"))
w = r.pivot_table(index=["image", "level", "seed"], columns="method", values=["nrmse", "psnr_hvs", "uqi_hvs", "seconds", "gram_seconds"])
w.columns = [f"{v}_{m}" for v, m in w.columns]; w = w.dropna().reset_index()          # complete samples only
w["gain_pg_kr"] = 100 * (w["nrmse_KR"] - w["nrmse_KR-PG"]) / w["nrmse_KR"]             # % NRMSE reduction, KR-PG over KR
w["gain_kr_fbp"] = 100 * (w["nrmse_FBP"] - w["nrmse_KR"]) / w["nrmse_FBP"]
w["gain_pg_fbp"] = 100 * (w["nrmse_FBP"] - w["nrmse_KR-PG"]) / w["nrmse_FBP"]
w.to_csv(os.path.join(TAB, "per_sample.csv"), index=False, float_format="%.6g")

img = w.groupby(["image", "level"]).mean(numeric_only=True).reset_index()            # seeds averaged per image × level
levels = [l for l in LEVEL_ORDER if l in set(img.level)] + sorted(set(img.level) - set(LEVEL_ORDER))
se = lambda x: x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
pm = lambda x, d=3: f"{x.mean():.{d}f} ± {se(x):.{d}f}" if len(x) > 1 else f"{x.mean():.{d}f}"

L = [f"# KR-PG vs KR vs oracle FBP: study summary\n",
     f"{len(w)} complete samples ({w.image.nunique()} images, {len(levels)} dose levels, seeds {sorted(w.seed.unique())}). "
     "Mean ± standard error over images (noise draws averaged first). NRMSE = ‖f̂−f‖/‖f‖ on the disc (lower is better); "
     "PSNR-HVS in dB and UQI-HVS (higher is better). Gain = % reduction in NRMSE; wins = samples where the first method has "
     "the lower NRMSE.\n"]
L += ["## By dose level\n", "| level | images | NRMSE FBP | NRMSE KR | NRMSE KR-PG | PSNR-HVS KR | PSNR-HVS KR-PG | gain KR-PG vs KR (%) | wins KR-PG/KR | gain KR vs FBP (%) |",
      "|---|---|---|---|---|---|---|---|---|---|"]
for l in levels + ["all"]:
    s = img if l == "all" else img[img.level == l]; ws = w if l == "all" else w[w.level == l]
    L.append(f"| {l} | {s.image.nunique()} | {pm(s.nrmse_FBP)} | {pm(s.nrmse_KR)} | {pm(s['nrmse_KR-PG'])} | {pm(s.psnr_hvs_KR, 2)} | "
             f"{pm(s['psnr_hvs_KR-PG'], 2)} | {pm(s.gain_pg_kr, 1)} | {(ws['nrmse_KR-PG'] < ws.nrmse_KR).sum()}/{len(ws)} | {pm(s.gain_kr_fbp, 1)} |")
L += ["\n## By image (all levels)\n", "| image | levels | NRMSE FBP | NRMSE KR | NRMSE KR-PG | gain KR-PG vs KR (%) | wins KR-PG/KR |", "|---|---|---|---|---|---|---|"]
for i in sorted(img.image.unique()):
    s = img[img.image == i]; ws = w[w.image == i]
    L.append(f"| {i} | {len(s)} | {pm(s.nrmse_FBP)} | {pm(s.nrmse_KR)} | {pm(s['nrmse_KR-PG'])} | {pm(s.gain_pg_kr, 1)} | "
             f"{(ws['nrmse_KR-PG'] < ws.nrmse_KR).sum()}/{len(ws)} |")
L += ["\n## Every sample\n", "| image | level | seed | NRMSE FBP | KR | KR-PG | gain (%) | PSNR-HVS FBP | KR | KR-PG | KR s (+Gram) | KR-PG s |",
      "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for _, x in w.sort_values(["image", "level", "seed"]).iterrows():
    L.append(f"| {x.image} | {x.level} | {x.seed} | {x.nrmse_FBP:.4f} | {x.nrmse_KR:.4f} | {x['nrmse_KR-PG']:.4f} | {x.gain_pg_kr:.1f} | "
             f"{x.psnr_hvs_FBP:.2f} | {x.psnr_hvs_KR:.2f} | {x['psnr_hvs_KR-PG']:.2f} | {x.seconds_KR:.0f} (+{x.gram_seconds_KR:.0f}) | {x['seconds_KR-PG']:.0f} |")
if w.seed.nunique() > 1:
    two = w.groupby(["image", "level"]).filter(lambda g: len(g) > 1)
    if len(two):
        sd = two.groupby(["image", "level"])[["nrmse_KR", "nrmse_KR-PG", "gain_pg_kr"]].std(ddof=1).mean()
        L.append(f"\nNoise-draw variability ({len(two.groupby(['image', 'level']))} image × level pairs with ≥ 2 draws): mean s.d. "
                 f"between draws: NRMSE KR {sd.nrmse_KR:.4f}, KR-PG {sd['nrmse_KR-PG']:.4f}, gain {sd.gain_pg_kr:.2f} points.")
open(os.path.join(TAB, "summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")

tex = lambda x, d=3: (f"${x.mean():.{d}f} \\pm {se(x):.{d}f}$" if len(x) > 1 else f"${x.mean():.{d}f}$")
T = [r"\begin{tabular}{lcccccc}", r"\toprule",
     r"dose level & images & \multicolumn{3}{c}{NRMSE} & gain KR-PG vs KR (\%) & wins \\",
     r" & & FBP (oracle) & KR & KR-PG & & \\", r"\midrule"]
for l in levels:
    s = img[img.level == l]; ws = w[w.level == l]
    T.append(f"{LEVEL_TEX.get(l, l)} & {s.image.nunique()} & {tex(s.nrmse_FBP)} & {tex(s.nrmse_KR)} & {tex(s['nrmse_KR-PG'])} & "
             f"{tex(s.gain_pg_kr, 1)} & {(ws['nrmse_KR-PG'] < ws.nrmse_KR).sum()}/{len(ws)} \\\\")
T += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "tab_study_levels.tex"), "w", encoding="utf-8").write("\n".join(T) + "\n")
T = [r"\begin{tabular}{lccccc}", r"\toprule", r"image & \multicolumn{3}{c}{NRMSE (mean over dose levels)} & gain (\%) & wins \\",
     r" & FBP (oracle) & KR & KR-PG & & \\", r"\midrule"]
for i in sorted(img.image.unique()):
    s = img[img.image == i]; ws = w[w.image == i]
    T.append(f"{i.replace('_', r'\_')} & ${s.nrmse_FBP.mean():.3f}$ & ${s.nrmse_KR.mean():.3f}$ & ${s['nrmse_KR-PG'].mean():.3f}$ & "
             f"{tex(s.gain_pg_kr, 1)} & {(ws['nrmse_KR-PG'] < ws.nrmse_KR).sum()}/{len(ws)} \\\\")
T += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "tab_study_images.tex"), "w", encoding="utf-8").write("\n".join(T) + "\n")
print(open(os.path.join(TAB, "summary.md"), encoding="utf-8").read())
