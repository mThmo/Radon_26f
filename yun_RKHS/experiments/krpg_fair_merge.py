"""Merge the study's FBP*/KR rows with the fair KR-PG rows (σ² estimated from the sinogram) into runs in the study's format,
so that writeup/full_paper/make_paper_results.py can read them unchanged.
Run from yun_RKHS:  python experiments/krpg_fair_merge.py
  output/krpg_study_lowres + output/krpg_fair_lowres -> output/krpg_final_lowres
  output/krpg_study        + output/krpg_fair_full   -> output/krpg_final_full
Only samples that have a fair KR-PG row are kept. The oracle (true-σ²) KR-PG rows are dropped."""
import os, shutil, sys
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "output")
VARIANT = "sinogram"
for study, fair, final in (("krpg_study_lowres", "krpg_fair_lowres", "krpg_final_lowres"), ("krpg_study", "krpg_fair_full", "krpg_final_full")):
    fs, ff = os.path.join(OUT, study, "results.csv"), os.path.join(OUT, fair, "results.csv")
    if not (os.path.isfile(fs) and os.path.isfile(ff)):
        print(f"{final}: missing input, skipped"); continue
    st = pd.read_csv(fs); fa = pd.read_csv(ff); fa = fa[fa.variant == VARIANT].set_index(["image", "level", "seed"])
    keep = st.set_index(["image", "level", "seed"]).index.isin(fa.index)
    st = st[keep].copy(); pg = st.method == "KR-PG"
    idx = list(zip(st.image[pg], st.level[pg], st.seed[pg])); f = fa.loc[idx]
    st.loc[pg, "nrmse"] = f.nrmse.values; st.loc[pg, "psnr_hvs"] = f.psnr_hvs.values; st.loc[pg, "seconds"] = f.seconds.values
    st.loc[pg, "gram_seconds"] = 0.0
    st.loc[pg, ["nrmse_edge", "nrmse_smooth", "psnr", "uqi", "uqi_hvs"]] = float("nan")     # not recomputed for the fair fit
    st.loc[pg, "params"] = [f"log2γ={a:.1f} log2ω={b:.1f} σ²={c:.5f}" for a, b, c in zip(f.log2gamma, f.log2omega, f.sigma2_used)]
    d = os.path.join(OUT, final); os.makedirs(os.path.join(d, "recon"), exist_ok=True)
    st.to_csv(os.path.join(d, "results.csv"), index=False)
    open(os.path.join(d, "progress.txt"), "w").write("merged by krpg_fair_merge.py\nALL DONE\nschedule finished\n")
    for image, level, seed in sorted(set(idx)):
        tag = f"{image}_{level}_seed{seed}"; src = os.path.join(OUT, study, "recon", tag); dst = os.path.join(d, "recon", tag)
        os.makedirs(dst, exist_ok=True)
        for k in ("truth", "FBP", "KR"):
            shutil.copyfile(os.path.join(src, f"{k}.npy"), os.path.join(dst, f"{k}.npy"))
        shutil.copyfile(os.path.join(OUT, fair, "recon", tag, f"KR-PG_{VARIANT}.npy"), os.path.join(dst, "KR-PG.npy"))
    print(f"{final}: {len(set(idx))} samples")
