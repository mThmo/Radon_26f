### Figures for the staged KR-PG protocol (bd blkMgc-dc6.6.5) ###
# Run from yun_RKHS:  julia --project=. experiments/staged_figures.jl [dir]     (default output/staged_kr; smoke: output/staged_kr_smoke)
# Reads every <config>.jls in dir and writes, into dir/figures/:
#   <config>_stages.png   truth, pilot, base, final (KR-Res) and Yun KR on the same base set, with |error| maps on one scale
#   <config>_protocol.png (a) noise check: binned variance of second differences vs 1/N, model u + σ̂² and truth u + σ²
#                         (b) the scan: error and share of significant new rays against angles acquired, stop marked
#                         (c) the pilot's surrogate CV curves over ω, one per kernel width, chosen point marked
#   summary_times.png     wall-clock time per stage for every config, next to Yun KR's usual CV on the same base set
#   summary.md            all rows (metrics, rays, angles, times)
#   panels/<config>_stages/  every image of the stages figure as its own PNG (1 px per pixel) + scales.csv (panels.jl)
using Serialization, Statistics, Printf, CairoMakie
include(joinpath(@__DIR__, "panels.jl"))

dir = isempty(ARGS) ? joinpath(dirname(@__DIR__), "output", "staged_kr") : ARGS[1]
out = joinpath(dir, "figures"); mkpath(out)
files = sort(filter(f -> endswith(f, ".jls"), readdir(dir)))
isempty(files) && error("no .jls results in $dir")

# validated categorical palette (same slots as akr_figures.jl): blue, orange, green, amber, purple
const C = (blue="#257de0", orange="#f47230", green="#00b894", amber="#f2a600", purple="#6a4ce2", ink="#333333", grid="#d9d9d9")
const STAGE_COL = Dict("pilot" => C.blue, "base" => C.amber, "final" => C.purple, "YunKR/base" => C.orange)
const STAGE_LABEL = Dict("pilot" => "pilot", "base" => "KR-PG, base", "final" => "+ KR-Res", "YunKR/base" => "Yun KR, base")
row(R, m) = (i = findfirst(r -> r.method == m, R); i === nothing ? nothing : R[i])

function stages_figure(d)
    R = d.rows; ms = filter(m -> haskey(d.imgs, m), ["pilot", "base", "final", "YunKR/base"])
    emax = quantile(vcat([abs.(d.imgs[m] .- d.truth)[d.disc] for m in ms]...), 0.995)
    fig = Figure(); cr = extrema(d.truth[d.disc]); pdir = panel_dir(out, "$(d.tag)_stages")
    for (c, m) in enumerate(["truth"; ms])
        img = m == "truth" ? d.truth : d.imgs[m]
        t = m == "truth" ? "truth" : (r = row(R, m);
            @sprintf("%s\n%d rays · %d angles · %.0f s\nPSNR-HVS %.1f dB · NRMSE %.3f", STAGE_LABEL[m], r.rays, r.angles, r.seconds, r.psnr_hvs, r.full))
        ax = Axis(fig[2, c]; title=t, titlesize=11, aspect=DataAspect(), yreversed=true)
        heatmap!(ax, permutedims(ifelse.(d.disc, img, NaN)); colormap=:grays, colorrange=cr, nan_color=:white)
        save_panel(pdir, m, img; mask=d.disc, colormap=:grays, colorrange=cr)
        hidedecorations!(ax); hidespines!(ax)
        if m == "truth"
            Label(fig[3, c], "|error|\n(shared scale,\n0 to $(round(emax, sigdigits=2)))"; tellwidth=false, fontsize=11)
            continue
        end
        ax2 = Axis(fig[3, c]; aspect=DataAspect(), yreversed=true)
        heatmap!(ax2, permutedims(ifelse.(d.disc, abs.(img .- d.truth), NaN)); colormap=:inferno, colorrange=(0, emax), nan_color=:white)
        save_panel(pdir, m * "_error", abs.(img .- d.truth); mask=d.disc, colormap=:inferno, colorrange=(0, emax))
        hidedecorations!(ax2); hidespines!(ax2)
    end
    Label(fig[1, :], "$(d.tag) — staged protocol (time = cumulative, incl. tuning)"; fontsize=14, font=:bold)
    for c in 1:length(ms)+1; colsize!(fig.layout, c, Fixed(200)); end
    rowsize!(fig.layout, 2, Fixed(200)); rowsize!(fig.layout, 3, Fixed(200)); rowgap!(fig.layout, 6); resize_to_layout!(fig)
    save(joinpath(out, "$(d.tag)_stages.png"), fig)
end

function protocol_figure(d)
    fig = Figure(size=(1250, 380)); nz = d.noise
    # (a) noise check
    ax = Axis(fig[1, 1]; xscale=log10, yscale=log10, xlabel="u  (≈ Poisson variance of the log data, from 1/N)",
              ylabel="variance of second differences / 6", title=@sprintf("(a) noise: σ̂² = %.2g (true %.2g); share %.2f (true %.2f)",
              nz.σ2h, nz.σ2, nz.shat, nz.share), titlesize=12, xgridcolor=C.grid, ygridcolor=C.grid)
    u = nz.u; us = exp.(range(log(minimum(u)), log(maximum(u)); length=100))
    lines!(ax, us, us .+ nz.σ2; color=C.ink, linestyle=:dash, linewidth=2, label="truth  u + σ²")
    lines!(ax, us, us .+ nz.σ2h; color=C.blue, linewidth=2, label="estimate  u + σ̂²")
    scatter!(ax, u, nz.V; color=C.blue, markersize=9, strokecolor=:white, strokewidth=1.5, label="groups of rays")
    axislegend(ax; position=:lt, framevisible=false, labelsize=11)
    # (b) the scan
    tr = d.trace; A = [t.angles for t in tr]; E = [t.full for t in tr]; F = [100t.frac for t in tr]
    yun = row(d.rows, "YunKR/base")
    ga = fig[1, 2] = GridLayout()
    ax1 = Axis(ga[1, 1]; ylabel="NRMSE", title="(b) scan: stop when new angles are explained", titlesize=12,
               xgridcolor=C.grid, ygridcolor=C.grid, xticklabelsvisible=false)
    lines!(ax1, A, E; color=C.amber, linewidth=2); scatter!(ax1, A, E; color=C.amber, markersize=9, strokecolor=:white, strokewidth=1.5)
    yun === nothing || hlines!(ax1, [yun.full]; color=C.orange, linestyle=:dash, linewidth=1.5)
    yun === nothing || text!(ax1, A[1], yun.full; text=" Yun KR, $(yun.angles) angles", color=C.ink, fontsize=10, align=(:left, :bottom))
    ax2 = Axis(ga[2, 1]; xlabel="angles acquired (dose)", ylabel="% new rays\nsignificant", xgridcolor=C.grid, ygridcolor=C.grid)
    ok = .!isnan.(F)
    barplot!(ax2, A[ok], F[ok]; color=C.amber, width=0.7 * (length(A) > 1 ? minimum(diff(A)) : 1), strokecolor=:white, strokewidth=2)
    hlines!(ax2, [1.0]; color=C.ink, linestyle=:dot, linewidth=1.5)
    linkxaxes!(ax1, ax2); rowgap!(ga, 4)
    # (c) surrogate CV curves of the pilot
    ax3 = Axis(fig[1, 3]; xlabel="log₂ ω", ylabel="CV score (PWLS surrogate)", title=@sprintf("(c) pilot search: γ = 2^%.1f, ω = 2^%.1f",
               log2(d.γp), log2(d.ωp)), titlesize=12, xgridcolor=C.grid, ygridcolor=C.grid)
    S = d.tune.info1.ωscores; ls = sort(collect(keys(S))); pal = [C.blue, C.green, C.amber, C.purple, C.orange]
    for (k, l) in enumerate(ls)
        D = S[l]; xs = sort([x for x in keys(D) if isfinite(D[x])]); isempty(xs) && continue
        col = pal[mod1(k, length(pal))]
        lines!(ax3, xs, [D[x] for x in xs]; color=col, linewidth=2, label=@sprintf("γ = 2^%.1f", l))
    end
    best = S[log2(d.γp)][log2(d.ωp)]
    scatter!(ax3, [log2(d.ωp)], [best]; color=C.ink, marker=:star5, markersize=16, label="chosen")
    allv = [v for D in values(S) for v in values(D) if isfinite(v)]          # zoom on the minimum: steep flanks would flatten it
    ylims!(ax3, best - 0.05 * (quantile(allv, 0.5) - best) - 1e-9, quantile(allv, 0.5))
    axislegend(ax3; position=:rt, framevisible=false, labelsize=10)
    save(joinpath(out, "$(d.tag)_protocol.png"), fig)
end

ds = [deserialize(joinpath(dir, f)) for f in files]
for d in ds; stages_figure(d); protocol_figure(d); println("figures for ", d.tag); end

# ---- time per stage, all configs
let stages = ["0 noise", "1 pilot", "2 batches", "3 base", "4 KR-Res"], cols = [C.green, C.blue, C.ink, C.amber, C.purple]
    fig = Figure(size=(900, 120 + 45length(ds)))
    ax = Axis(fig[1, 1]; xlabel="wall-clock minutes", yticks=(1:length(ds), [d.tag for d in ds]), yreversed=true,
              title="Staged KR-PG (stacked by stage) vs Yun KR's full CV on the same base set (orange)", titlesize=12, xgridcolor=C.grid)
    for (i, d) in enumerate(ds)
        x0 = 0.0
        for (s, c) in zip(stages, cols)
            w = get(d.stage_seconds, s, 0.0) / 60
            w > 0 && poly!(ax, Rect2f(x0, i - 0.33, w, 0.35); color=c, strokecolor=:white, strokewidth=1)
            x0 += w
        end
        y = row(d.rows, "YunKR/base"); y === nothing || poly!(ax, Rect2f(0, i + 0.08, y.seconds / 60, 0.25); color=C.orange)
    end
    Legend(fig[1, 2], [PolyElement(color=c) for c in [cols; C.orange]], [stages; "Yun KR (full CV)"]; framevisible=false, labelsize=11)
    save(joinpath(out, "summary_times.png"), fig)
end

open(joinpath(out, "summary.md"), "w") do io
    println(io, "# Staged KR-PG protocol: results\n\nGenerated by experiments/staged_figures.jl from $(basename(dir)). Times are cumulative wall-clock seconds.\n")
    println(io, "| config | method | rays | angles | seconds | NRMSE | NRMSE edge | PSNR-HVS | UQI-HVS | note |\n|---|---|---|---|---|---|---|---|---|---|")
    for d in ds, r in d.rows
        @printf(io, "| %s | %s | %d | %d | %.0f | %.4f | %.4f | %.2f | %.3f | %s |\n", r.config, r.method, r.rays, r.angles, r.seconds, r.full, r.edge, r.psnr_hvs, r.uqi_hvs, r.note)
    end
    println(io, "\n| config | σ̂² | true σ² | share-hat | true share | weight spread | angles used | γ pilot→base | ω pilot→base |\n|---|---|---|---|---|---|---|---|---|")
    for d in ds
        nz = d.noise
        @printf(io, "| %s | %.3g | %.3g | %.2f | %.2f | %.0f | %d of %d | 2^%.1f → 2^%.1f | 2^%.1f → 2^%.1f |\n", d.tag, nz.σ2h, nz.σ2, nz.shat, nz.share,
                nz.ρ, d.acquired, d.AMAX, log2(d.γp), log2(d.γb), log2(d.ωp), log2(d.ωb))
    end
end
println("wrote ", out)
