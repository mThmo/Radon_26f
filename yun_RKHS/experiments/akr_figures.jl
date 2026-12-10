### Figures + summary table from the akr_benchmark results (bd blkMgc-v3f) ###
# Run from yun_RKHS:  julia --project=. experiments/akr_figures.jl [dir]     (default output/akr_benchmark)
# Reads every <config>.jls in dir and writes, into dir/figures/:
#   <config>_models.png    truth + reconstructions from the BASE scan (8192 rays): oracle-Wiener FBP, Yun KR, Poisson KR, PG-KR,
#                          with |error| maps (one shared colour scale per figure)
#   <config>_adaptive.png  PG-KR on the base scan, on 2x uniform rays, and adaptive KR (AKR) at <= the same ray count, with
#                          |error| maps and the density of the rays AKR added (where the residual test asked for more data)
#   summary_psnr_hvs.png   PSNR-HVS per config: models at equal rays (base) | 2x rays (uniform vs adaptive)
#   summary.md             table of all metrics and wall-clock times
#   panels/<figure>/       every image of the two image figures as its own PNG (1 px per pixel) + scales.csv (panels.jl)
using Serialization, Statistics, Printf, CairoMakie
include(joinpath(@__DIR__, "panels.jl"))

dir = isempty(ARGS) ? joinpath(dirname(@__DIR__), "output", "akr_benchmark") : ARGS[1]
out = joinpath(dir, "figures"); mkpath(out)
files = sort(filter(f -> endswith(f, ".jls") && !startswith(f, "results"), readdir(dir)))
isempty(files) && error("no .jls results in $dir")

# fixed colour per method family (validated categorical palette, slots 1-5)
const COL = Dict("FBP-oracle" => "#257de0", "YunKR" => "#f47230", "PoissonKR" => "#00b894", "PG-KR" => "#f2a600", "AKR" => "#6a4ce2")
family(m) = first(split(m, "/"))
label(m) = Dict("FBP-oracle" => "FBP (oracle Wiener)", "YunKR" => "Yun KR (Gauss)", "PoissonKR" => "KR-Poisson",
                "PG-KR" => "KR-PG", "AKR" => "KR-Res (adaptive)")[family(m)]
row(R, m) = (i = findfirst(r -> r.method == m, R); i === nothing ? nothing : R[i])

"Image-space density of the rays (φ, x) (rays within half a fine detector spacing of each pixel), relative to its mean."
function ray_density(φs, xs, g, P)
    D = zeros(length(g), length(g)); h = 1 / P
    zx = [x for _ in g, x in g]; zy = [y for y in g, _ in g]
    Threads.@threads for k in 1:Threads.nthreads()
        Dk = zeros(size(D))
        for r in k:Threads.nthreads():length(φs)
            c, s, x = cos(φs[r]), sin(φs[r]), xs[r]
            @inbounds for i in eachindex(Dk); abs(c * zx[i] - s * zy[i] - x) < h && (Dk[i] += 1); end
        end
        lock(LK) do; D .+= Dk; end
    end
    return D
end
const LK = ReentrantLock()

function panel_row!(fig, R, imgs, truth, disc, methods, r0; emax, pdir)
    for (c, m) in enumerate(methods)
        img = m == "truth" ? truth : imgs[m]
        rr = m == "truth" ? nothing : row(R, m)
        t = m == "truth" ? "truth" : @sprintf("%s, %d rays\nPSNR-HVS %.1f dB · NRMSE %.3f", label(m), rr.rays, rr.psnr_hvs, rr.full)
        ax = Axis(fig[r0, c]; title=t, titlesize=12, aspect=DataAspect(), yreversed=true)
        heatmap!(ax, permutedims(ifelse.(disc, img, NaN)); colormap=:grays, colorrange=extrema(truth[disc]), nan_color=:white)
        save_panel(pdir, m, img; mask=disc, colormap=:grays, colorrange=extrema(truth[disc]))
        hidedecorations!(ax); hidespines!(ax)
        m == "truth" && continue
        ax2 = Axis(fig[r0+1, c]; aspect=DataAspect(), yreversed=true)
        heatmap!(ax2, permutedims(ifelse.(disc, abs.(img .- truth), NaN)); colormap=:inferno, colorrange=(0, emax), nan_color=:white)
        save_panel(pdir, m * "_error", abs.(img .- truth); mask=disc, colormap=:inferno, colorrange=(0, emax))
        hidedecorations!(ax2); hidespines!(ax2)
    end
end

"Square 220-px cells for the image rows 2-3, then shrink the figure to the layout."
function fixgrid!(fig)
    for c in 1:size(fig.layout)[2]; colsize!(fig.layout, c, Fixed(220)); end
    rowsize!(fig.layout, 2, Fixed(220)); rowsize!(fig.layout, 3, Fixed(220)); rowgap!(fig.layout, 8)
    resize_to_layout!(fig)
end

rows_all = []
for f in files
    d = deserialize(joinpath(dir, f)); R = d.rows; tag = d.tag; append!(rows_all, R)
    disc = d.disc; truth = d.truth; imgs = d.imgs
    # ---- models at equal (base) rays
    ms = filter(m -> haskey(imgs, m), ["FBP-oracle/base", "YunKR/base", "PoissonKR/base", "PG-KR/base"])
    emax = quantile(vcat([abs.(imgs[m] .- truth)[disc] for m in ms]...), 0.995)
    fig = Figure()
    panel_row!(fig, R, imgs, truth, disc, ["truth"; ms], 2; emax=emax, pdir=panel_dir(out, "$(tag)_models"))
    Label(fig[3, 1], "|error|\n(shared scale,\n0 to $(round(emax, sigdigits=2)))"; tellwidth=false, fontsize=12)
    Label(fig[1, :], "$tag — models on the base scan ($(row(R, ms[1]).rays) rays)"; fontsize=15, font=:bold)
    fixgrid!(fig); save(joinpath(out, "$(tag)_models.png"), fig)
    # ---- adaptive vs uniform at doubled rays
    ma = filter(m -> haskey(imgs, m), ["PG-KR/base", "PG-KR/uniform256", "AKR"])
    emax = quantile(vcat([abs.(imgs[m] .- truth)[disc] for m in ma]...), 0.995)
    fig = Figure()
    pdir = panel_dir(out, "$(tag)_adaptive")
    panel_row!(fig, R, imgs, truth, disc, ["truth"; ma], 2; emax=emax, pdir=pdir)
    Label(fig[3, 1], "|error|\n(shared scale,\n0 to $(round(emax, sigdigits=2)))"; tellwidth=false, fontsize=12)
    if haskey(d.extra, "chosen") && !isempty(d.extra["chosen"])
        ch = d.extra["chosen"]; P = d.P; Φ = d.Φ
        φs = Φ[(ch .- 1) .÷ P .+ 1]; xs = -1 .+ ((ch .- 1) .% P) ./ (P ÷ 2)
        D = ray_density(φs, xs, d.g, P); D ./= mean(D[disc])
        c = length(ma) + 2
        ax = Axis(fig[2, c]; title="where KR-Res added rays\n($(length(ch)) rays, density / mean)", titlesize=12,
                  aspect=DataAspect(), yreversed=true)
        hm = heatmap!(ax, permutedims(ifelse.(disc, D, NaN)); colormap=:blues, colorrange=(0, quantile(D[disc], 0.99)), nan_color=:white)
        save_panel(pdir, "KR-Res_ray_density", D; mask=disc, colormap=:blues, colorrange=(0, quantile(D[disc], 0.99)))
        hidedecorations!(ax); hidespines!(ax)
        ax2 = Axis(fig[3, c]; title="true detail region", titlesize=12, aspect=DataAspect(), yreversed=true)
        heatmap!(ax2, permutedims(ifelse.(disc, Float64.(d.edge), NaN)); colormap=[:white, :black], nan_color=:white)
        save_panel(pdir, "true_detail_region", Float64.(d.edge); mask=disc, colormap=[:white, :black], colorrange=(0.0, 1.0))
        hidedecorations!(ax2); hidespines!(ax2)
    end
    Label(fig[1, :], "$tag — uniform vs adaptive rays"; fontsize=15, font=:bold)
    fixgrid!(fig); save(joinpath(out, "$(tag)_adaptive.png"), fig)
    println("figures for $tag")
end

# ---- summary: PSNR-HVS per config, two panels
cfgs = unique([r.config for r in rows_all])
panels = [("equal rays: base scan", ["FBP-oracle/base", "YunKR/base", "PoissonKR/base", "PG-KR/base"]),
          ("2x rays: uniform vs adaptive", ["FBP-oracle/uniform256", "YunKR/uniform256", "PG-KR/uniform256", "AKR"])]
fig = Figure(size=(max(700, 140 * length(cfgs)) , 700))
for (p, (ttl, ms)) in enumerate(panels)
    ax = Axis(fig[p, 1]; title=ttl, ylabel="PSNR-HVS (dB)", xticks=(1:length(cfgs), cfgs), xticklabelrotation=pi / 8,
              xgridvisible=false, ygridcolor=(:black, 0.08))
    xs = Int[]; ys = Float64[]; gs = Int[]; cs = String[]
    for (i, c) in enumerate(cfgs), (k, m) in enumerate(ms)
        r = findfirst(r -> r.config == c && r.method == m, rows_all); r === nothing && continue
        push!(xs, i); push!(ys, rows_all[r].psnr_hvs); push!(gs, k); push!(cs, COL[family(m)])
    end
    lo = floor(minimum(ys)) - 1
    barplot!(ax, xs, ys; dodge=gs, color=cs, fillto=lo, gap=0.25, dodge_gap=0.04, strokecolor=:white, strokewidth=1)
    ylims!(ax, lo, nothing)
    Legend(fig[p, 2], [PolyElement(color=COL[family(m)]) for m in ms], [label(m) * (occursin("/", m) ? "" : "") for m in ms];
           framevisible=false)
end
save(joinpath(out, "summary_psnr_hvs.png"), fig)

# ---- summary table
open(joinpath(out, "summary.md"), "w") do io
    println(io, "# akr_benchmark summary\n\nPer config: NRMSE = ‖f̂ - f‖/‖f‖ (RMS error over RMS of the truth; full / edge / smooth region), PSNR, PSNR-HVS, UQI, UQI-HVS",
            " (Egiazarian et al.; src/hvs_metrics.py) and wall-clock seconds including CV tuning. Best KR value per config in **bold**",
            " (PSNR-HVS).\n")
    for c in cfgs
        R = filter(r -> r.config == c, rows_all); r1 = R[1]
        println(io, @sprintf("## %s  (I0 = %.4g, σ = %.3g, Gaussian share %.2f, p_max = %g)\n", c, r1.I0, r1.sigma, r1.share, r1.p_max))
        println(io, "| method | rays | NRMSE | NRMSE edge | NRMSE smooth | PSNR | PSNR-HVS | UQI | UQI-HVS | seconds |")
        println(io, "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        best = maximum(r.psnr_hvs for r in R if !startswith(r.method, "FBP"))
        for r in R
            ph = @sprintf("%.2f", r.psnr_hvs); r.psnr_hvs == best && (ph = "**$ph**")
            println(io, @sprintf("| %s | %d | %.4f | %.4f | %.4f | %.2f | %s | %.3f | %.3f | %.0f |", r.method, r.rays, r.full, r.edge,
                                 r.smooth, r.psnr, ph, r.uqi, r.uqi_hvs, r.seconds))
        end
        println(io)
    end
end

# ---- LaTeX table for the paper (writeup/sections/6b_benchmark.tex \input's it): one row per config, PSNR-HVS / NRMSE
const TEXCOLS = ["FBP-oracle/base", "YunKR/base", "PoissonKR/base", "PG-KR/base", "YunKR/uniform256", "PG-KR/uniform256", "AKR"]
texname(c) = replace(replace(c, "shepp_logan" => "Shepp--Logan", "chest" => "chest", "_lodopab" => ", 4096", "_ultra_low" => ", \$10^3\$"),
                     r"_s(\d+)" => s -> ", \$s=" * string(parse(Int, s[3:end]) / 100) * "\$")
open(joinpath(out, "tab_benchmark.tex"), "w") do io
    println(io, "% generated by experiments/akr_figures.jl -- do not edit by hand")
    println(io, "\\begin{tabular}{l*{4}{c}|*{3}{c}}\\toprule")
    println(io, " & \\multicolumn{4}{c|}{base scan, 8192 rays} & \\multicolumn{3}{c}{16384-ray budget}\\\\")
    println(io, "phantom, \$I_0\$, \$s\$ & FBP\$^*\$ & Yun KR & KR-Poisson & KR-PG & Yun KR & KR-PG & KR-Res\\\\\\midrule")
    for c in cfgs
        R = filter(r -> r.config == c, rows_all)
        get(m) = (i = findfirst(r -> r.method == m, R); i === nothing ? nothing : R[i])
        kr = [r for r in (get(m) for m in TEXCOLS) if r !== nothing && !startswith(r.method, "FBP")]
        best = maximum(r.psnr_hvs for r in kr)
        cells = map(TEXCOLS) do m
            r = get(m); r === nothing && return "--"
            s = @sprintf("%.2f\\,/\\,%.3f", r.psnr_hvs, r.full)
            r.psnr_hvs == best ? "\\textbf{$s}" : s
        end
        println(io, texname(c), " & ", join(cells, " & "), "\\\\")
    end
    println(io, "\\bottomrule\\end{tabular}")
end

# ---- KR-Res efficiency: share of the uniform scan's gain reached, against share of its extra rays used
open(joinpath(out, "tab_krres.tex"), "w") do io
    println(io, "% generated by experiments/akr_figures.jl -- do not edit by hand")
    println(io, "\\begin{tabular}{lcccc}\\toprule")
    println(io, "phantom, \$I_0\$, \$s\$ & rays added & share of extra rays & NRMSE, base \$\\to\$ KR-Res & share of uniform gain\\\\\\midrule")
    for c in cfgs
        R = filter(r -> r.config == c, rows_all)
        f(m) = (i = findfirst(r -> r.method == m, R); i === nothing ? nothing : R[i])
        b, u, a = f("PG-KR/base"), f("PG-KR/uniform256"), f("AKR")
        (b === nothing || u === nothing || a === nothing) && continue
        added = a.rays - b.rays
        println(io, @sprintf("%s & %d & %.0f\\%% & %.3f \$\\to\$ %.3f & %.0f\\%%\\\\", texname(c), added, 100 * added / (u.rays - b.rays),
                             b.full, a.full, 100 * (b.full - a.full) / (b.full - u.full)))
    end
    println(io, "\\bottomrule\\end{tabular}")
end
println("wrote $(out)")
