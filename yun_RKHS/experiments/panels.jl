### Every image inside a figure is also saved on its own (project rule, CLAUDE.md "Figures") ###
# include(joinpath(@__DIR__, "panels.jl")) after `using CairoMakie`.
#
# save_panel(dir, name, img; mask, colormap, colorrange) writes <dir>/<name>.png with ONE file pixel per image pixel, in the
# same orientation as the figure (row 1 = top), with exactly the figure's colours; pixels outside `mask` (or NaN) are white.
# PNG, so values are not altered by compression. Each call also appends the colour scale to <dir>/scales.csv, so panels
# from different figures can be recombined on a common scale. Panels of one figure go in one folder:
# <figures>/panels/<figure name>/.

"Folder for the panels of the figure saved as <out>/<figname>.png; starts a fresh scales.csv."
function panel_dir(out, figname)
    d = joinpath(out, "panels", figname); mkpath(d)
    open(io -> println(io, "panel,colormap,lo,hi"), joinpath(d, "scales.csv"), "w")
    return d
end

panel_name(s) = replace(s, r"[^A-Za-z0-9.+-]+" => "_")

function save_panel(dir, name, img; mask=trues(size(img)), colormap=:grays, colorrange=extrema(img[mask .& isfinite.(img)]))
    cg = cgrad(colormap); lo, hi = colorrange; w = hi > lo ? hi - lo : 1.0
    px = [mask[i] && isfinite(img[i]) ? RGBf(cg[clamp((img[i] - lo) / w, 0, 1)]) : RGBf(1, 1, 1) for i in CartesianIndices(img)]
    n = panel_name(name); save(joinpath(dir, n * ".png"), px)
    open(io -> println(io, n, ",", colormap isa Symbol ? colormap : "custom", ",", lo, ",", hi), joinpath(dir, "scales.csv"), "a")
    return nothing
end
