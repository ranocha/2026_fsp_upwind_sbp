# Numerical Experiments

This directory contains code to reproduce the numerical experiments described
in the manuscript.

This code is developed with Julia version 1.10.14 on a MacBook Pro with an Apple
M4 Max processor, using a single thread. Start Julia in this directory and
execute the commands below in the Julia REPL. The run times stated below are for
a single thread.

The code implements more dissipation variants and more numerical experiments
than the paper shows. The variants of the paper are `MAIN_VARIANTS`, i.e.,
`"original"`, `"element-scaled"`, `"line-frozen"`, and `"mean-corr(elem-ref)"`
(called mean-corrected in the paper), together with `"LF-element"` (the
extension of the element-local Lax-Friedrichs splitting to curved meshes) and
`"TreeMesh"` (Trixi.jl's built-in scheme on a Cartesian mesh, the row
"Cartesian" of the Kelvin-Helmholtz table). The other variants listed in
`VARIANTS` are not part of the paper. The commands use `MAIN_VARIANTS` by
default; `kelvin_helmholtz` (warped mesh), `tuned_time_steps(case = "khi")`, and
`kelvin_helmholtz_table` add `"TreeMesh"`, and
`kelvin_helmholtz_spectral_radius` uses the three variants other than
`"original"`. The commands that compute results accept other variants, e.g.,
`variants = VARIANT_NAMES` for all of them; the commands that read data files
need the corresponding runs first, and `tuned_time_steps` needs an entry of
`cfl_start` for each additional variant. Below, each group of commands lists
first those whose results are in the paper and then the additional ones.

The directory `data` next to this directory contains the results of the runs
used in the paper and of the additional runs. The following commands create the
figures and tables of the paper from these files.

```julia
julia> include("code.jl")

julia> convergence_plot() # this takes a few seconds

julia> kelvin_helmholtz_table() # this takes a few seconds

julia> annulus_rotation_table() # this takes a few seconds
```

`annulus_rotation_table()` prints the errors and error ratios of the annulus
test stated in the text of the paper. The following commands are additional;
they create the corresponding figures for the mesh families S and affine.

```julia
julia> convergence_plot(family = "S") # this takes a few seconds

julia> convergence_plot(family = "affine") # this takes a few seconds
```

The following commands print their results and write no files. The paper
states results of `free_stream()` (operator M2017, mesh families S, F, and Fb).

```julia
julia> include("code.jl")

julia> free_stream() # this takes about a minute

julia> free_stream(variants = ("LF-element",), splittings = (LF,)) # this takes less than a minute
```

The following commands are additional.

```julia
julia> operator_exactness() # this takes a few seconds

julia> cartesian_reduction() # this takes less than a minute

julia> spectral_radius() # this may take about 10 minutes

julia> isentropic_vortex() # this may take about 20 minutes
```

The following commands regenerate the data files. They fail if their result
files exist already (see below), so pass `datadir = "some/other/directory"` (and
the same `datadir` to the commands above) or `overwrite = true`. The results of
these commands are used in the paper.

```julia
julia> include("code.jl")

julia> convergence() # this may take about 7 hours

julia> kelvin_helmholtz() # this may take about 75 minutes

julia> kelvin_helmholtz(num_nodes = 9) # this may take about 20 minutes

julia> kelvin_helmholtz(num_nodes = 13) # this may take about 40 minutes

julia> kelvin_helmholtz(num_nodes = 25) # this may take about 4.5 hours

julia> kelvin_helmholtz(mesh = "W16", num_nodes = 9) # this may take a few minutes

julia> kelvin_helmholtz(mesh = "S16", num_nodes = 9) # this may take a few minutes

julia> for N in (9, 13, 17, 25); kelvin_helmholtz(num_nodes = N, variants = ("LF-element",), splittings = (LF,)); end # this may take about 35 minutes

julia> for mesh in ("W16", "S16"); kelvin_helmholtz(; mesh, num_nodes = 9, variants = ("LF-element",), splittings = (LF,)); end # this takes a few minutes

julia> kelvin_helmholtz_spectral_radius() # this may take a few minutes

julia> tuned_time_steps() # this may take about 12 hours

julia> cost_per_rhs(run = 1) # this takes a few minutes; run it on an otherwise idle machine

julia> cost_per_rhs(run = 2) # the same measurement repeated

julia> annulus_rotation() # this may take about 30 minutes (about 8 minutes with each combination of state and operator in a separate process)
```

The statements of the paper on the `"LF-element"` runs, on the runs on the
meshes `"W16"` and `"S16"`, and on the initial spectral radius of the
Kelvin-Helmholtz instability are based on the files in `data/kelvin_helmholtz`
and `data/kelvin_helmholtz_spectral_radius`, which the commands above write and
print.

The following commands regenerate the data files of the additional runs.

```julia
julia> convergence(family = "S") # this may take about half an hour

julia> convergence(family = "affine") # this may take about half an hour

julia> tuned_time_steps(case = "vortex") # this may take about 14 hours

julia> cost_per_rhs(state = "vortex", run = 1) # this takes a few minutes; run it on an otherwise idle machine

julia> cost_per_rhs(state = "vortex", run = 2) # the same measurement repeated
```

The raw results are written to plain text files in subdirectories of the
directory `data` next to this directory, one file per configuration (operator,
variant, splitting, and the other parameters that the file name states), the
figures to `figures`. Each file records the parameters of its run and the
version of Trixi.jl. A call fails before its first run if one of its result
files exists already; pass `overwrite = true` to replace them, or
`datadir = "some/other/directory"` to write elsewhere, e.g., for a quick test
such as `convergence(ns = (8, 16), datadir = mktempdir())`.

`convergence_plot` creates the figure `figures/convergence_<family>.pdf` and
prints the error ratios and observed orders from the data files of `convergence`
with the same keyword arguments. `kelvin_helmholtz_table()` prints the rows of
the Kelvin-Helmholtz table of the paper from the data files of
`kelvin_helmholtz` (`num_nodes = 9, 13, 17, 25`), `cost_per_rhs`, and
`tuned_time_steps`. Both fail if a data file is missing or was written with
other parameters. The time per RHS evaluation in the paper is the median time
relative to the element-scaled variant, averaged over the two runs of
`cost_per_rhs` on an otherwise idle machine; the ratios of repeated runs differ
by at most 0.02 (`state = "khi"`) and 0.04 (`state = "vortex"`).

The commands that write data files, except `cost_per_rhs`, can run in parallel
in separate Julia processes if they write different files. The commands that
read data files need the results of the corresponding runs. To split the long runs, pass subsets of the operators,
variants, and splittings, e.g.,
`convergence(operators = (Mattsson2017,), variants = ("original",), splittings = (DT,))`
or
`tuned_time_steps(operators = (MattssonNiemeläWinters2026,), variants = ("line-frozen",))`.
Different subsets write different files.

`annulus_rotation` computes one revolution of two steady isentropic solid-body rotations
(`"isen-transonic"` and `"isen-subsonic"`) on annulus meshes with (2, 1), (4, 2), (8, 4), and
(16, 8) elements in the angular and radial direction; `annulus_rotation_table()` prints the
errors and the ratio of the errors of `line-frozen` and `element-scaled`.

The convergence errors are the discrete $L^2$ norm (summation-by-parts quadrature
in physical space) and the maximum norm of the error in all four conserved
variables. The isentropic vortex reports the errors of the density.

The dissipation variants are implemented on top of Trixi.jl v0.18.14 and use
some of its internal functions. Use the provided `Manifest.toml` to reproduce
the results; later versions of Trixi.jl may require changes.
