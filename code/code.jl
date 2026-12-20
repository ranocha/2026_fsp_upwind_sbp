# Install packages
import Pkg
Pkg.activate(@__DIR__)
Pkg.instantiate()

# Load packages
using LinearAlgebra: LinearAlgebra, Symmetric, diag, eigvals, mul!, norm, opnorm
using Logging: Logging, ConsoleLogger, with_logger
using Printf: @printf, @sprintf
using Random: Xoshiro, randn!

using ForwardDiff: ForwardDiff
using KrylovKit: KrylovKit
using StaticArrays: SMatrix, SVector

using OrdinaryDiffEqCore: PIDController
using OrdinaryDiffEqLowStorageRK: RDPK3SpFSAL49
using OrdinaryDiffEqSSPRK: SSPRK43, init, solve, solve!, step!, CallbackSet,
                          DiscreteCallback, terminate!

using SummationByPartsOperators: SummationByPartsOperators, Mattsson2017,
                                 MattssonNiemeläWinters2026, mass_matrix,
                                 upwind_operators

using Trixi
using Trixi: @muladd, @threaded, @unpack, False, eachelement, eachnode, nnodes,
             nelements, nvariables, get_contravariant_vector, set_zero_element!

using LaTeXStrings
using CairoMakie
set_theme!(theme_latexfonts();
           fontsize = 26,
           linewidth = 3,
           markersize = 16,
           Lines = (cycle = Cycle([:color, :linestyle], covary = true),),
           Scatter = (cycle = Cycle([:color, :marker], covary = true),))


# `mkpath` does not fail if another process creates the directory at the same time
const FIGDIR = mkpath(joinpath(dirname(@__DIR__), "figures"))

# Raw results of the numerical experiments (plain text tables, one file per configuration)
const DATADIR = mkpath(joinpath(dirname(@__DIR__), "data"))

# Generated mesh files
const MESHDIR = mktempdir()

# Warped periodic mesh of [-10, 10]^2 with 8 x 8 curved elements, taken from the
# reproducibility repository https://github.com/trixi-framework/paper-2023-upwind
# (`code_curved/mesh_warped_vortex.mesh`)
const WARPED_MESH = joinpath(@__DIR__, "mesh_warped_vortex.mesh")

const ReturnCode = Trixi.SciMLBase.ReturnCode


#####################################################################
# Dissipation variants of upwind SBP flux vector splitting schemes (`FDSBP`) on
# curvilinear `UnstructuredMesh2D` meshes, implemented on top of Trixi.jl.
#
# In direction d, all volume terms have the form
#     D^- f̃^+ + D^+ f̃^-  =  D f(u; Ja^d) + K γ,   f̃^± = (f(u; Ja^d) ± γ) / 2,
# with D = (D^+ + D^-) / 2 and K = (D^- - D^+) / 2 applied along the grid lines in
# direction d. The variants differ only in the nodal values γ, which are formed in
# `split_fluxes!`. The symmetrized and the two-point dissipation additionally apply
# one pair D^-, D^+ per direction in `extra_dissipation!`.
#
# As in Trixi.jl, D^- acts on f̃^+ and D^+ acts on f̃^-, the volume terms are stored
# in `du` with a positive sign, and `apply_jacobian!` multiplies by -1/J afterward.

@muladd begin
#! format: noindent

# Homogeneous splittings and the numerical flux of the original scheme

# The paper defines f±(u; 0) = 0, the continuous extension of the homogeneous splitting;
# with it, a line-frozen grid line with a vanishing frozen vector uses the central volume
# flux. This code throws an error instead, so that the experiments detect whether a zero
# vector occurs on the meshes used. Production code should return zero vectors here.
@noinline function throw_zero_normal(normal_direction)
    throw(ArgumentError("The homogeneous splitting f±(u; n) = |n| f±_0(u; n / |n|) " *
                        "is not defined for n = $normal_direction with |n| = 0."))
end

"""
    HomogeneousSplitting(splitting)

Flux vector splitting `f±(u; n) = |n| f±_0(u; n / |n|)`, which is positively homogeneous
of degree one in `n`, built from a splitting `f±_0` of Trixi.jl with a `normal_direction`.
Throws an `ArgumentError` for `|n| = 0`.
"""
struct HomogeneousSplitting{Splitting}
    splitting::Splitting
end

@inline function (hs::HomogeneousSplitting)(u, normal_direction::AbstractVector,
                                            equations)
    norm_ = norm(normal_direction)
    iszero(norm_) && throw_zero_normal(normal_direction)
    f_minus, f_plus = hs.splitting(u, normal_direction / norm_, equations)
    return norm_ * f_minus, norm_ * f_plus
end

@inline function (hs::HomogeneousSplitting)(u, which::Union{Val{:minus}, Val{:plus}},
                                            normal_direction::AbstractVector,
                                            equations)
    norm_ = norm(normal_direction)
    iszero(norm_) && throw_zero_normal(normal_direction)
    return norm_ * hs.splitting(u, which, normal_direction / norm_, equations)
end

Base.show(io::IO, hs::HomogeneousSplitting) = print(io, "HomogeneousSplitting(",
                                                    hs.splitting, ")")

"""
    FluxUpwindUnnormalized(splitting)

Numerical flux `f+_0(u_ll; n) + f-_0(u_rr; n)` with the splitting evaluated at the
(not normalized) `normal_direction` `n`. This is the surface flux of the original
scheme. All other variants use `FluxUpwind` of Trixi.jl, which evaluates
`|n| (f+_0(u_ll; n / |n|) + f-_0(u_rr; n / |n|))`.
"""
struct FluxUpwindUnnormalized{Splitting}
    splitting::Splitting
end

@inline function (numflux::FluxUpwindUnnormalized)(u_ll, u_rr,
                                                   normal_direction::AbstractVector,
                                                   equations::Trixi.AbstractEquations{2})
    @unpack splitting = numflux
    f_minus = splitting(u_rr, Val{:minus}(), normal_direction, equations)
    f_plus = splitting(u_ll, Val{:plus}(), normal_direction, equations)
    return f_minus + f_plus
end

Base.show(io::IO, f::FluxUpwindUnnormalized) = print(io, "FluxUpwindUnnormalized(",
                                                     f.splitting, ")")

# Wave speed |v| + a of the local Lax-Friedrichs splitting `splitting_lax_friedrichs`,
# whose dissipation is g_0(u; n) = (|v| + a) u for every n. `Trixi.sqrt` returns NaN for
# negative arguments, as in the splittings of Trixi.jl: a state with negative pressure gives
# a non-finite right-hand side for every variant instead of a `DomainError`.
@inline function lax_friedrichs_speed(u, equations::CompressibleEulerEquations2D)
    rho, v1, v2, p = cons2prim(u, equations)
    return Trixi.sqrt(v1^2 + v2^2) + Trixi.sqrt(equations.gamma * p / rho)
end

# Reference states of the mean-corrected and the hybrid dissipation

abstract type AbstractReferenceState end
abstract type AbstractElementReferenceState <: AbstractReferenceState end
abstract type AbstractLineReferenceState <: AbstractReferenceState end

"Arithmetic mean of all nodal values of the element."
struct ReferenceArithmeticMean <: AbstractElementReferenceState end
"Element mean with weights `w_i w_j` (quadrature in reference coordinates)."
struct ReferenceElementMean <: AbstractElementReferenceState end
"Element mean with weights `w_i w_j |J_ij|` (quadrature in physical coordinates)."
struct ReferenceElementMeanPhysical <: AbstractElementReferenceState end
"Mean over each grid line with weights `w_i` (quadrature in reference coordinates)."
struct ReferenceLineMean <: AbstractLineReferenceState end
"Mean over each grid line with weights `w_i |J_i|`."
struct ReferenceLineMeanPhysical <: AbstractLineReferenceState end

@inline function element_reference_state(::ReferenceArithmeticMean, u_element,
                                         element, dg, cache)
    u_ref = zero(eltype(u_element))
    for j in eachnode(dg), i in eachnode(dg)
        u_ref += u_element[i, j]
    end
    return u_ref / nnodes(dg)^2
end

@inline function element_reference_state(::ReferenceElementMean, u_element,
                                         element, dg, cache)
    weights = cache.upwind_variant_weights
    u_ref = zero(eltype(u_element))
    for j in eachnode(dg), i in eachnode(dg)
        u_ref += (weights[i] * weights[j]) * u_element[i, j]
    end
    return u_ref * cache.upwind_variant_inv_sum_weights^2
end

@inline function element_reference_state(::ReferenceElementMeanPhysical, u_element,
                                         element, dg, cache)
    weights = cache.upwind_variant_weights
    @unpack inverse_jacobian = cache.elements
    u_ref = zero(eltype(u_element))
    volume = zero(eltype(inverse_jacobian))
    for j in eachnode(dg), i in eachnode(dg)
        node_volume = weights[i] * weights[j] *
                      abs(inv(inverse_jacobian[i, j, element]))
        u_ref += node_volume * u_element[i, j]
        volume += node_volume
    end
    return u_ref / volume
end

# Node (i, j) of the element that is node `k` on grid line `l` in direction 1 or 2
@inline line_node(::Val{1}, k, l) = (k, l)
@inline line_node(::Val{2}, k, l) = (l, k)

# Values on grid line `l` in direction 1 or 2 of an element (array of nodal values)
@inline line_view(a::AbstractMatrix, ::Val{1}, l) = view(a, :, l)
@inline line_view(a::AbstractMatrix, ::Val{2}, l) = view(a, l, :)
@inline line_view(a::AbstractArray{<:Any, 3}, ::Val{1}, l, element) = view(a, :, l,
                                                                           element)
@inline line_view(a::AbstractArray{<:Any, 3}, ::Val{2}, l, element) = view(a, l, :,
                                                                           element)

@inline function line_reference_state(::ReferenceLineMean, u_element, direction, l,
                                      element, dg, cache)
    weights = cache.upwind_variant_weights
    u_ref = zero(eltype(u_element))
    for k in eachnode(dg)
        i, j = line_node(direction, k, l)
        u_ref += weights[k] * u_element[i, j]
    end
    return u_ref * cache.upwind_variant_inv_sum_weights
end

@inline function line_reference_state(::ReferenceLineMeanPhysical, u_element,
                                      direction, l, element, dg, cache)
    weights = cache.upwind_variant_weights
    @unpack inverse_jacobian = cache.elements
    u_ref = zero(eltype(u_element))
    length_ = zero(eltype(inverse_jacobian))
    for k in eachnode(dg)
        i, j = line_node(direction, k, l)
        node_length = weights[k] * abs(inv(inverse_jacobian[i, j, element]))
        u_ref += node_length * u_element[i, j]
        length_ += node_length
    end
    return u_ref / length_
end

# Dissipation types. Notation in the docstrings: direction d, node i on a grid line,
# n_i = Ja^d_i, g_0 = f+_0 - f-_0 for the splitting f±_0 of Trixi.jl, and
# g(u; n) = |n| g_0(u; n / |n|) for its homogeneous version.

abstract type AbstractUpwindDissipation end

"""
    DissipationOriginal()

Original (unscaled) dissipation: `γ_i = g_0(u_i; n_i)`, i.e., `f̃±_i = f±_0(u_i; n_i)`.
Use with the surface flux [`FluxUpwindUnnormalized`](@ref).
"""
struct DissipationOriginal <: AbstractUpwindDissipation end

"""
    DissipationElementScaled()

Element-scaled dissipation of `VolumeIntegralUpwind` in Trixi.jl:
`γ_i = σ_d g_0(u_i; n_i / σ_d)` with `σ_d = max |Ja^d|` over the nodes of the element,
i.e., `f̃±_i = σ_d f±_0(u_i; n_i / σ_d)`.
"""
struct DissipationElementScaled <: AbstractUpwindDissipation end

"""
    DissipationHomogeneous()

Homogeneous dissipation: `γ_i = g(u_i; n_i)`, i.e., `f̃±_i = f±(u_i; n_i)`.
"""
struct DissipationHomogeneous <: AbstractUpwindDissipation end

"""
    DissipationMeanCorrected(reference)

Mean-corrected dissipation: `γ_i = g(u_i; n_i) - g(ū; n_i)`, i.e.,
`f̃±_i = f±(u_i; n_i) ∓ g(ū; n_i) / 2`, with the reference state `ū` given by
`reference` (constant in the element or on the grid line).
"""
struct DissipationMeanCorrected{Reference <: AbstractReferenceState} <:
       AbstractUpwindDissipation
    reference::Reference
end

"""
    DissipationHybrid(reference)

Element-scaled and mean-corrected dissipation:
`γ_i = σ_d (g_0(u_i; n_i / σ_d) - g_0(ū; n_i / σ_d))` with `σ_d` as in
[`DissipationElementScaled`](@ref) and `ū` as in [`DissipationMeanCorrected`](@ref).
"""
struct DissipationHybrid{Reference <: AbstractReferenceState} <:
       AbstractUpwindDissipation
    reference::Reference
end

"""
    DissipationLaxFriedrichsElement()

Lax-Friedrichs dissipation with one coefficient per element:
`γ_i = σ_d λ_K u_i` with `σ_d` as in [`DissipationElementScaled`](@ref) and
`λ_K = max (|v| + a)` over the nodes of the element. Requires `splitting_lax_friedrichs`
(used by the surface flux only).
"""
struct DissipationLaxFriedrichsElement <: AbstractUpwindDissipation end

"""
    DissipationLineScaled()

Line-scaled dissipation: `γ_i = σ_l g_0(u_i; n_i / σ_l)` with `σ_l = max |Ja^d|` over the
nodes of the grid line.
"""
struct DissipationLineScaled <: AbstractUpwindDissipation end

"""
    DissipationLineFrozen()

Line-frozen dissipation: `γ_i = g(u_i; n_*)` with the mean `n_* = Σ_k w_k n_k / Σ_k w_k`
of the contravariant vectors on the grid line (weights `w` of the mass matrix), i.e.,
`f̃±_i = f±(u_i; n_*) + f(u_i; n_i - n_*) / 2`.
"""
struct DissipationLineFrozen <: AbstractUpwindDissipation end

"""
    DissipationLineInterpolated()

Line-interpolated dissipation:
`γ_i = (1 - θ_i) g(u_i; n_L) + θ_i g(u_i; n_R)` with `n_L`, `n_R` the contravariant
vectors at the first and last node of the grid line and `θ_i = (ξ_i - ξ_1) / (ξ_N - ξ_1)`
affine in the node coordinate `ξ_i` of the operator's grid.
"""
struct DissipationLineInterpolated <: AbstractUpwindDissipation end

"""
    DissipationSymmetrized()

Symmetrized Lax-Friedrichs dissipation `P β K β P (λ u)` on each grid line, with
`λ_i = |v_i| + a_i`, `β = diag(|n_i|^(1/2))`, and `P v = v - (Σ_k w_k v_k) / Σ_k w_k`.
It is not of the form `K γ`: `f̃±_i = f(u_i; n_i) / 2` (central part) and one more pair
`D^-, D^+` computes `K v = (D^- v - D^+ v) / 2` for `v = β P (λ u)`.
Requires `splitting_lax_friedrichs` (used by the surface flux only).
"""
struct DissipationSymmetrized <: AbstractUpwindDissipation end

"""
    DissipationTwoPoint()

Two-point Lax-Friedrichs dissipation `Σ_j K_ij (a_i + a_j) / 2 (b_j - b_i)
= (K(a b) + a K b - b K a) / 2` with `a_i = |n_i|` and `b_i = (|v_i| + a_i) u_i`
(`a K b` and `b K a` are nodewise products). Implemented as `γ_i = a_i b_i / 2` in
`f̃±`, one more pair `D^-, D^+` for `K b`, and `K a` precomputed when the cache is
created. Requires `splitting_lax_friedrichs` (used by the surface flux only).
"""
struct DissipationTwoPoint <: AbstractUpwindDissipation end

const LaxFriedrichsOnly = Union{DissipationLaxFriedrichsElement, DissipationSymmetrized,
                                DissipationTwoPoint}

check_splitting(dissipation, splitting) = nothing
function check_splitting(dissipation::LaxFriedrichsOnly, splitting)
    splitting === splitting_lax_friedrichs ||
        throw(ArgumentError("$(nameof(typeof(dissipation))) is a Lax-Friedrichs " *
                            "dissipation and requires `splitting_lax_friedrichs`, " *
                            "got $splitting."))
    return nothing
end

"""
    VolumeIntegralUpwindVariant(splitting, dissipation)

Volume integral of `FDSBP` on `UnstructuredMesh2D` with the conservative (strong-form)
central part `D f(u; Ja^d)` and the dissipation selected by `dissipation`
(a subtype of `AbstractUpwindDissipation`). With `DissipationElementScaled()`, this is
`VolumeIntegralUpwind(splitting)` of Trixi.jl.
"""
struct VolumeIntegralUpwindVariant{Splitting,
                                   Dissipation <: AbstractUpwindDissipation} <:
       Trixi.AbstractVolumeIntegral
    splitting::Splitting
    dissipation::Dissipation

    function VolumeIntegralUpwindVariant{Splitting, Dissipation}(splitting,
                                                                 dissipation) where {
                                                                                     Splitting,
                                                                                     Dissipation}
        check_splitting(dissipation, splitting)
        return new{Splitting, Dissipation}(splitting, dissipation)
    end
end

function VolumeIntegralUpwindVariant(splitting, dissipation)
    return VolumeIntegralUpwindVariant{typeof(splitting), typeof(dissipation)}(splitting,
                                                                               dissipation)
end

# Surface flux required by a dissipation: the original (unscaled) dissipation pairs with
# the unnormalized-normal flux, every other dissipation with Trixi's `FluxUpwind`.
required_surface_flux(::DissipationOriginal) = FluxUpwindUnnormalized
required_surface_flux(dissipation) = FluxUpwind

function check_surface_flux(dissipation, surface_flux)
    required = required_surface_flux(dissipation)
    surface_flux isa required ||
        throw(ArgumentError("$(nameof(typeof(dissipation))) requires the surface flux " *
                            "$(nameof(required)), got $(nameof(typeof(surface_flux)))."))
    return nothing
end

function Base.show(io::IO, vi::VolumeIntegralUpwindVariant)
    print(io, "VolumeIntegralUpwindVariant(", vi.splitting, ", ", vi.dissipation, ")")
end

# Cache

needs_K_contravariant(dissipation) = false
needs_K_contravariant(::DissipationTwoPoint) = true

function Trixi.create_cache_volume_integral(mesh::UnstructuredMesh2D, equations,
                                            volume_integral::VolumeIntegralUpwindVariant,
                                            dg::FDSBP, cache_containers, uEltype)
    cache_upwind = Trixi.create_cache_volume_integral(mesh, equations,
                                                      VolumeIntegralUpwind(volume_integral.splitting),
                                                      dg, cache_containers, uEltype)
    check_surface_flux(volume_integral.dissipation, dg.surface_integral.surface_flux)
    D_minus = dg.basis.minus
    D_plus = dg.basis.plus
    weights = convert(Vector{uEltype}, diag(mass_matrix(dg.basis)))
    grid = SummationByPartsOperators.grid(dg.basis)
    theta = convert(Vector{uEltype},
                    (grid .- first(grid)) ./ (last(grid) - first(grid)))
    Base.require_one_based_indexing(weights, theta)
    length(weights) == length(theta) == nnodes(dg) ||
        throw(DimensionMismatch("weights and grid must have nnodes(dg) entries"))

    # Line storage for the extra pair D^-, D^+ of the symmetrized and two-point dissipation
    line_prototype = Vector{SVector{nvariables(equations), uEltype}}(undef, nnodes(dg))
    upwind_variant_line1_threaded = [similar(line_prototype)
                                     for _ in 1:Threads.maxthreadid()]
    upwind_variant_line2_threaded = [similar(line_prototype)
                                     for _ in 1:Threads.maxthreadid()]

    # K a with a_i = |Ja^d_i| on every grid line, stored at the nodes (i, j) as
    # K_contravariant[i, j, d, element]
    @unpack contravariant_vectors = cache_containers.elements
    n_elements = nelements(cache_containers.elements)
    if needs_K_contravariant(volume_integral.dissipation)
        K_contravariant = zeros(uEltype, nnodes(dg), nnodes(dg), 2, n_elements)
        a = zeros(uEltype, nnodes(dg))
        Ka = similar(a)
        for element in eachelement(dg, cache_containers), d in 1:2, l in eachnode(dg)
            for k in eachnode(dg)
                i, j = line_node(Val(d), k, l)
                a[k] = norm(get_contravariant_vector(d, contravariant_vectors, i, j,
                                                     element))
            end
            mul!(Ka, D_minus, a)
            mul!(Ka, D_plus, a, -one(uEltype), one(uEltype))
            for k in eachnode(dg)
                i, j = line_node(Val(d), k, l)
                K_contravariant[i, j, d, element] = 0.5f0 * Ka[k]
            end
        end
    else
        K_contravariant = zeros(uEltype, 0, 0, 0, 0)
    end

    return (; cache_upwind...,
            upwind_variant_weights = weights,
            upwind_variant_inv_sum_weights = inv(sum(weights)),
            upwind_variant_theta = theta,
            upwind_variant_line1_threaded, upwind_variant_line2_threaded,
            upwind_variant_K_contravariant = K_contravariant)
end

# Volume integral

# Data that are constant in the element and shared by both directions
@inline element_data(dissipation, u_element, element, equations, dg, cache) = nothing

@inline function element_data(dissipation::Union{DissipationMeanCorrected{<:AbstractElementReferenceState},
                                                 DissipationHybrid{<:AbstractElementReferenceState}},
                              u_element, element, equations, dg, cache)
    return element_reference_state(dissipation.reference, u_element, element, dg, cache)
end

@inline function element_data(::DissipationLaxFriedrichsElement, u_element, element,
                              equations, dg, cache)
    lambda_max = zero(eltype(eltype(u_element)))
    for j in eachnode(dg), i in eachnode(dg)
        lambda_max = max(lambda_max, lax_friedrichs_speed(u_element[i, j], equations))
    end
    return lambda_max
end

function Trixi.calc_volume_integral!(backend::Nothing, du, u,
                                     mesh::UnstructuredMesh2D,
                                     have_nonconservative_terms::False, equations,
                                     volume_integral::VolumeIntegralUpwindVariant,
                                     dg::FDSBP, cache)
    # dg.basis isa SummationByPartsOperators.UpwindOperators
    D_minus = dg.basis.minus # D^-, applied to f̃^+
    D_plus = dg.basis.plus   # D^+, applied to f̃^-
    @unpack f_minus_plus_threaded, f_minus_threaded, f_plus_threaded = cache
    @unpack splitting, dissipation = volume_integral

    # "Array of structures" with all variables of a node in an `SVector`, as in Trixi.jl
    if nvariables(equations) == 1
        u_vectors = reshape(reinterpret(SVector{nvariables(equations), eltype(u)}, u),
                            nnodes(dg), nnodes(dg), nelements(dg, cache))
        du_vectors = reshape(reinterpret(SVector{nvariables(equations), eltype(du)},
                                         du),
                             nnodes(dg), nnodes(dg), nelements(dg, cache))
    else
        u_vectors = reinterpret(reshape, SVector{nvariables(equations), eltype(u)}, u)
        du_vectors = reinterpret(reshape, SVector{nvariables(equations), eltype(du)},
                                 du)
    end

    @threaded for element in eachelement(dg, cache)
        set_zero_element!(du, element)

        # f_minus_plus_element shares its storage with f_minus_element and f_plus_element
        f_minus_plus_element = f_minus_plus_threaded[Threads.threadid()]
        f_minus_element = f_minus_threaded[Threads.threadid()]
        f_plus_element = f_plus_threaded[Threads.threadid()]
        u_element = view(u_vectors, :, :, element)

        data = element_data(dissipation, u_element, element, equations, dg, cache)

        volume_terms_direction!(du_vectors, f_minus_plus_element, f_minus_element,
                                f_plus_element, u_element, data, Val(1), element,
                                D_minus, D_plus, splitting, dissipation,
                                equations, dg, cache)
        volume_terms_direction!(du_vectors, f_minus_plus_element, f_minus_element,
                                f_plus_element, u_element, data, Val(2), element,
                                D_minus, D_plus, splitting, dissipation,
                                equations, dg, cache)
    end

    return nothing
end

@inline function volume_terms_direction!(du_vectors, f_minus_plus_element,
                                         f_minus_element, f_plus_element, u_element,
                                         data, direction, element, D_minus, D_plus,
                                         splitting::Splitting, dissipation, equations,
                                         dg, cache) where {Splitting}
    split_fluxes!(f_minus_plus_element, dissipation, splitting, u_element, data,
                  direction, element, equations, dg, cache)

    for l in eachnode(dg)
        du_line = line_view(du_vectors, direction, l, element)
        mul!(du_line, D_minus, line_view(f_plus_element, direction, l),
             one(eltype(eltype(du_vectors))), one(eltype(eltype(du_vectors))))
        mul!(du_line, D_plus, line_view(f_minus_element, direction, l),
             one(eltype(eltype(du_vectors))), one(eltype(eltype(du_vectors))))
    end

    extra_dissipation!(du_vectors, dissipation, u_element, direction, element,
                       D_minus, D_plus, equations, dg, cache)
    return nothing
end

@inline extra_dissipation!(du_vectors, dissipation, args...) = nothing

# Split fluxes f̃± at all nodes of the element for direction `d`.

function split_fluxes!(f_minus_plus_element, ::DissipationOriginal,
                       splitting::Splitting,
                       u_element, data, ::Val{d}, element, equations, dg,
                       cache) where {d, Splitting}
    @unpack contravariant_vectors = cache.elements
    for j in eachnode(dg), i in eachnode(dg)
        Ja = get_contravariant_vector(d, contravariant_vectors, i, j, element)
        f_minus_plus_element[i, j] = splitting(u_element[i, j], Ja, equations)
    end
    return nothing
end

function split_fluxes!(f_minus_plus_element, ::DissipationElementScaled,
                       splitting::Splitting,
                       u_element, data, ::Val{d}, element, equations, dg,
                       cache) where {d, Splitting}
    @unpack contravariant_vectors = cache.elements
    scaling = Trixi.max_norm_contravariant_vectors(d, contravariant_vectors, dg,
                                                   element)
    for j in eachnode(dg), i in eachnode(dg)
        Ja = get_contravariant_vector(d, contravariant_vectors, i, j, element)
        f_minus, f_plus = splitting(u_element[i, j], Ja / scaling, equations)
        f_minus_plus_element[i, j] = (scaling * f_minus, scaling * f_plus)
    end
    return nothing
end

function split_fluxes!(f_minus_plus_element, ::DissipationHomogeneous,
                       splitting::Splitting,
                       u_element, data, ::Val{d}, element, equations, dg,
                       cache) where {d, Splitting}
    @unpack contravariant_vectors = cache.elements
    homogeneous = HomogeneousSplitting(splitting)
    for j in eachnode(dg), i in eachnode(dg)
        Ja = get_contravariant_vector(d, contravariant_vectors, i, j, element)
        f_minus_plus_element[i, j] = homogeneous(u_element[i, j], Ja, equations)
    end
    return nothing
end

# f±(u; n) ∓ g(ū; n) / 2 with g = f+ - f-
@inline function mean_corrected_splitting(splitting::Splitting, u, u_ref,
                                          normal_direction,
                                          equations) where {Splitting}
    f_minus, f_plus = splitting(u, normal_direction, equations)
    f_minus_ref, f_plus_ref = splitting(u_ref, normal_direction, equations)
    correction = 0.5f0 * (f_plus_ref - f_minus_ref)
    return f_minus + correction, f_plus - correction
end

function split_fluxes!(f_minus_plus_element,
                       dissipation::DissipationMeanCorrected{<:AbstractElementReferenceState},
                       splitting::Splitting, u_element, u_ref, ::Val{d}, element,
                       equations, dg,
                       cache) where {d, Splitting}
    @unpack contravariant_vectors = cache.elements
    homogeneous = HomogeneousSplitting(splitting)
    for j in eachnode(dg), i in eachnode(dg)
        Ja = get_contravariant_vector(d, contravariant_vectors, i, j, element)
        f_minus_plus_element[i, j] = mean_corrected_splitting(homogeneous,
                                                              u_element[i, j], u_ref,
                                                              Ja, equations)
    end
    return nothing
end

function split_fluxes!(f_minus_plus_element,
                       dissipation::DissipationMeanCorrected{<:AbstractLineReferenceState},
                       splitting::Splitting, u_element, data, direction::Val{d},
                       element,
                       equations, dg, cache) where {d, Splitting}
    @unpack contravariant_vectors = cache.elements
    homogeneous = HomogeneousSplitting(splitting)
    for l in eachnode(dg)
        u_ref = line_reference_state(dissipation.reference, u_element, direction, l,
                                     element, dg, cache)
        for k in eachnode(dg)
            i, j = line_node(direction, k, l)
            Ja = get_contravariant_vector(d, contravariant_vectors, i, j, element)
            f_minus_plus_element[i, j] = mean_corrected_splitting(homogeneous,
                                                                  u_element[i, j],
                                                                  u_ref, Ja, equations)
        end
    end
    return nothing
end

@inline function hybrid_splitting(splitting::Splitting, u, u_ref, normal_direction,
                                  scaling, equations) where {Splitting}
    f_minus, f_plus = mean_corrected_splitting(splitting, u, u_ref,
                                               normal_direction / scaling, equations)
    return scaling * f_minus, scaling * f_plus
end

function split_fluxes!(f_minus_plus_element,
                       dissipation::DissipationHybrid{<:AbstractElementReferenceState},
                       splitting::Splitting, u_element, u_ref, ::Val{d}, element,
                       equations, dg,
                       cache) where {d, Splitting}
    @unpack contravariant_vectors = cache.elements
    scaling = Trixi.max_norm_contravariant_vectors(d, contravariant_vectors, dg,
                                                   element)
    for j in eachnode(dg), i in eachnode(dg)
        Ja = get_contravariant_vector(d, contravariant_vectors, i, j, element)
        f_minus_plus_element[i, j] = hybrid_splitting(splitting, u_element[i, j], u_ref,
                                                      Ja, scaling, equations)
    end
    return nothing
end

function split_fluxes!(f_minus_plus_element,
                       dissipation::DissipationHybrid{<:AbstractLineReferenceState},
                       splitting::Splitting, u_element, data, direction::Val{d},
                       element,
                       equations, dg, cache) where {d, Splitting}
    @unpack contravariant_vectors = cache.elements
    scaling = Trixi.max_norm_contravariant_vectors(d, contravariant_vectors, dg,
                                                   element)
    for l in eachnode(dg)
        u_ref = line_reference_state(dissipation.reference, u_element, direction, l,
                                     element, dg, cache)
        for k in eachnode(dg)
            i, j = line_node(direction, k, l)
            Ja = get_contravariant_vector(d, contravariant_vectors, i, j, element)
            f_minus_plus_element[i, j] = hybrid_splitting(splitting, u_element[i, j],
                                                          u_ref, Ja, scaling, equations)
        end
    end
    return nothing
end

function split_fluxes!(f_minus_plus_element, ::DissipationLaxFriedrichsElement,
                       splitting::Splitting, u_element, lambda_max, ::Val{d}, element,
                       equations,
                       dg, cache) where {d, Splitting}
    @unpack contravariant_vectors = cache.elements
    scaling = Trixi.max_norm_contravariant_vectors(d, contravariant_vectors, dg,
                                                   element)
    factor = 0.5f0 * scaling * lambda_max
    for j in eachnode(dg), i in eachnode(dg)
        Ja = get_contravariant_vector(d, contravariant_vectors, i, j, element)
        u_node = u_element[i, j]
        f_half = 0.5f0 * flux(u_node, Ja, equations)
        f_minus_plus_element[i, j] = (f_half - factor * u_node,
                                      f_half + factor * u_node)
    end
    return nothing
end

@inline function max_norm_contravariant_vectors_line(d, contravariant_vectors,
                                                     direction,
                                                     l, element, dg)
    max_norm = zero(eltype(contravariant_vectors))
    for k in eachnode(dg)
        i, j = line_node(direction, k, l)
        Ja = get_contravariant_vector(d, contravariant_vectors, i, j, element)
        max_norm = max(max_norm, norm(Ja))
    end
    return max_norm
end

function split_fluxes!(f_minus_plus_element, ::DissipationLineScaled,
                       splitting::Splitting,
                       u_element, data, direction::Val{d}, element, equations, dg,
                       cache) where {d, Splitting}
    @unpack contravariant_vectors = cache.elements
    for l in eachnode(dg)
        scaling = max_norm_contravariant_vectors_line(d, contravariant_vectors,
                                                      direction, l, element, dg)
        for k in eachnode(dg)
            i, j = line_node(direction, k, l)
            Ja = get_contravariant_vector(d, contravariant_vectors, i, j, element)
            f_minus, f_plus = splitting(u_element[i, j], Ja / scaling, equations)
            f_minus_plus_element[i, j] = (scaling * f_minus, scaling * f_plus)
        end
    end
    return nothing
end

function split_fluxes!(f_minus_plus_element, ::DissipationLineFrozen,
                       splitting::Splitting,
                       u_element, data, direction::Val{d}, element, equations, dg,
                       cache) where {d, Splitting}
    @unpack contravariant_vectors = cache.elements
    weights = cache.upwind_variant_weights
    homogeneous = HomogeneousSplitting(splitting)
    for l in eachnode(dg)
        # n_* = Σ_k w_k Ja_k / Σ_k w_k
        i, j = line_node(direction, first(eachnode(dg)), l)
        normal_frozen = zero(get_contravariant_vector(d, contravariant_vectors, i, j,
                                                      element))
        for k in eachnode(dg)
            i, j = line_node(direction, k, l)
            Ja = get_contravariant_vector(d, contravariant_vectors, i, j, element)
            normal_frozen += weights[k] * Ja
        end
        normal_frozen = normal_frozen * cache.upwind_variant_inv_sum_weights

        for k in eachnode(dg)
            i, j = line_node(direction, k, l)
            Ja = get_contravariant_vector(d, contravariant_vectors, i, j, element)
            u_node = u_element[i, j]
            f_minus, f_plus = homogeneous(u_node, normal_frozen, equations)
            f_rest = 0.5f0 * flux(u_node, Ja - normal_frozen, equations)
            f_minus_plus_element[i, j] = (f_minus + f_rest, f_plus + f_rest)
        end
    end
    return nothing
end

function split_fluxes!(f_minus_plus_element, ::DissipationLineInterpolated,
                       splitting::Splitting,
                       u_element, data, direction::Val{d}, element, equations, dg,
                       cache) where {d, Splitting}
    @unpack contravariant_vectors = cache.elements
    theta = cache.upwind_variant_theta
    homogeneous = HomogeneousSplitting(splitting)
    for l in eachnode(dg)
        i, j = line_node(direction, first(eachnode(dg)), l)
        normal_left = get_contravariant_vector(d, contravariant_vectors, i, j, element)
        i, j = line_node(direction, last(eachnode(dg)), l)
        normal_right = get_contravariant_vector(d, contravariant_vectors, i, j, element)

        for k in eachnode(dg)
            i, j = line_node(direction, k, l)
            Ja = get_contravariant_vector(d, contravariant_vectors, i, j, element)
            u_node = u_element[i, j]
            f_minus_left, f_plus_left = homogeneous(u_node, normal_left, equations)
            f_minus_right, f_plus_right = homogeneous(u_node, normal_right, equations)
            gamma = (1 - theta[k]) * (f_plus_left - f_minus_left) +
                    theta[k] * (f_plus_right - f_minus_right)
            f_node = flux(u_node, Ja, equations)
            f_minus_plus_element[i, j] = (0.5f0 * (f_node - gamma),
                                          0.5f0 * (f_node + gamma))
        end
    end
    return nothing
end

# Central part only: f̃± = f / 2, so that D^- f̃^+ + D^+ f̃^- = D f
function split_fluxes!(f_minus_plus_element, ::DissipationSymmetrized,
                       splitting::Splitting,
                       u_element, data, ::Val{d}, element, equations, dg,
                       cache) where {d, Splitting}
    @unpack contravariant_vectors = cache.elements
    for j in eachnode(dg), i in eachnode(dg)
        Ja = get_contravariant_vector(d, contravariant_vectors, i, j, element)
        f_half = 0.5f0 * flux(u_element[i, j], Ja, equations)
        f_minus_plus_element[i, j] = (f_half, f_half)
    end
    return nothing
end

# P β K β P (λ u) on every grid line
function extra_dissipation!(du_vectors, ::DissipationSymmetrized, u_element,
                            direction::Val{d}, element, D_minus, D_plus, equations, dg,
                            cache) where {d}
    @unpack contravariant_vectors = cache.elements
    weights = cache.upwind_variant_weights
    inv_sum_weights = cache.upwind_variant_inv_sum_weights
    v = cache.upwind_variant_line1_threaded[Threads.threadid()]
    Kv = cache.upwind_variant_line2_threaded[Threads.threadid()]

    for l in eachnode(dg)
        # v = β P (λ u)
        mean_ = zero(eltype(v))
        for k in eachnode(dg)
            i, j = line_node(direction, k, l)
            u_node = u_element[i, j]
            v[k] = lax_friedrichs_speed(u_node, equations) * u_node
            mean_ += weights[k] * v[k]
        end
        mean_ = mean_ * inv_sum_weights
        for k in eachnode(dg)
            i, j = line_node(direction, k, l)
            Ja = get_contravariant_vector(d, contravariant_vectors, i, j, element)
            v[k] = sqrt(norm(Ja)) * (v[k] - mean_)
        end

        # Kv = (D^- v - D^+ v) = 2 K v
        mul!(Kv, D_minus, v)
        mul!(Kv, D_plus, v, -one(eltype(eltype(Kv))), one(eltype(eltype(Kv))))

        # P β K v
        mean_ = zero(eltype(v))
        for k in eachnode(dg)
            i, j = line_node(direction, k, l)
            Ja = get_contravariant_vector(d, contravariant_vectors, i, j, element)
            Kv[k] = (0.5f0 * sqrt(norm(Ja))) * Kv[k]
            mean_ += weights[k] * Kv[k]
        end
        mean_ = mean_ * inv_sum_weights
        for k in eachnode(dg)
            i, j = line_node(direction, k, l)
            du_vectors[i, j, element] += Kv[k] - mean_
        end
    end
    return nothing
end

# γ = a b / 2 in f̃±, giving K(a b) / 2
function split_fluxes!(f_minus_plus_element, ::DissipationTwoPoint,
                       splitting::Splitting,
                       u_element, data, ::Val{d}, element, equations, dg,
                       cache) where {d, Splitting}
    @unpack contravariant_vectors = cache.elements
    for j in eachnode(dg), i in eachnode(dg)
        Ja = get_contravariant_vector(d, contravariant_vectors, i, j, element)
        u_node = u_element[i, j]
        f_node = flux(u_node, Ja, equations)
        gamma = (0.5f0 * norm(Ja) * lax_friedrichs_speed(u_node, equations)) * u_node
        f_minus_plus_element[i, j] = (0.5f0 * (f_node - gamma),
                                      0.5f0 * (f_node + gamma))
    end
    return nothing
end

# (a K b - b K a) / 2 on every grid line
function extra_dissipation!(du_vectors, ::DissipationTwoPoint, u_element,
                            direction::Val{d}, element, D_minus, D_plus, equations, dg,
                            cache) where {d}
    @unpack contravariant_vectors = cache.elements
    K_contravariant = cache.upwind_variant_K_contravariant
    b = cache.upwind_variant_line1_threaded[Threads.threadid()]
    Kb = cache.upwind_variant_line2_threaded[Threads.threadid()]

    for l in eachnode(dg)
        for k in eachnode(dg)
            i, j = line_node(direction, k, l)
            u_node = u_element[i, j]
            b[k] = lax_friedrichs_speed(u_node, equations) * u_node
        end

        # Kb = (D^- b - D^+ b) = 2 K b
        mul!(Kb, D_minus, b)
        mul!(Kb, D_plus, b, -one(eltype(eltype(Kb))), one(eltype(eltype(Kb))))

        for k in eachnode(dg)
            i, j = line_node(direction, k, l)
            Ja = get_contravariant_vector(d, contravariant_vectors, i, j, element)
            du_vectors[i, j, element] += (0.25f0 * norm(Ja)) * Kb[k] -
                                         (0.5f0 * K_contravariant[i, j, d, element]) *
                                         b[k]
        end
    end
    return nothing
end
end # @muladd


#####################################################################
# Variants, splittings, operators, and semidiscretizations

const EQUATIONS = CompressibleEulerEquations2D(1.4)

const LF, VH, DT = splitting_lax_friedrichs, splitting_vanleer_haenel,
                   splitting_drikakis_tsangaris
splitting_name(s) = s === LF ? "LF" : s === VH ? "VH" : s === DT ? "DT" : string(s)
splitting_label(s) = s === LF ? "Lax–Friedrichs" : s === VH ? "van Leer–Hänel" :
                     s === DT ? "Drikakis–Tsangaris" : string(s)

# Short names in file names, tables, and figures: M2017 = Mattsson (2017), MNW2027 =
# Mattsson, Niemelä, Winters, J. Comput. Phys. 568 (2027), `MattssonNiemeläWinters2026` in
# SummationByPartsOperators.jl.
const OPERATORS = (Mattsson2017, MattssonNiemeläWinters2026)
operator_name(op) = op === Mattsson2017 ? "M2017" :
                    op === MattssonNiemeläWinters2026 ? "MNW2027" : string(op)
operator_label(op) = op === Mattsson2017 ? "Mattsson (2017)" :
                     op === MattssonNiemeläWinters2026 ?
                     "Mattsson, Niemelä, Winters (2027)" : string(op)

# Upwind SBP operators D^± on the reference element [-1, 1] with `num_nodes` nodes
function upwind_operator(operator, accuracy_order, num_nodes)
    return upwind_operators(operator; derivative_order = 1, accuracy_order,
                            xmin = -1.0, xmax = 1.0, N = num_nodes)
end

const REFERENCE_STATES = ("arith" => ReferenceArithmeticMean(),
                          "elem-ref" => ReferenceElementMean(),
                          "elem-phys" => ReferenceElementMeanPhysical(),
                          "line-ref" => ReferenceLineMean(),
                          "line-phys" => ReferenceLineMeanPhysical())

# All dissipation variants (name => dissipation)
const VARIANTS = ["original" => DissipationOriginal(),
    "element-scaled" => DissipationElementScaled(),
    "homogeneous" => DissipationHomogeneous(),
    ["mean-corr(" * r * ")" => DissipationMeanCorrected(R)
     for (r, R) in REFERENCE_STATES]...,
    "LF-element" => DissipationLaxFriedrichsElement(),
    ["hybrid(" * r * ")" => DissipationHybrid(R)
     for (r, R) in REFERENCE_STATES]...,
    "line-scaled" => DissipationLineScaled(),
    "line-frozen" => DissipationLineFrozen(),
    "line-interp" => DissipationLineInterpolated(),
    "symmetrized" => DissipationSymmetrized(),
    "two-point" => DissipationTwoPoint()]

const VARIANT_NAMES = first.(VARIANTS)

# Dissipation variants of the paper (default of the commands)
const MAIN_VARIANTS = ("original", "element-scaled", "line-frozen", "mean-corr(elem-ref)")

variant_label(name) = name == "mean-corr(elem-ref)" ? "mean-corrected" : name

const MARKERS = (:circle, :rect, :utriangle, :diamond, :dtriangle, :xcross)

function dissipation_variant(name)
    for (n, d) in VARIANTS
        n == name && return d
    end
    throw(ArgumentError("unknown variant \"$name\"; known variants: " *
                        join(VARIANT_NAMES, ", ")))
end

supports(dissipation, splitting) = true
supports(::LaxFriedrichsOnly, splitting) = splitting === LF

surface_flux(::DissipationOriginal, splitting) = FluxUpwindUnnormalized(splitting)
surface_flux(dissipation, splitting) = FluxUpwind(splitting)

function variant_solver(dissipation, splitting, D)
    return FDSBP(D;
                 surface_integral = SurfaceIntegralStrongForm(surface_flux(dissipation,
                                                                           splitting)),
                 volume_integral = VolumeIntegralUpwindVariant(splitting, dissipation))
end

periodic_mesh(file) = UnstructuredMesh2D(file; periodicity = true)

function periodic_semi(mesh, solver; initial_condition, source_terms = nothing)
    return SemidiscretizationHyperbolic(mesh, EQUATIONS, initial_condition, solver;
                                        source_terms,
                                        boundary_conditions = boundary_condition_periodic)
end

# Fail fast on tangled meshes: Trixi.jl does not check the sign of the Jacobian
function check_jacobian(semi)
    J_min = minimum(inv, semi.cache.elements.inverse_jacobian)
    J_min > 0 || error("non-positive Jacobian (min J = $J_min)")
    return semi
end

function rhs(semi, u)
    du = similar(u)
    Trixi.rhs_hyperbolic!(du, u, semi, 0.0)
    return du
end

# The ODE vector `u` of `semi` as an array (variable, node indices..., element), with the size
# and values of `Trixi.wrap_array(u, semi)`. A `reshape` of `u` references `u`, so the GC keeps
# `u` alive while the result is in use. `Trixi.wrap_array` returns a pointer-based array that
# does not reference `u`; reading it after `u` has been collected (e.g. a temporary such as
# `du - du_exact`) returns invalid data.
function nodal_array(u, semi)
    mesh, equations, solver, cache = Trixi.mesh_equations_solver_cache(semi)
    return reshape(u, Trixi.nvariables(equations),
                   ntuple(_ -> Trixi.nnodes(solver), ndims(mesh))...,
                   Trixi.nelements(solver, cache))
end

# Set all nodal values of the ODE vector `u` of `semi` to the state `c`
function set_constant!(u, semi, c)
    w = nodal_array(u, semi)
    for I in CartesianIndices(axes(w)[2:end]), v in axes(w, 1)
        w[v, I] = c[v]
    end
    return u
end

# Errors of all conserved variables: the maximum over all nodes and variables of
# |u - u_exact|, and the discrete L2 norm sqrt(Σ_e Σ_ij w_i w_j J_ij |u_ij - u_exact,ij|²)
# with the Euclidean norm |·| over the four conserved variables (SBP quadrature in
# physical space)
function error_norms(semi, u, u_exact)
    w = diag(mass_matrix(semi.solver.basis))
    d = nodal_array(u - u_exact, semi)
    (; inverse_jacobian) = semi.cache.elements
    err_l2 = 0.0
    for e in axes(d, 4), j in axes(d, 3), i in axes(d, 2)
        err_l2 += w[i] * w[j] / inverse_jacobian[i, j, e] * sum(abs2, view(d, :, i, j, e))
    end
    return maximum(abs, d), sqrt(err_l2)
end

# Experimental order of convergence for elements of size proportional to 1 / ns
function compute_eoc(ns, errors)
    ns = collect(ns) # tuples do not support `eachindex` together with arrays
    eoc = similar(errors)
    eoc[begin] = NaN # no EOC defined for the first grid
    for idx in Iterators.drop(eachindex(errors, ns, eoc), 1)
        eoc[idx] = -(log(errors[idx] / errors[idx - 1]) /
                     log(ns[idx] / ns[idx - 1]))
    end
    return eoc
end

# Values with the EOC in parentheses, e.g. "1.0e-3 2.5e-4 ( 2.00)"
function format_sequence(ns, values)
    eoc = compute_eoc(ns, values)
    s = @sprintf("%.2e", first(values))
    for idx in Iterators.drop(eachindex(values, eoc), 1)
        s *= @sprintf(" %.2e (%5.2f)", values[idx], eoc[idx])
    end
    return s
end

# Plain text tables of results: lines "# <key> = <value>" with the run parameters (including
# the Trixi.jl version, added by `write_data`), then one line of column names and one line
# per row; the entries are separated by spaces and contain none.
parameter_string(value) = value isa Union{Tuple, AbstractVector} ? join(string.(value), ",") :
                          string(value)

function write_data(filename, parameters, columns, rows)
    mkpath(dirname(filename))
    open(filename, "w") do io
        for (key, value) in pairs((; parameters..., trixi_version = pkgversion(Trixi)))
            println(io, "# ", key, " = ", parameter_string(value))
        end
        println(io, join(columns, " "))
        for row in rows
            length(row) == length(columns) ||
                throw(DimensionMismatch("row $row does not match the columns $columns"))
            all(x -> !occursin(' ', string(x)), row) ||
                throw(ArgumentError("entries must not contain spaces: $row"))
            println(io, join(row, " "))
        end
    end
    return filename
end

# Rows of a table written by `write_data` as `Dict`s from column names to strings. Fails if
# the file is missing, if a parameter of `parameters` differs from the stored one, or if the
# file was written with another version of Trixi.jl.
function read_data(filename; parameters = (;))
    isfile(filename) ||
        throw(ArgumentError("data file not found: $filename; run the experiment first"))
    stored = Dict{String, String}()
    lines = String[]
    for line in readlines(filename)
        m = match(r"^# (\w+) = (.*)$", line)
        if m !== nothing
            stored[m[1]] = m[2]
        elseif !isempty(strip(line))
            push!(lines, line)
        end
    end
    for (key, value) in pairs((; parameters..., trixi_version = pkgversion(Trixi)))
        expected = parameter_string(value)
        got = get(stored, string(key), "<missing>")
        got == expected ||
            error("parameter $key of $filename is $got, expected $expected")
    end
    columns = split(first(lines))
    rows = map(Iterators.drop(lines, 1)) do line
        entries = split(line)
        length(entries) == length(columns) ||
            error("line \"$line\" of $filename does not match the columns $columns")
        Dict(zip(columns, entries))
    end
    return rows
end

# The single row of a result file of one configuration
function read_row(filename; parameters = (;))
    rows = read_data(filename; parameters)
    length(rows) == 1 || error("$filename has $(length(rows)) rows, expected one")
    return only(rows)
end

# Fail before any computation if one of the result files exists, unless `overwrite = true`
function check_new_files(files, overwrite)
    overwrite && return nothing
    existing = filter(isfile, files)
    isempty(existing) ||
        throw(ArgumentError("result files exist already; pass `overwrite = true` to replace " *
                            "them, or choose another `datadir`: " * join(existing, ", ")))
    allunique(files) || error("several configurations share a result file")
    return nothing
end

# File name component of a variant name, e.g. "mean-corr_elem-ref" for "mean-corr(elem-ref)"
file_component(name) = replace(name, "(" => "_", ")" => "")


#####################################################################
# Periodic meshes from an analytic mapping
#
# Element (i, j) of an n x n mesh is the image of the global reference square
# [(i - 1) / n, i / n] x [(j - 1) / n, j / n] under a mapping Φ(s, t) of the unit square with
# Φ(1, t) = Φ(0, t) + (L, 0) and Φ(s, 1) = Φ(s, 0) + (0, L), so that the mesh is periodic on
# [0, L]^2 shifted by Φ(0, 0). Every side is written to an ISM-V2 mesh file of
# `UnstructuredMesh2D` as a curve, interpolated at `polydeg + 1` Chebyshev-Gauss-Lobatto
# nodes; Trixi.jl fills the element interior by transfinite interpolation of the four sides.
# Side orientation (Trixi.jl, `transfinite_quad_map`): 1 bottom (ξ from -1 to 1),
# 2 right (η), 3 top (ξ), 4 left (η).

const L_DOMAIN = 2.0

cgl_nodes(polydeg) = [-cospi(k / polydeg) for k in 0:polydeg]

function check_periodic_sides(Φ, n, polydeg)
    tol = 1.0e-12 * L_DOMAIN
    for k in 0:(n * polydeg)
        r = k / (n * polydeg)
        dx = Φ(1, r) - Φ(0, r) - SVector(L_DOMAIN, 0)
        dy = Φ(r, 1) - Φ(r, 0) - SVector(0, L_DOMAIN)
        maximum(abs, dx) <= tol && maximum(abs, dy) <= tol ||
            throw(ArgumentError("mapping not periodic on the boundary at r = $r: " *
                                "Φ(1, r) - Φ(0, r) - (L, 0) = $dx, " *
                                "Φ(r, 1) - Φ(r, 0) - (0, L) = $dy"))
    end
    return nothing
end

function write_mapped_mesh(file, n, Φ; polydeg = 8)
    check_periodic_sides(Φ, n, polydeg)
    id(i, j) = i + (j - 1) * (n + 1)
    vertex(i, j) = Φ((i - 1) / n, (j - 1) / n)
    nodes = [vertex(i, j) for j in 1:(n + 1) for i in 1:(n + 1)]
    elems = [(i, j, [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)])
             for j in 1:n for i in 1:n]
    side(c, s) = s == 1 ? (c[1], c[2]) :
                 s == 2 ? (c[2], c[3]) :
                 s == 3 ? (c[4], c[3]) : (c[1], c[4])
    edges = Dict{Tuple{Int, Int}, Vector{Any}}()
    order = Tuple{Int, Int}[]
    for (e, (_, _, c)) in enumerate(elems), s in 1:4
        a, b = side(c, s)
        k = minmax(a, b)
        haskey(edges, k) || push!(order, k)
        push!(get!(edges, k, []), (e, s, a, b))
    end
    ξ = cgl_nodes(polydeg)
    # side s of element (i, j) at the local coordinate r in [-1, 1]
    function curve_point(i, j, s, r)
        σ = (1 + r) / 2
        s == 1 && return Φ((i - 1 + σ) / n, (j - 1) / n)
        s == 2 && return Φ(i / n, (j - 1 + σ) / n)
        s == 3 && return Φ((i - 1 + σ) / n, j / n)
        return Φ((i - 1) / n, (j - 1 + σ) / n)
    end
    names = ("Bottom", "Right", "Top", "Left")
    open(file, "w") do io
        println(io, "ISM-V2")
        println(io, length(nodes), " ", length(order), " ", length(elems), " ", polydeg)
        foreach(x -> println(io, repr(x[1]), " ", repr(x[2]), " 0.0"), nodes)
        for k in order
            v = edges[k]
            (e, s, a, b) = v[1]
            if length(v) == 1
                println(io, "$a $b $e 0 $s 0")
            else
                (e2, s2, a2, b2) = v[2]
                println(io, "$a $b $e $e2 $s ", a2 == a ? s2 : -s2)
            end
        end
        for (i, j, c) in elems
            println(io, join(c, " "))
            println(io, "1 1 1 1")
            for s in 1:4, r in ξ
                x = curve_point(i, j, s, r)
                println(io, repr(x[1]), " ", repr(x[2]), " 0.0")
            end
            println(io,
                    join([length(edges[minmax(side(c, s)...)]) == 1 ? names[s] :
                          "---" for s in 1:4], " "))
        end
    end
    return file
end

# Refinement families on [0, L]^2.
# S: one fixed smooth periodic mapping for all n, mildly curved.
# W: one fixed strongly curved mapping for all n: the warped mapping of the Trixi.jl examples
#    (e.g. examples/structured_2d_dgsem/elixir_euler_free_stream.jl), scaled from [0, 3]^2 to
#    [0, L]^2. Its periodic extension is only continuous across the domain boundary, which
#    always lies on element boundaries. Needs n >= 8: the transfinite interpolation of the
#    sides gives tangled elements for n = 2 and nearly degenerate ones for n = 4.
# F: fixed curved element shapes, scaled with the element size: the perturbation has the
#    period 2 / n (two elements) in the global reference coordinates, n even. With a period
#    of one element, opposite sides would be translates of each other, and the transfinite
#    interpolation would make Ja^d linear along the direction-d grid lines.
# Fb: fixed bilinear (straight-sided, non-affine) shape pattern repeating every 2 x 2
#     elements, scaled with the element size; written with straight curves.
# affine: parallelograms of fixed shape (see `mapping_affine`).
const EPS_S = 0.05
const EPS_F = 0.08
const EPS_FB = 0.15

function mapping_S(s, t)
    x = s + EPS_S * sinpi(2 * s) * sinpi(2 * t) + 0.5 * EPS_S * sinpi(2 * (s + t))
    y = t - 0.6 * EPS_S * sinpi(2 * s) * sinpi(2 * t) + 0.5 * EPS_S * cospi(2 * (s - t))
    return SVector(L_DOMAIN * x, L_DOMAIN * y)
end

function mapping_W(s, t)
    xi, eta = 3 * s, 3 * t
    y = eta + 3 / 8 * (cos(1.5 * pi * (2 * xi - 3) / 3) * cos(0.5 * pi * (2 * eta - 3) / 3))
    x = xi + 3 / 8 * (cos(0.5 * pi * (2 * xi - 3) / 3) * cos(2 * pi * (2 * y - 3) / 3))
    return (L_DOMAIN / 3) * SVector(x, y)
end

function mapping_F(n)
    iseven(n) || throw(ArgumentError("the family F needs an even n, got n = $n"))
    return function (s, t)
        x = s + EPS_F / n * sinpi(n * (s + t))
        y = t + EPS_F / n * sinpi(n * (s - t))
        return SVector(L_DOMAIN * x, L_DOMAIN * y)
    end
end

# Vertex displacement ±EPS_FB / n in the pattern (-1)^(i + j) along (1, 0.6); bilinear
# interpolation in between, so every side is straight
function mapping_Fb(n)
    function displacement(i, j)
        return iseven(i + j) ? EPS_FB / n * SVector(1.0, 0.6) :
               -EPS_FB / n * SVector(1.0, 0.6)
    end
    iseven(n) || throw(ArgumentError("the family Fb needs an even n, got n = $n"))
    return function (s, t)
        a, b = s * n, t * n
        i, j = floor(Int, a), floor(Int, b)
        # points on the right/top boundary of an element belong to the next element: the
        # bilinear interpolant is continuous, so either side gives the same value
        α, β = a - i, b - j
        d = (1 - α) * (1 - β) * displacement(i, j) + α * (1 - β) * displacement(i + 1, j) +
            (1 - α) * β * displacement(i, j + 1) + α * β * displacement(i + 1, j + 1)
        return L_DOMAIN * (SVector(s, t) + d)
    end
end

# Parallelograms: shear ±0.3 alternating between element rows (zigzag in t), so each element
# is affine and the mesh is periodic (n even)
function mapping_affine(n)
    iseven(n) || throw(ArgumentError("the affine family needs an even n, got n = $n"))
    zigzag(b) = (r = mod(b, 2); r <= 1 ? r : 2 - r)
    return (s, t) -> L_DOMAIN * SVector(s + 0.3 / n * zigzag(n * t), t)
end

# Mapping of the n x n mesh of a refinement family
function family_mapping(family, n)
    family == "S" && return mapping_S
    if family == "W"
        n >= 8 || throw(ArgumentError("the family W needs n >= 8, got n = $n"))
        return mapping_W
    end
    family == "F" && return mapping_F(n)
    family == "Fb" && return mapping_Fb(n)
    family == "affine" && return mapping_affine(n)
    throw(ArgumentError("unknown mesh family $family"))
end

function family_mesh_file(family, n; polydeg = 8)
    Φ = family_mapping(family, n)
    return write_mapped_mesh(joinpath(MESHDIR, "$(family)_n$(n)_p$(polydeg).mesh"),
                             n, Φ; polydeg)
end

# Mesh of family S with all coordinates multiplied by `scale` (unit of length); node and
# curve-point lines of the mesh file are the lines with exactly three fields
function scaled_S_mesh_file(n, scale; polydeg = 8)
    src = family_mesh_file("S", n; polydeg)
    file = joinpath(MESHDIR, "S_n$(n)_p$(polydeg)_scale$(scale).mesh")
    open(file, "w") do io
        for line in eachline(src)
            f = split(line)
            if length(f) == 3
                println(io, join((repr(scale * parse(Float64, f[1])),
                                  repr(scale * parse(Float64, f[2])), f[3]), " "))
            else
                println(io, line)
            end
        end
    end
    return file
end

# Mesh of family `family` with n x n elements mapped from [0, L]^2 to [-10, 10]^2
# (x -> 10 (x - 1)), the domain of the Kelvin-Helmholtz instability; `name` is, e.g., "W16"
function khi_family_mesh_file(name; polydeg = 8)
    m = match(r"^([A-Za-z]+)(\d+)$", name)
    m === nothing && throw(ArgumentError("mesh name \"$name\" is not of the form <family><n>"))
    family, n = String(m[1]), parse(Int, m[2])
    src = family_mesh_file(family, n; polydeg)
    file = joinpath(MESHDIR, "$(family)_n$(n)_p$(polydeg)_khi.mesh")
    open(file, "w") do io
        for line in eachline(src)
            f = split(line)
            if length(f) == 3
                x, y = parse(Float64, f[1]), parse(Float64, f[2])
                println(io, repr(10 * (x - 1)), " ", repr(10 * (y - 1)), " ", f[3])
            else
                println(io, line)
            end
        end
    end
    return file
end

# Mesh of n x n straight-sided quadrilaterals with the vertices `pos(i, j)`, i, j = 1, ..., n + 1,
# and boundary names `names` of the sides 1-4 (bottom, right, top, left). The local
# coordinate axes of element e are turned by `turn(e)` multiples of 90 degrees.
function write_quad_mesh(file, n, pos; turn = e -> 0,
                         names = ("Bottom", "Right", "Top", "Left"))
    id(i, j) = i + (j - 1) * (n + 1)
    nodes = [pos(i, j) for j in 1:(n + 1) for i in 1:(n + 1)]
    elems = [circshift([id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)],
                       -turn(i + (j - 1) * n)) for j in 1:n for i in 1:n]
    side(c, s) = s == 1 ? (c[1], c[2]) :
                 s == 2 ? (c[2], c[3]) :
                 s == 3 ? (c[4], c[3]) : (c[1], c[4])
    edges = Dict{Tuple{Int, Int}, Vector{Any}}()
    order = Tuple{Int, Int}[]
    for (e, c) in enumerate(elems), s in 1:4
        a, b = side(c, s)
        k = minmax(a, b)
        haskey(edges, k) || push!(order, k)
        push!(get!(edges, k, []), (e, s, a, b))
    end
    open(file, "w") do io
        println(io, "ISM-V2")
        println(io, length(nodes), " ", length(order), " ", length(elems), " 1")
        foreach(x -> println(io, x[1], " ", x[2], " 0.0"), nodes)
        for k in order
            v = edges[k]
            (e, s, a, b) = v[1]
            if length(v) == 1
                println(io, "$a $b $e 0 $s 0")
            else
                (e2, s2, a2, b2) = v[2]
                println(io, "$a $b $e $e2 $s ", a2 == a ? s2 : -s2)
            end
        end
        for c in elems
            println(io, join(c, " "))
            println(io, "0 0 0 0")
            println(io,
                    join([length(edges[minmax(side(c, s)...)]) == 1 ? names[s] :
                          "---" for s in 1:4], " "))
        end
    end
    return file
end


#####################################################################
# Smooth periodic states, manufactured solution, and free stream

# Smooth subsonic state, periodic on [0, L_DOMAIN]^2 shifted arbitrarily (L_DOMAIN = 2, so
# sinpi/cospi with integer coefficients); |v| <= sqrt(0.5^2 + 0.3^2) ≈ 0.58, sound speed
# between 0.92 and 1.55, Mach number at most 0.52, v1 >= 0.1 (no stagnation points)
function prim_periodic(x)
    return SVector(1 + 0.3 * sinpi(x[1] + x[2]),
                   0.3 + 0.2 * sinpi(x[2]),
                   -0.1 + 0.2 * cospi(x[1]),
                   1 + 0.2 * cospi(x[1] - x[2]))
end
initial_condition_periodic(x, t, equations) = prim2cons(prim_periodic(x), equations)

# Moving free stream with Mach number 0.5 (primitive variables)
const FREE_STREAM = SVector(1.0, 0.5 * sqrt(1.4) * cospi(1 / 6),
                            0.5 * sqrt(1.4) * sinpi(1 / 6), 1.0)

# Manufactured solution u(x, t) = prim2cons(prim_periodic(x - t c0))
const C0 = SVector(0.4, 0.2)

function manufactured_solution(x, t, equations, c0 = C0)
    return prim2cons(prim_periodic(x - t * c0), equations)
end

# Source s(x, t) = u_t + div f(u) = s0(x - t c0), s0(y) = -J_U(y) c0 + sum_d d f_d(U(y)) / dy_d
struct ManufacturedSource{T}
    c0::SVector{2, T}
end
function (src::ManufacturedSource)(u, x, t, equations)
    y = x - t * src.c0
    U(z) = prim2cons(prim_periodic(z), equations)
    f1(z) = flux(U(z), 1, equations)
    f2(z) = flux(U(z), 2, equations)
    J1 = ForwardDiff.jacobian(f1, y)
    J2 = ForwardDiff.jacobian(f2, y)
    JU = ForwardDiff.jacobian(U, y)
    return SVector{4}(-JU * src.c0 + J1[:, 1] + J2[:, 2])
end

function manufactured_semi(family, n, solver; c0 = C0, polydeg = 8)
    mesh = periodic_mesh(family_mesh_file(family, n; polydeg))
    ic(x, t, equations) = manufactured_solution(x, t, equations, c0)
    semi = periodic_semi(mesh, solver; initial_condition = ic,
                         source_terms = ManufacturedSource(c0))
    return check_jacobian(semi)
end

# One run of the manufactured solution to `t_end` with an adaptive RDPK3SpFSAL49.
# `calck = true` is required: with `calck = false` (the default for `save_everystep = false`,
# `dense = false`, and no callbacks), OrdinaryDiffEqLowStorageRK v3.4.1 aliases the cache
# entries `fsalfirst` and `k` of this method, and the retry after a rejected step starts
# from f(u) of the rejected step (see SciML/OrdinaryDiffEq.jl#5360).
# The `PIDController` of OrdinaryDiffEqCore v4.21.0 turns a non-finite error estimate into a
# NaN step size (see SciML/OrdinaryDiffEq.jl#5364). Hence, steps with a non-finite state are
# rejected by `isoutofdomain` and retried with a smaller step, and the controller (the
# default gains of RDPK3SpFSAL49) has `retry_cap = 0.81`, which retries a step with a
# non-finite error estimate (but finite state) with 0.81 times the step size. Since steps
# are rejected only if the predicted factor is below `accept_safety = 0.81`, the cap does
# not change steps with finite error estimates.
# `dt0 = nothing` uses the initial step size heuristic.
function manufactured_solution_run(family, n, solver; t_end = 0.5, tol = 1.0e-10,
                                   c0 = C0, dt0 = nothing)
    semi = manufactured_semi(family, n, solver; c0)
    ode = semidiscretize(semi, (0.0, t_end))
    kw = dt0 === nothing ? (;) : (; dt = dt0)
    sol = solve(ode, RDPK3SpFSAL49(); abstol = tol, reltol = tol,
                save_everystep = false, dense = false, calck = true,
                controller = PIDController(0.38, -0.18, 0.01; retry_cap = 0.81),
                isoutofdomain = (u, p, t) -> any(!isfinite, u), kw...)
    sol.retcode == ReturnCode.Success ||
        error("time integration failed: retcode = $(sol.retcode) at t = $(sol.t[end]) ",
              "after $(sol.stats.nf) RHS evaluations")
    u_exact = Trixi.compute_coefficients(t_end, semi)
    e_max, e_l2 = error_norms(semi, sol.u[end], u_exact)
    st = sol.stats
    return (; e_max, e_l2, nf = st.nf, naccept = st.naccept, nreject = st.nreject)
end


#####################################################################
# Spectral radius of the Jacobian of the semidiscretization

const Dual1 = ForwardDiff.Dual{Nothing, Float64, 1}

# Operator v -> J v for the Jacobian J of the RHS at u0, by forward-mode AD
# (one dual partial per call)
function jacobian_operator(semi, u0)
    semi_d = Trixi.remake(semi, uEltype = Dual1)
    u_d = Vector{Dual1}(undef, length(u0))
    du_d = similar(u_d)
    function jvp(v)
        for i in eachindex(u0, v, u_d)
            u_d[i] = Dual1(u0[i], ForwardDiff.Partials((v[i],)))
        end
        Trixi.rhs_hyperbolic!(du_d, u_d, semi_d, 0.0)
        return [ForwardDiff.partials(x, 1) for x in du_d]
    end
    return jvp
end

# Eigenvalue of largest modulus by the Arnoldi method. A run without converged eigenvalues
# is repeated once (with a note on stdout) from the same start vector with
# `retry_krylovdim` and `retry_maxiter`; this is needed at the free stream on the affine
# mesh with 8 x 8 elements (MNW2027, original, LF), where the residuals stall at 1e-6 with
# Krylov dimension 60. Fails if the repeated run does not converge either.
function largest_eigenvalue(jvp, num_dofs; krylovdim = 60, maxiter = 100, tol = 1.0e-8,
                            howmany = 3, seed = 1, retry_krylovdim = 150,
                            retry_maxiter = 400)
    x0 = randn!(Xoshiro(seed), zeros(num_dofs))
    vals, vecs, info = KrylovKit.eigsolve(jvp, x0, howmany, :LM; krylovdim, maxiter, tol,
                                          verbosity = 0)
    if info.converged < 1
        println("# Arnoldi run with krylovdim = $krylovdim, maxiter = $maxiter, seed = ",
                "$seed not converged (residuals ",
                join((@sprintf("%.2e", r) for r in info.normres), ", "),
                "); repeated with krylovdim = $retry_krylovdim, maxiter = $retry_maxiter")
        flush(stdout)
        vals, vecs, info = KrylovKit.eigsolve(jvp, x0, howmany, :LM;
                                              krylovdim = retry_krylovdim,
                                              maxiter = retry_maxiter, tol, verbosity = 0)
    end
    info.converged >= 1 || error("eigsolve did not converge: $info")
    # vals is sorted by modulus; the first one is the largest of the converged group
    all(abs(vals[k]) <= abs(vals[begin]) * (1 + 1.0e-12)
        for k in firstindex(vals):(firstindex(vals) + info.converged - 1)) ||
        error("eigenvalues not sorted by modulus")
    return (; rho = abs(vals[begin]), converged = info.converged,
            normres = info.normres[begin])
end

# Spectral radius of the Jacobian at the free stream ("fs") or at the initial condition of
# `semi` ("smooth" for the smooth periodic state)
function spectral_radius_jacobian(semi, state)
    u0 = Trixi.compute_coefficients(0.0, semi)
    if state == "fs"
        set_constant!(u0, semi, prim2cons(FREE_STREAM, EQUATIONS))
    elseif state != "smooth"
        throw(ArgumentError("unknown state \"$state\""))
    end
    return spectral_radius_jacobian_at(semi, u0)
end

# Spectral radius of the Jacobian at the state u0, with a second Arnoldi run from another
# start vector and with another Krylov dimension as a check (on meshes with at most 100_000
# degrees of freedom)
function spectral_radius_jacobian_at(semi, u0)
    jvp = jacobian_operator(semi, u0)
    r = largest_eigenvalue(jvp, length(u0))
    rel_diff = if length(u0) <= 100_000
        r2 = largest_eigenvalue(jvp, length(u0); krylovdim = 100, seed = 2)
        abs(r.rho - r2.rho) / r.rho
    else
        NaN
    end
    return (; r..., rel_diff)
end


#####################################################################
# Kelvin-Helmholtz instability and isentropic vortex on the warped mesh

# SSPRK43 with a PID step size controller; steps with non-finite stage values are rejected
# by `isoutofdomain` and retried with a smaller step (the `PIDController` of
# OrdinaryDiffEqCore v4.21.0 turns a non-finite error estimate into a NaN step size; see
# SciML/OrdinaryDiffEq.jl#5364). A loss of positivity gives non-finite values (no
# exception), so the integrator stops with a return code other than `Success`; the caller
# reports it with the final time. The integrator's warnings about such runs are shown only
# with `warnings = true`. Exceptions are not caught.
function solve_ssprk43(semi, T; tol = 1.0e-6, warnings = false)
    integrator = init(semidiscretize(semi, (0.0, T)), SSPRK43();
                      abstol = tol, reltol = tol,
                      controller = PIDController(0.55, -0.27, 0.05),
                      isoutofdomain = (u, p, t) -> any(!isfinite, u),
                      save_everystep = false, maxiters = 5_000_000)
    logger = ConsoleLogger(stderr, warnings ? Logging.Warn : Logging.Error)
    with_logger(() -> solve!(integrator), logger)
    return integrator
end

function completed(integrator, T)
    return integrator.t == T && integrator.sol.retcode == ReturnCode.Success
end

# Under-resolved Kelvin-Helmholtz instability (setup of Trixi.jl's
# `elixir_euler_kelvin_helmholtz_instability.jl` on [-1, 1]^2), with coordinates and times
# scaled by 10 to fit the warped mesh on [-10, 10]^2
function initial_condition_khi(x_, t, equations::CompressibleEulerEquations2D)
    x = x_ / 10
    B = tanh(15 * x[2] + 7.5) - tanh(15 * x[2] - 7.5)
    return prim2cons(SVector(0.5 + 0.75 * B, 0.5 * (B - 1), 0.1 * sin(2pi * x[1]), 1.0),
                     equations)
end

# Warped mesh (`mesh = "warped"`) or a mesh of a refinement family mapped to [-10, 10]^2
# (e.g. `mesh = "W16"`, see `khi_family_mesh_file`) with the dissipation variant `name`, or
# the Cartesian `TreeMesh` with 8 x 8 cells and the upwind scheme of Trixi.jl
# (`name = "TreeMesh"`, independent of `mesh`)
function khi_semi(name, operator, splitting; accuracy_order = 4, num_nodes = 17,
                  mesh = "warped")
    D = upwind_operator(operator, accuracy_order, num_nodes)
    if name == "TreeMesh"
        mesh = TreeMesh((-10.0, -10.0), (10.0, 10.0); initial_refinement_level = 3,
                        periodicity = true)
        solver = FDSBP(D; surface_integral = SurfaceIntegralUpwind(splitting),
                       volume_integral = VolumeIntegralUpwind(splitting))
        return SemidiscretizationHyperbolic(mesh, EQUATIONS, initial_condition_khi,
                                            solver;
                                            boundary_conditions = boundary_condition_periodic)
    end
    solver = variant_solver(dissipation_variant(name), splitting, D)
    file = mesh == "warped" ? WARPED_MESH : khi_family_mesh_file(mesh)
    semi = periodic_semi(periodic_mesh(file), solver;
                         initial_condition = initial_condition_khi)
    return check_jacobian(semi)
end

# Isentropic vortex moving with velocity (1, 1) on the periodic domain [-10, 10]^2
function initial_condition_vortex(x, t, equations::CompressibleEulerEquations2D)
    c = SVector(mod(x[1] - t + 10, 20) - 10, mod(x[2] - t + 10, 20) - 10)
    r2 = c[1]^2 + c[2]^2
    γ = equations.gamma
    p = 25.0
    du = 5.0 / (2pi) * exp(0.5 * (1 - r2))
    dT = -(γ - 1) / (2γ * p) * du^2
    return prim2cons(SVector((1 + dT)^(1 / (γ - 1)), 1 - du * c[2], 1 + du * c[1],
                             p * (1 + dT)^(γ / (γ - 1))), equations)
end

function vortex_semi(name, operator, splitting; accuracy_order = 8, num_nodes = 17)
    D = upwind_operator(operator, accuracy_order, num_nodes)
    semi = periodic_semi(periodic_mesh(WARPED_MESH),
                         variant_solver(dissipation_variant(name), splitting, D);
                         initial_condition = initial_condition_vortex)
    return check_jacobian(semi)
end


#####################################################################
# CFL-based time steps and the largest stable CFL number

# Minimum density and pressure over all nodes; NaN if any value is not finite
function min_density_pressure(u, semi)
    w = nodal_array(u, semi)
    rho_min = Inf
    p_min = Inf
    for I in CartesianIndices(axes(w)[2:end])
        cons = SVector(w[1, I], w[2, I], w[3, I], w[4, I])
        all(isfinite, cons) || return (NaN, NaN)
        rho_min = min(rho_min, cons[1])
        p_min = min(p_min, pressure(cons, EQUATIONS))
    end
    return (rho_min, p_min)
end

# Callback after every step: stops the integration at the first non-finite or non-positive
# density or pressure and records the time and the minima. Also records the extreme step
# sizes except that of the last step, which is shortened to end at the final time.
mutable struct PositivityGuard{Semi}
    semi::Semi
    failed::Bool
    t_fail::Float64
    rho_min::Float64
    p_min::Float64
    dt_min::Float64
    dt_max::Float64
end
PositivityGuard(semi) = PositivityGuard(semi, false, NaN, NaN, NaN, Inf, 0.0)

function (guard::PositivityGuard)(integrator)
    if integrator.t < integrator.sol.prob.tspan[2]
        guard.dt_min = min(guard.dt_min, integrator.dt)
        guard.dt_max = max(guard.dt_max, integrator.dt)
    end
    rho, p = min_density_pressure(integrator.u, guard.semi)
    if !(rho > 0 && p > 0) # also true for NaN
        guard.failed = true
        guard.t_fail = integrator.t
        guard.rho_min, guard.p_min = rho, p
        terminate!(integrator)
    end
    return nothing
end

# One run of SSPRK43 with the time steps of Trixi.jl's `StepsizeCallback(; cfl)`, recomputed
# from the CFL condition after every step, up to
# T. A run passes if it reaches T with retcode `Success` and positive density and pressure
# after every step. With `errors = true`, the discrete L2 and maximum errors of the density
# against the initial condition at time T (`Trixi.calc_error_norms`) are computed for
# passed runs.
function fixed_cfl_run(semi, T, cfl; errors = false)
    guard = PositivityGuard(semi)
    callbacks = CallbackSet(DiscreteCallback((u, t, integrator) -> true, guard;
                                             save_positions = (false, false)),
                            StepsizeCallback(; cfl))
    integrator = init(semidiscretize(semi, (0.0, T)), SSPRK43(); dt = 1.0,
                      adaptive = false, save_everystep = false, callback = callbacks,
                      maxiters = 50_000_000)
    wall = @elapsed solve!(integrator)
    passed = !guard.failed && completed(integrator, T)
    failure = guard.failed ? "positivity" :
              passed ? "none" : "retcode_" * string(integrator.sol.retcode)
    l2 = linf = NaN
    if passed && errors
        analysis = AnalysisCallback(semi, interval = 0)
        l2v, linfv = Trixi.calc_error_norms(integrator.u, T, analysis.affect!.analyzer,
                                            semi, analysis.affect!.cache)
        l2, linf = first(l2v), first(linfv)
    end
    st = integrator.stats
    return (; cfl, passed, t = integrator.t, nsteps = st.naccept, nf = st.nf,
            dt_min = guard.dt_min, dt_max = guard.dt_max, l2, linf, failure,
            rho_min = guard.rho_min, p_min = guard.p_min, wall)
end

# A run that reaches T passes the accuracy check only if its L2 and maximum errors are at
# most (1 + errtol) times those of the reference run `ref`: a marginally unstable run can
# reach T with a larger error.
function check_accuracy(r, ref, errtol)
    (r.passed && ref !== nothing) || return r
    (r.l2 <= (1 + errtol) * ref.l2 && r.linf <= (1 + errtol) * ref.linf) && return r
    return merge(r, (; passed = false, failure = "accuracy"))
end

# Largest c among the tested CFL numbers such that every tested value <= c passes (0 if none)
function robust_cfl(runs)
    robust = 0.0
    for r in sort(runs; by = r -> r.cfl)
        r.passed || break
        robust = r.cfl
    end
    return robust
end

# Search for the largest passing CFL number, starting at c0: if c0 passes, multiply by `up`
# until a run fails; otherwise divide by `down` until a run passes or the CFL number drops
# below `floor` (status "FAILING"). Then bisect geometrically until hi / lo <= 1 + rel;
# CFL_max = lo. Then run the fractions `checks` of CFL_max. A CFL number that was tested
# before (`prior_runs` or earlier in the search) is not run again. `runcfl(c)` returns
# the result of one run.
function cfl_search(runcfl, c0; rel, floor, up, down, checks, cmax = 100.0,
                    prior_runs = NamedTuple[])
    runs = NamedTuple[prior_runs...]
    function run!(c)
        i = findfirst(r -> r.cfl == c, runs)
        i === nothing || return runs[i].passed
        r = runcfl(c)
        push!(runs, r)
        return r.passed
    end
    lo, hi = 0.0, Inf
    status = "OK"
    if run!(c0)
        lo = c0
        c = c0 * up
        while c <= cmax
            run!(c) ? (lo = c; c *= up) : (hi = c; break)
        end
        isfinite(hi) || (status = "NO_UPPER_BOUND")
    else
        hi = c0
        c = c0 / down
        while c >= floor
            run!(c) ? (lo = c; break) : (hi = c; c /= down)
        end
        lo > 0 || (status = "FAILING")
    end
    while status == "OK" && hi / lo > 1 + rel
        c = sqrt(lo * hi)
        run!(c) ? (lo = c) : (hi = c)
    end
    if status == "OK"
        for f in checks
            run!(f * lo)
        end
    end
    return (; status, cfl_max = lo, cfl_fail = hi, robust = robust_cfl(runs), runs)
end

# Start values c0 of the CFL search: 0.75 times the mean step of the SSPRK43 run with the PID
# controller (`kelvin_helmholtz`, `isentropic_vortex` with M2017; final time divided by the
# number of accepted steps) divided by the step of `StepsizeCallback(; cfl = 1)` at t = 0,
# rounded to two digits. Configurations whose PID run ends before 10% of the final time use
# the value of the same variant with LF (original DT); the vortex with MNW2027 uses the
# values of M2017. c0 only determines which CFL numbers the search tests.
const CFL_START = Dict(("khi", "M2017", "element-scaled", "DT") => 1.19,
                       ("khi", "M2017", "element-scaled", "LF") => 1.7,
                       ("khi", "M2017", "element-scaled", "VH") => 2.41,
                       ("khi", "M2017", "line-frozen", "DT") => 3.1,
                       ("khi", "M2017", "line-frozen", "LF") => 3.58,
                       ("khi", "M2017", "line-frozen", "VH") => 4.29,
                       ("khi", "M2017", "mean-corr(elem-ref)", "DT") => 2.99,
                       ("khi", "M2017", "mean-corr(elem-ref)", "LF") => 3.41,
                       ("khi", "M2017", "mean-corr(elem-ref)", "VH") => 3.21,
                       ("khi", "M2017", "original", "DT") => 3.26,
                       ("khi", "M2017", "original", "LF") => 3.26,
                       ("khi", "M2017", "original", "VH") => 2.85,
                       ("khi", "M2017", "TreeMesh", "DT") => 0.81,
                       ("khi", "M2017", "TreeMesh", "LF") => 0.77,
                       ("khi", "M2017", "TreeMesh", "VH") => 0.92,
                       ("khi", "MNW2027", "element-scaled", "DT") => 1.09,
                       ("khi", "MNW2027", "element-scaled", "LF") => 1.53,
                       ("khi", "MNW2027", "element-scaled", "VH") => 2.08,
                       ("khi", "MNW2027", "line-frozen", "DT") => 2.13,
                       ("khi", "MNW2027", "line-frozen", "LF") => 2.74,
                       ("khi", "MNW2027", "line-frozen", "VH") => 2.7,
                       ("khi", "MNW2027", "mean-corr(elem-ref)", "DT") => 2.08,
                       ("khi", "MNW2027", "mean-corr(elem-ref)", "LF") => 2.72,
                       ("khi", "MNW2027", "mean-corr(elem-ref)", "VH") => 2.4,
                       ("khi", "MNW2027", "original", "DT") => 2.99,
                       ("khi", "MNW2027", "original", "LF") => 2.99,
                       ("khi", "MNW2027", "original", "VH") => 1.97,
                       ("khi", "MNW2027", "TreeMesh", "DT") => 0.57,
                       ("khi", "MNW2027", "TreeMesh", "LF") => 0.58,
                       ("khi", "MNW2027", "TreeMesh", "VH") => 0.86,
                       # vortex: the same start values for both operators
                       [("vortex", op, v, s) => c0
                        for op in ("M2017", "MNW2027")
                        for (v, s, c0) in (("element-scaled", "DT", 1.47),
                                           ("element-scaled", "LF", 2.07),
                                           ("element-scaled", "VH", 2.79),
                                           ("line-frozen", "DT", 2.78),
                                           ("line-frozen", "LF", 3.11),
                                           ("line-frozen", "VH", 3.73),
                                           ("mean-corr(elem-ref)", "DT", 2.72),
                                           ("mean-corr(elem-ref)", "LF", 3.09),
                                           ("mean-corr(elem-ref)", "VH", 3.29),
                                           ("original", "DT", 2.83),
                                           ("original", "LF", 3.54),
                                           ("original", "VH", 2.88))]...)


#####################################################################
# Numerical experiments reported in the paper

"""
    convergence(; kwargs...)

Errors of the manufactured solution under element refinement with a fixed number of nodes
per element (`accuracy_order = 4`, `num_nodes = 13`) on the mesh family `family` (default:
the strongly curved family W) with `ns` elements per direction, for both upwind operator
families and all splittings. The errors are those of `error_norms`: the discrete L2 norm
(SBP quadrature in physical space) and the maximum norm of the error in all four conserved
variables. The time integration starts with the step `dt0 = 1.0e-4`: with the initial step
of the step size heuristic, the first step of the original scheme on W with n = 32 produces
non-finite values (M2017 with DT, MNW2027 with VH and DT). Prints the errors with observed
orders and writes one file per operator, variant, and splitting to
`<datadir>/convergence/` as soon as its runs are done; fails before the first run if one of
these files exists, unless `overwrite = true`. The figure is made by `convergence_plot`.
"""
function convergence(; operators = OPERATORS, accuracy_order = 4, num_nodes = 13,
                     family = "W", ns = family == "W" ? (8, 16, 32) : (2, 4, 8, 16),
                     variants = MAIN_VARIANTS, splittings = (LF, VH, DT), t_end = 0.5,
                     tol = 1.0e-10, dt0 = 1.0e-4, datadir = DATADIR, overwrite = false)
    configurations = [(operator, name, splitting)
                      for operator in operators for name in variants
                      for splitting in splittings
                      if supports(dissipation_variant(name), splitting)]
    files = [convergence_data_file(datadir, family, operator, accuracy_order, num_nodes, name,
                                   splitting, ns, t_end)
             for (operator, name, splitting) in configurations]
    check_new_files(files, overwrite)
    @printf("# Manufactured solution, family %s, p = %d, N = %d, t = %g, tol = %g, dt0 = %g\n",
            family, accuracy_order, num_nodes, t_end, tol, dt0)
    println("# Columns: n = ", join(ns, ", "), " elements per direction; ",
            "observed order in parentheses; nf, naccept, nreject of RDPK3SpFSAL49")
    for ((operator, name, splitting), file) in zip(configurations, files)
        D = upwind_operator(operator, accuracy_order, num_nodes)
        res = map(collect(ns)) do n
            solver = variant_solver(dissipation_variant(name), splitting, D)
            manufactured_solution_run(family, n, solver; t_end, tol, dt0)
        end
        prefix = @sprintf("%-7s %-20s %s", operator_name(operator), name,
                          splitting_name(splitting))
        println(prefix, "  L2   ", format_sequence(ns, [r.e_l2 for r in res]))
        println(prefix, "  max  ", format_sequence(ns, [r.e_max for r in res]))
        println(prefix, "  nf ", join([r.nf for r in res], " "),
                "  naccept ", join([r.naccept for r in res], " "),
                "  nreject ", join([r.nreject for r in res], " "))
        flush(stdout)
        rows = [(n, repr(r.e_l2), repr(r.e_max), r.nf, r.naccept, r.nreject)
                for (n, r) in zip(ns, res)]
        write_data(file,
                   convergence_parameters(family, operator, accuracy_order, num_nodes, name,
                                          splitting, ns, t_end, tol, dt0),
                   ("n", "error_l2", "error_max", "nf", "naccept", "nreject"), rows)
    end
    return nothing
end

function convergence_parameters(family, operator, accuracy_order, num_nodes, name,
                                splitting, ns, t_end, tol, dt0)
    return (; experiment = "convergence", family, operator = operator_name(operator),
            accuracy_order, num_nodes, variant = name, splitting = splitting_name(splitting),
            ns, t_end, tol, dt0)
end

function convergence_data_file(datadir, family, operator, accuracy_order, num_nodes, name,
                               splitting, ns, t_end)
    return joinpath(datadir, "convergence",
                    join((family, operator_name(operator), "p$(accuracy_order)",
                          "N$(num_nodes)", file_component(name), splitting_name(splitting),
                          "n" * join(ns, "-"), @sprintf("t%g", t_end)), "_") * ".txt")
end

"""
    convergence_plot(; family = "W", kwargs...)

Figure `<figdir>/convergence_<family>.pdf` from the result files of `convergence` with the
same keyword arguments (fails if a file is missing or was written with other parameters):
one panel per splitting with the L2 errors of all variants (one color and marker each) and
both operators (Mattsson 2017: solid lines, filled markers; Mattsson, Niemelä, Winters 2026:
dashed lines, open markers), and reference slopes. Also prints, for each splitting and
operator, the ratio of the largest to the smallest error of the variants other than the
original and the ratio of the error of the original scheme to that smallest error on the
finest mesh, and the observed orders between the two finest meshes.
"""
function convergence_plot(; family = "W", operators = OPERATORS, accuracy_order = 4,
                          num_nodes = 13, variants = MAIN_VARIANTS,
                          splittings = (LF, VH, DT),
                          ns = family == "W" ? (8, 16, 32) : (2, 4, 8, 16), t_end = 0.5,
                          tol = 1.0e-10, dt0 = 1.0e-4, datadir = DATADIR, figdir = FIGDIR)
    # errors[(operator, name, splitting)] = L2 errors for ns
    errors = Dict{Any, Vector{Float64}}()
    for operator in operators, name in variants, splitting in splittings
        supports(dissipation_variant(name), splitting) || continue
        file = convergence_data_file(datadir, family, operator, accuracy_order, num_nodes,
                                     name, splitting, ns, t_end)
        rows = read_data(file;
                         parameters = convergence_parameters(family, operator, accuracy_order,
                                                             num_nodes, name, splitting, ns,
                                                             t_end, tol, dt0))
        [parse(Int, r["n"]) for r in rows] == collect(ns) ||
            error("$file does not contain the meshes n = $ns")
        errors[(operator, name, splitting)] = [parse(Float64, r["error_l2"]) for r in rows]
    end
    ns = collect(ns)

    println("# Family ", family, ", finest mesh n = ", last(ns),
            ": max/min of the L2 errors of the variants other than the original, ",
            "original/min, and orders between n = ", ns[end - 1], " and ", ns[end])
    for splitting in splittings, operator in operators
        finest = Dict(name => last(errors[(operator, name, splitting)])
                      for name in variants if haskey(errors, (operator, name, splitting)))
        corrected = [e for (name, e) in finest if name != "original"]
        orders = [@sprintf("%s %.2f", name,
                           compute_eoc(ns[(end - 1):end],
                                       errors[(operator, name, splitting)][(end - 1):end])[end])
                  for name in variants if haskey(errors, (operator, name, splitting))]
        @printf("%s %-7s  max/min %.3f  original/min %s  orders: %s\n",
                splitting_name(splitting), operator_name(operator),
                maximum(corrected) / minimum(corrected),
                haskey(finest, "original") ?
                @sprintf("%.2f", finest["original"] / minimum(corrected)) : "-",
                join(orders, ", "))
    end

    # Ticks at the integer powers of ten covering the errors and the reference slopes
    lowest = min(minimum(minimum, values(errors)), 0.5 * minimum(last, values(errors)))
    exponents = floor(Int, log10(lowest)):ceil(Int, log10(maximum(maximum, values(errors))))
    yticks = (10.0 .^ exponents, [L"10^{%$k}" for k in exponents])

    linestyles = (:solid, :dash)
    fig = Figure(size = (1500, 400))
    axes_ = [Axis(fig[1, col];
                  xlabel = "Elements per direction",
                  ylabel = L"$L^2$ error",
                  title = splitting_label(splitting),
                  xscale = log2, yscale = log10,
                  xticks = ns, yticks)
             for (col, splitting) in enumerate(splittings)]
    for (ax, splitting) in zip(axes_, splittings)
        for (k, name) in enumerate(variants), (l, operator) in enumerate(operators)
            haskey(errors, (operator, name, splitting)) || continue
            marker = MARKERS[mod1(k, length(MARKERS))]
            color = Makie.wong_colors()[mod1(k, 7)]
            open_marker = l > 1
            scatterlines!(ax, ns, errors[(operator, name, splitting)];
                          color, linestyle = linestyles[mod1(l, 2)], marker,
                          markercolor = open_marker ? :white : color,
                          strokecolor = color, strokewidth = open_marker ? 2 : 0)
        end
        # Reference slopes 2 and 3 ending at half the smallest error on the finest mesh, so
        # that they stay below the curves of order between 2 and 3
        e1 = 0.5 * minimum(last(e) for ((_, _, s), e) in errors if s === splitting)
        n1 = last(ns)
        lines!(ax, ns, e1 .* (n1 ./ ns) .^ 2; color = :gray, linestyle = :dashdot)
        lines!(ax, ns, e1 .* (n1 ./ ns) .^ 3; color = :gray, linestyle = :dot)
    end
    linkaxes!(axes_...)
    foreach(ax -> hideydecorations!(ax; grid = false), axes_[(begin + 1):end])

    variant_entries = [MarkerElement(; marker = MARKERS[mod1(k, length(MARKERS))],
                                     color = Makie.wong_colors()[mod1(k, 7)],
                                     markersize = 16)
                       for k in eachindex(variants)]
    operator_entries = [[LineElement(; color = :black, linestyle = linestyles[mod1(l, 2)]),
                         MarkerElement(; marker = :circle, markersize = 16,
                                       color = l > 1 ? :white : :black,
                                       strokecolor = :black, strokewidth = l > 1 ? 2 : 0)]
                        for l in eachindex(operators)]
    slope_entries = [LineElement(; color = :gray, linestyle = :dashdot),
                     LineElement(; color = :gray, linestyle = :dot)]
    Legend(fig[2, :], [variant_entries, operator_entries, slope_entries],
           [collect(variant_label.(variants)), collect(operator_name.(operators)),
            ["order 2", "order 3"]],
           ["", "", ""];
           orientation = :horizontal, framevisible = false, titlevisible = false,
           nbanks = 1, groupgap = 20, patchsize = (40, 20))

    filename = joinpath(mkpath(figdir), "convergence_$(family).pdf")
    save(filename, fig)
    @info "Results saved to $filename"
    return nothing
end

"""
    free_stream(; kwargs...)

Maximal residual `|du/dt|` of one right-hand side evaluation for a moving free stream
(Mach number 0.5) under element refinement on the mesh families `families` with `ns[family]`
elements per direction, for the dissipation `variants` and the `splittings`. Prints a table
per operator and family as soon as it is done.
"""
function free_stream(; operators = OPERATORS, accuracy_order = 4, num_nodes = 13,
                     families = ("S", "F", "Fb", "W", "affine"),
                     ns = Dict("S" => (2, 4, 8, 16), "F" => (2, 4, 8, 16),
                               "Fb" => (2, 4, 8, 16), "W" => (8, 16, 32),
                               "affine" => (2, 4, 8, 16)),
                     variants = MAIN_VARIANTS, splittings = (LF, VH, DT))
    u_free_stream = prim2cons(FREE_STREAM, EQUATIONS)
    println("# Free-stream residual max |du/dt| (Mach 0.5), domain [0, ", L_DOMAIN, "]^2")
    println("# Columns: values for n elements per direction; observed order in parentheses")
    for operator in operators, family in families
        D = upwind_operator(operator, accuracy_order, num_nodes)
        meshes = [periodic_mesh(family_mesh_file(family, n)) for n in ns[family]]
        @printf("\n## %s p=%d N=%d, family %s, n = %s\n", operator_name(operator),
                accuracy_order, num_nodes, family, join(ns[family], ", "))
        for name in variants, splitting in splittings
            dissipation = dissipation_variant(name)
            supports(dissipation, splitting) || continue
            residuals = map(meshes) do mesh
                semi = check_jacobian(periodic_semi(mesh,
                                                    variant_solver(dissipation,
                                                                   splitting, D);
                                                    initial_condition = initial_condition_periodic))
                u = Trixi.compute_coefficients(0.0, semi)
                set_constant!(u, semi, u_free_stream)
                maximum(abs, rhs(semi, u))
            end
            @printf("%-20s %s  %s\n", name, splitting_name(splitting),
                    format_sequence(ns[family], residuals))
        end
        flush(stdout)
    end
    return nothing
end

"""
    spectral_radius(; kwargs...)

Spectral radius `ρ` of the Jacobian of the semidiscretization, multiplied by the mean node
spacing `h = L / (n (N - 1))`, under element refinement (families `families` with
`ns[family]` elements per direction, both operator families), under node refinement
(family S, 2 x 2 elements, `num_nodes_refinement` nodes), and under a change of the unit of
length (family S, 4 x 4 elements, coordinates multiplied by `scales`). The Jacobian is
linearized at the free stream ("fs") and at the smooth periodic state ("smooth"), for the
dissipation `variants` and the `splittings`. Prints the results.
"""
function spectral_radius(; operators = OPERATORS, accuracy_order = 4, num_nodes = 13,
                         families = ("affine", "S", "W"),
                         ns = Dict("affine" => (2, 4, 8), "S" => (2, 4, 8),
                                   "W" => (8, 16)),
                         num_nodes_refinement = (13, 25, 49),
                         scales = (0.1, 1.0, 10.0),
                         variants = MAIN_VARIANTS,
                         splittings = (LF, VH, DT), states = ("fs", "smooth"))
    function print_table(title, labels, cases, cases_states)
        println("\n## ", title)
        println("# columns: ", join(labels, " | "))
        for name in variants, splitting in splittings, state in cases_states
            supports(dissipation_variant(name), splitting) || continue
            res = [cases[(label, name, splitting, state)] for label in labels]
            @printf("%-20s %s %-6s  rho*h: %s   rho: %s\n", name,
                    splitting_name(splitting), state,
                    join([@sprintf("%.4g", r.rho * r.h) for r in res], " "),
                    join([@sprintf("%.4g", r.rho) for r in res], " "))
        end
        flush(stdout)
    end

    function compute!(cases, label, mesh_file, D, h, cases_states)
        mesh = periodic_mesh(mesh_file)
        for name in variants, splitting in splittings
            dissipation = dissipation_variant(name)
            supports(dissipation, splitting) || continue
            semi = check_jacobian(periodic_semi(mesh,
                                                variant_solver(dissipation, splitting, D);
                                                initial_condition = initial_condition_periodic))
            for state in cases_states
                r = spectral_radius_jacobian(semi, state)
                cases[(label, name, splitting, state)] = (; r..., h)
                r.rel_diff > 1.0e-6 &&
                    error("the two Arnoldi runs differ by $(r.rel_diff) (relative) for ",
                          "$label, $name, $(splitting_name(splitting)), state $state")
            end
        end
    end

    cases = Dict{Any, Any}()

    @info "Element refinement"
    for operator in operators
        D = upwind_operator(operator, accuracy_order, num_nodes)
        for family in families
            labels = String[]
            for n in ns[family]
                h = L_DOMAIN / (n * (num_nodes - 1))
                label = "$(operator_name(operator)) $family n=$n N=$num_nodes"
                compute!(cases, label, family_mesh_file(family, n), D, h, states)
                push!(labels, label)
            end
            print_table("Element refinement, $(operator_name(operator)), family $family",
                        labels, cases, states)
        end
    end

    @info "Node refinement"
    labels = String[]
    for N in num_nodes_refinement
        D = upwind_operator(Mattsson2017, accuracy_order, N)
        n = 2
        h = L_DOMAIN / (n * (N - 1))
        label = "M2017 S n=$n N=$N"
        compute!(cases, label, family_mesh_file("S", n), D, h, states)
        push!(labels, label)
    end
    print_table("Node refinement, M2017, family S", labels, cases, states)

    @info "Unit of length"
    labels = String[]
    D = upwind_operator(Mattsson2017, accuracy_order, num_nodes)
    for scale in scales
        n = 4
        h = scale * L_DOMAIN / (n * (num_nodes - 1))
        label = "M2017 S n=$n N=$num_nodes scale=$scale"
        compute!(cases, label, scaled_S_mesh_file(n, scale), D, h, ("fs",))
        push!(labels, label)
    end
    print_table("Unit of length, M2017, family S, coordinates scaled by " *
                join(scales, ", "), labels, cases, ("fs",))

    rel_diffs = [r.rel_diff for r in values(cases) if !isnan(r.rel_diff)]
    isempty(rel_diffs) ||
        @printf("\n# max relative difference of the two Arnoldi runs: %.2e\n",
                maximum(rel_diffs))
    return nothing
end

"""
    kelvin_helmholtz(; kwargs...)

Under-resolved Kelvin-Helmholtz instability on the warped mesh (`mesh = "warped"`,
8 x 8 elements, `accuracy_order = 4`, `num_nodes = 17`) up to `T = 100` (10 in the units of
the original setup) for the dissipation `variants` and the Cartesian `TreeMesh` scheme,
with SSPRK43 and a PID step size controller. `mesh = "W16"` or `"S16"` uses the 16 x 16
mesh of the family W or S mapped to the same domain (by default without `TreeMesh`). Prints
the final time reached (in the units of the original setup) and the number of RHS
evaluations, and writes them to one file per operator, variant, and splitting in
`<datadir>/kelvin_helmholtz/`; fails before the first run if one of these files exists,
unless `overwrite = true`. A run that does not leave t = 0 is an error. Warnings of the
time integrator are shown only with `warnings = true`.
"""
function kelvin_helmholtz(; operators = OPERATORS, accuracy_order = 4, num_nodes = 17,
                          mesh = "warped",
                          variants = mesh == "warped" ? (MAIN_VARIANTS..., "TreeMesh") :
                                     MAIN_VARIANTS,
                          splittings = (LF, VH, DT), T = 100.0, tol = 1.0e-6,
                          datadir = DATADIR, overwrite = false, warnings = false)
    configurations = [(operator, name, splitting)
                      for operator in operators for name in variants
                      for splitting in splittings
                      if name == "TreeMesh" ||
                         supports(dissipation_variant(name), splitting)]
    files = [kelvin_helmholtz_data_file(datadir, mesh, operator, accuracy_order, num_nodes,
                                        name, splitting, T)
             for (operator, name, splitting) in configurations]
    check_new_files(files, overwrite)
    @printf("# Kelvin-Helmholtz instability, mesh %s, p = %d, N = %d, T = %g, tol = %g\n",
            mesh, accuracy_order, num_nodes, T / 10, tol)
    println("# tend in units of the original setup (", T / 10, " = completed)")
    for ((operator, name, splitting), file) in zip(configurations, files)
        semi = khi_semi(name, operator, splitting; accuracy_order, num_nodes, mesh)
        integrator = solve_ssprk43(semi, T; tol, warnings)
        integrator.t > 0 ||
            error("the time integration did not leave t = 0 for $(operator_name(operator)), ",
                  "$name, $(splitting_name(splitting)): retcode $(integrator.sol.retcode)")
        st = integrator.stats
        @printf("%-7s %-20s %s  tend %6.3f  completed %-5s  nf %7d  naccept %7d  nreject %6d  retcode %s\n",
                operator_name(operator), name, splitting_name(splitting), integrator.t / 10,
                completed(integrator, T), st.nf, st.naccept, st.nreject,
                integrator.sol.retcode)
        flush(stdout)
        write_data(file,
                   kelvin_helmholtz_parameters(mesh, operator, accuracy_order, num_nodes,
                                               name, splitting, T, tol),
                   ("tend", "completed", "nf", "naccept", "nreject", "retcode"),
                   [(repr(integrator.t / 10), completed(integrator, T), st.nf, st.naccept,
                     st.nreject, string(integrator.sol.retcode))])
    end
    return nothing
end

function kelvin_helmholtz_parameters(mesh, operator, accuracy_order, num_nodes, name,
                                     splitting, T, tol)
    return (; experiment = "kelvin_helmholtz", mesh, operator = operator_name(operator),
            accuracy_order, num_nodes, variant = name, splitting = splitting_name(splitting),
            T, tol)
end

function kelvin_helmholtz_data_file(datadir, mesh, operator, accuracy_order, num_nodes, name,
                                    splitting, T)
    return joinpath(datadir, "kelvin_helmholtz",
                    join((mesh, operator_name(operator), "p$(accuracy_order)",
                          "N$(num_nodes)", file_component(name), splitting_name(splitting),
                          @sprintf("T%g", T)), "_") * ".txt")
end

"""
    isentropic_vortex(; kwargs...)

Isentropic vortex on the warped mesh (`Mattsson2017`, `accuracy_order = 8`,
`num_nodes = 17`) up to `T = 20` with SSPRK43 and a PID step size controller.
Prints the discrete L2 and maximum errors of the density (`Trixi.calc_error_norms`) and the
number of RHS evaluations for the dissipation `variants` and the `splittings`.
Warnings of the time integrator are shown only with `warnings = true`.
"""
function isentropic_vortex(; operator = Mattsson2017, accuracy_order = 8, num_nodes = 17,
                           variants = MAIN_VARIANTS,
                           splittings = (LF, VH, DT), T = 20.0, tol = 1.0e-6,
                           warnings = false)
    @printf("# Isentropic vortex, %s, p = %d, N = %d, T = %g, tol = %g\n",
            operator_name(operator), accuracy_order, num_nodes, T, tol)
    D = upwind_operator(operator, accuracy_order, num_nodes)
    for name in variants, splitting in splittings
        dissipation = dissipation_variant(name)
        supports(dissipation, splitting) || continue
        semi = periodic_semi(periodic_mesh(WARPED_MESH),
                             variant_solver(dissipation, splitting, D);
                             initial_condition = initial_condition_vortex)
        check_jacobian(semi)
        integrator = solve_ssprk43(semi, T; tol, warnings)
        integrator.t > 0 ||
            error("the time integration did not leave t = 0 for $name, ",
                  "$(splitting_name(splitting)): retcode $(integrator.sol.retcode)")
        st = integrator.stats
        if completed(integrator, T)
            analysis = AnalysisCallback(semi, interval = 0)
            l2, linf = Trixi.calc_error_norms(integrator.u, T, analysis.affect!.analyzer,
                                              semi, analysis.affect!.cache)
            l2_rho, linf_rho = first(l2), first(linf)
        else
            l2_rho, linf_rho = NaN, NaN
        end
        @printf("%-20s %s  L2 %.3e  Linf %.3e  nf %7d  naccept %6d  nreject %4d  tend %.3f  completed %-5s  retcode %s\n",
                name, splitting_name(splitting), l2_rho, linf_rho, st.nf, st.naccept,
                st.nreject, integrator.t, completed(integrator, T), integrator.sol.retcode)
        flush(stdout)
    end
    return nothing
end

"""
    kelvin_helmholtz_spectral_radius(; kwargs...)

Spectral radius `ρ` of the Jacobian of the semidiscretization at the initial state of the
Kelvin-Helmholtz instability on the warped mesh (`mesh = "warped"`, `accuracy_order = 4`,
`num_nodes = 17`), for the variants `variants` and the splittings LF and DT. Prints `ρ`
and its ratio to element-scaled (if computed before in the same call) and writes one file
per operator, variant, and splitting to `<datadir>/kelvin_helmholtz_spectral_radius/`;
fails before the first computation if one of these files exists, unless `overwrite = true`.
"""
function kelvin_helmholtz_spectral_radius(; operators = OPERATORS, accuracy_order = 4,
                                          num_nodes = 17, mesh = "warped",
                                          variants = ("element-scaled", "line-frozen",
                                                      "mean-corr(elem-ref)"),
                                          splittings = (LF, DT), datadir = DATADIR,
                                          overwrite = false)
    configurations = [(operator, splitting, name)
                      for operator in operators for splitting in splittings
                      for name in variants
                      if name == "TreeMesh" ||
                         supports(dissipation_variant(name), splitting)]
    file(operator, splitting, name) = joinpath(datadir, "kelvin_helmholtz_spectral_radius",
                                               join((mesh, operator_name(operator),
                                                     "p$(accuracy_order)", "N$(num_nodes)",
                                                     file_component(name),
                                                     splitting_name(splitting)), "_") *
                                               ".txt")
    check_new_files([file(c...) for c in configurations], overwrite)
    @printf("# Spectral radius at the initial state of the Kelvin-Helmholtz instability, mesh %s, p = %d, N = %d\n",
            mesh, accuracy_order, num_nodes)
    rho = Dict{Any, Float64}()
    for (operator, splitting, name) in configurations
        semi = khi_semi(name, operator, splitting; accuracy_order, num_nodes, mesh)
        r = spectral_radius_jacobian_at(semi, Trixi.compute_coefficients(0.0, semi))
        isnan(r.rel_diff) || r.rel_diff <= 1.0e-6 ||
            error("the two Arnoldi runs differ by $(r.rel_diff) (relative) for ",
                  "$(operator_name(operator)), $name, $(splitting_name(splitting))")
        rho[(operator, splitting, name)] = r.rho
        rho_es = get(rho, (operator, splitting, "element-scaled"), NaN)
        @printf("%-7s %s %-20s  rho %.6g  rho(element-scaled)/rho %.3f  Arnoldi rel. diff %.1e\n",
                operator_name(operator), splitting_name(splitting), name, r.rho,
                rho_es / r.rho, r.rel_diff)
        flush(stdout)
        write_data(file(operator, splitting, name),
                   (; experiment = "kelvin_helmholtz_spectral_radius", mesh,
                    operator = operator_name(operator), accuracy_order, num_nodes,
                    variant = name, splitting = splitting_name(splitting)),
                   ("rho", "arnoldi_rel_diff"), [(repr(r.rho), repr(r.rel_diff))])
    end
    return nothing
end

# Time in nanoseconds of one evaluation of the right-hand side
function time_rhs_ns(du, u, semi)
    t0 = time_ns()
    Trixi.rhs_hyperbolic!(du, u, semi, 0.0)
    return Int(time_ns() - t0)
end

# Minimum and median time per RHS evaluation (μs) of several semidiscretizations, measured
# together: after a warm-up, `rounds` rounds are run; in each round, every semidiscretization
# evaluates its RHS `reps` times (chosen so that this takes about `target` seconds), each
# call timed separately; the order of the semidiscretizations is rotated between rounds.
function time_rhs(semis; rounds, target)
    us = [Trixi.compute_coefficients(0.0, semi) for semi in semis]
    dus = [fill!(similar(u), NaN) for u in us]
    reps = Int[]
    allocs = Int[]
    for k in eachindex(semis, us, dus)
        for _ in 1:3
            time_rhs_ns(dus[k], us[k], semis[k])
        end
        all(isfinite, dus[k]) || error("non-finite RHS for entry $k")
        t_est = minimum(time_rhs_ns(dus[k], us[k], semis[k]) for _ in 1:5) * 1.0e-9
        push!(reps, clamp(round(Int, target / t_est), 10, 5000))
        push!(allocs,
              minimum((@allocated Trixi.rhs_hyperbolic!(dus[k], us[k], semis[k], 0.0))
                      for _ in 1:3))
    end
    samples = [Int[] for _ in semis]
    GC.gc()
    order = collect(eachindex(semis))
    for r in 1:rounds, k in circshift(order, -(r - 1))
        for _ in 1:reps[k]
            push!(samples[k], time_rhs_ns(dus[k], us[k], semis[k]))
        end
    end
    return map(eachindex(samples, allocs)) do k
        v = sort(samples[k])
        n = length(v)
        med = isodd(n) ? v[(n + 1) ÷ 2] : (v[n ÷ 2] + v[n ÷ 2 + 1]) / 2
        (; t_min = v[begin] * 1.0e-3, t_median = med * 1.0e-3, alloc = allocs[k],
         samples = n)
    end
end

function cost_data_file(datadir, operator, state, accuracy_order, num_nodes, splitting, run)
    return joinpath(datadir, "cost_per_rhs",
                    join((operator_name(operator), state, "p$(accuracy_order)",
                          "N$(num_nodes)", splitting_name(splitting), "run$(run)"), "_") *
                    ".txt")
end

function cost_parameters(operator, state, accuracy_order, num_nodes, splitting)
    return (; experiment = "cost_per_rhs", mesh = "warped", operator = operator_name(operator),
            state, accuracy_order, num_nodes, splitting = splitting_name(splitting))
end

"""
    cost_per_rhs(; kwargs...)

Time per evaluation of the right-hand side (one thread) on the warped mesh at the initial
state of the Kelvin-Helmholtz instability (`state = "khi"`, `accuracy_order = 4`) or of
the isentropic vortex (`state = "vortex"`, `accuracy_order = 8`), `num_nodes = 17`, for
the `variants`, all splittings, and Trixi.jl's built-in upwind volume integral ("builtin",
the same RHS as element-scaled, as a control). The variants of one operator and splitting
are timed together (see `time_rhs`). Prints the minimum and median times and their ratios
to element-scaled and writes one file per operator and splitting to
`<datadir>/cost_per_rhs/`; fails before the first measurement if one of these files exists,
unless `overwrite = true`. `run` numbers repeated measurements, which write separate files.
Run it on an otherwise idle machine; the ratios of repeated runs differ by about 0.02
(p = 4) to 0.04 (p = 8).
"""
function cost_per_rhs(; operators = OPERATORS, state = "khi",
                      accuracy_order = state == "vortex" ? 8 : 4, num_nodes = 17,
                      variants = MAIN_VARIANTS, splittings = (LF, VH, DT), rounds = 20,
                      target = 0.1, run = 1, datadir = DATADIR, overwrite = false)
    Threads.nthreads() == 1 || error("cost_per_rhs measures with one thread; start Julia with -t 1")
    "element-scaled" in variants ||
        throw(ArgumentError("the ratios refer to element-scaled, which must be in `variants`"))
    initial_condition = state == "khi" ? initial_condition_khi :
                        state == "vortex" ? initial_condition_vortex :
                        throw(ArgumentError("unknown state \"$state\""))
    check_new_files([cost_data_file(datadir, operator, state, accuracy_order, num_nodes,
                                    splitting, run)
                     for operator in operators for splitting in splittings], overwrite)
    mesh = periodic_mesh(WARPED_MESH)
    @printf("# Time per RHS, warped mesh, state %s, p = %d, N = %d, %d rounds, %g s per variant and round, CPU %s\n",
            state, accuracy_order, num_nodes, rounds, target, first(Sys.cpu_info()).model)
    for operator in operators
        D = upwind_operator(operator, accuracy_order, num_nodes)
        for splitting in splittings
            names = [name for name in variants
                     if supports(dissipation_variant(name), splitting)]
            solvers = [variant_solver(dissipation_variant(name), splitting, D)
                       for name in names]
            push!(names, "builtin")
            push!(solvers,
                  FDSBP(D;
                        surface_integral = SurfaceIntegralStrongForm(FluxUpwind(splitting)),
                        volume_integral = VolumeIntegralUpwind(splitting)))
            semis = [check_jacobian(periodic_semi(mesh, solver; initial_condition))
                     for solver in solvers]
            load_start = Sys.loadavg()[1]
            res = time_rhs(semis; rounds, target)
            ref = res[findfirst(==("element-scaled"), names)]
            @printf("\n## %s %s  (load average %.2f)\n%-20s %10s %10s %8s %8s %8s %8s\n",
                    operator_name(operator), splitting_name(splitting), load_start,
                    "variant", "min μs", "median μs", "r(min)", "r(med)", "alloc B",
                    "samples")
            rows = []
            for (name, r) in zip(names, res)
                @printf("%-20s %10.1f %10.1f %8.3f %8.3f %8d %8d\n", name, r.t_min,
                        r.t_median, r.t_min / ref.t_min, r.t_median / ref.t_median, r.alloc,
                        r.samples)
                push!(rows, (name, repr(r.t_min), repr(r.t_median), repr(r.t_min / ref.t_min),
                             repr(r.t_median / ref.t_median), r.alloc, r.samples))
            end
            flush(stdout)
            write_data(cost_data_file(datadir, operator, state, accuracy_order, num_nodes,
                                      splitting, run),
                       (; cost_parameters(operator, state, accuracy_order, num_nodes,
                                          splitting)...,
                        rounds, target, cpu = first(Sys.cpu_info()).model, julia_version = VERSION,
                        load_average_start = load_start,
                        load_average_end = Sys.loadavg()[1]),
                       ("variant", "t_min_us", "t_median_us", "ratio_min", "ratio_median",
                        "alloc_bytes", "samples"), rows)
        end
    end
    return nothing
end

function tuned_data_file(datadir, case, operator, name, splitting, T, kind)
    return joinpath(datadir, "tuned_time_steps",
                    join((case, operator_name(operator), file_component(name),
                          splitting_name(splitting), @sprintf("T%g", T), kind), "_") * ".txt")
end

function tuned_parameters(case, operator, name, splitting, T, c0, rel, floor, up, down,
                          checks, errtol)
    return (; experiment = "tuned_time_steps", case, operator = operator_name(operator),
            variant = name, splitting = splitting_name(splitting), T, c0, rel, floor, up,
            down, checks, errtol)
end

"""
    tuned_time_steps(; case = "khi", kwargs...)

Largest stable CFL number of SSPRK43 with CFL-based time steps from Trixi.jl's
`StepsizeCallback(; cfl)` (recomputed after every step) for the Kelvin-Helmholtz instability on the warped mesh
(`case = "khi"`, setup of `kelvin_helmholtz`, T = 100, with the variants and `TreeMesh`)
or the isentropic vortex (`case = "vortex"`, setup of `isentropic_vortex` with both
operators, T = 20). Search: see `cfl_search`, starting at `cfl_start[(case, operator name,
variant, splitting name)]` (default `CFL_START`) with the factors `up`, `down`, the relative
bracket width `rel`, the smallest tested CFL number `floor`, and the checks at the
fractions `checks` of CFL_max. A run passes if it reaches T with positive density and
pressure after every step (`PositivityGuard`). For the vortex, a reference run at c0 / 2
(divided by `down` until it passes) gives reference errors of the density, and later runs
pass only if their errors are at most `1 + errtol` times these. The robust CFL number is
the largest tested one below which all tested ones pass; the steps, RHS evaluations
(4 per step), and errors of the result refer to the run at the robust CFL number, and the
status gets the suffix `_NONMONOTONE` if a failed run lies below a passed one. Prints every
run and writes the runs and the result of each configuration to
`<datadir>/tuned_time_steps/<case>_<operator>_<variant>_<splitting>_T<T>_{runs,result}.txt`;
fails before the first run if one of these files exists, unless `overwrite = true`.
"""
function tuned_time_steps(; case = "khi", operators = OPERATORS,
                          variants = case == "khi" ? (MAIN_VARIANTS..., "TreeMesh") :
                                     MAIN_VARIANTS,
                          splittings = (LF, VH, DT), T = case == "khi" ? 100.0 : 20.0,
                          rel = 0.04, floor = 0.2, up = 1.25, down = 1.5,
                          checks = (0.9, 0.8), errtol = 0.01, cfl_start = CFL_START,
                          datadir = DATADIR, overwrite = false, warnings = false)
    case in ("khi", "vortex") || throw(ArgumentError("case must be \"khi\" or \"vortex\""))
    case == "vortex" && "TreeMesh" in variants &&
        throw(ArgumentError("the vortex has no TreeMesh setup"))
    configurations = [(operator, name, splitting)
                      for operator in operators for name in variants
                      for splitting in splittings
                      if name == "TreeMesh" ||
                         supports(dissipation_variant(name), splitting)]
    check_new_files([tuned_data_file(datadir, case, operator, name, splitting, T, kind)
                     for (operator, name, splitting) in configurations
                     for kind in ("runs", "result")], overwrite)
    @printf("# Tuned CFL-based time steps, %s, T = %g, SSPRK43 with StepsizeCallback(cfl), rel = %g, floor = %g, up = %g, down = %g, checks = %s\n",
            case, T, rel, floor, up, down, join(checks, ", "))
    logger = ConsoleLogger(stderr, warnings ? Logging.Warn : Logging.Error)
    for (operator, name, splitting) in configurations
        c0 = cfl_start[(case, operator_name(operator), name, splitting_name(splitting))]
        semi = case == "khi" ? khi_semi(name, operator, splitting) :
               vortex_semi(name, operator, splitting)
        errors = case == "vortex"
        @printf("\n## %s %s %s %s  c0 %g\n", case, operator_name(operator), name,
                splitting_name(splitting), c0)
        ref = nothing
        function runcfl(c; reference = false)
            r = with_logger(() -> fixed_cfl_run(semi, T, c; errors), logger)
            r = merge(check_accuracy(r, ref, errtol), (; reference))
            @printf("%s cfl %.6g  pass %-5s  t %.6g  nsteps %d  nf %d  dtmin %.4e  dtmax %.4e  L2 %.4e  Linf %.4e  wall %.1f s%s\n",
                    reference ? "ref run" : "run", r.cfl, r.passed, r.t, r.nsteps, r.nf,
                    r.dt_min, r.dt_max, r.l2, r.linf, r.wall,
                    r.failure == "none" ? "" :
                    r.failure == "positivity" ?
                    @sprintf("  FAIL positivity (min rho %.3e, min p %.3e)", r.rho_min,
                             r.p_min) : "  FAIL " * r.failure)
            flush(stdout)
            return r
        end
        prior_runs = NamedTuple[]
        if case == "vortex"
            c = c0 / 2
            while c >= floor
                r = runcfl(c; reference = true)
                push!(prior_runs, r)
                r.passed && (ref = (; r.cfl, r.l2, r.linf); break)
                c /= down
            end
        end
        res = if case == "vortex" && ref === nothing
            (; status = "FAILING", cfl_max = 0.0, cfl_fail = c0 / 2, robust = 0.0,
             runs = prior_runs)
        else
            cfl_search(runcfl, c0; rel, floor, up, down, checks, prior_runs)
        end
        status = res.status
        # A failed run below a passed one
        passed_max = maximum((r.cfl for r in res.runs if r.passed); init = 0.0)
        any(r -> !r.passed && r.cfl < passed_max, res.runs) && (status *= "_NONMONOTONE")
        # Consistency of the vortex reference: passed runs well below CFL_max agree in L2
        spread = NaN
        if case == "vortex" && ref !== nothing
            l2s = [r.l2 for r in res.runs if r.passed && r.cfl <= 0.95 * res.cfl_max]
            spread = isempty(l2s) ? NaN : maximum(l2 -> abs(l2 / ref.l2 - 1), l2s)
            spread > errtol && (status *= "_REF_MISMATCH")
        end
        i = findfirst(r -> r.passed && r.cfl == res.robust, res.runs)
        best = i === nothing ? nothing : res.runs[i]
        get_best(f) = best === nothing ? NaN : f(best)
        @printf("RESULT %s %s %s %s  status %s  cfl_max %.6g  cfl_fail %.6g  robust %.6g  nsteps %s  rhs %s  L2 %.4e  Linf %.4e  runs %d\n",
                case, operator_name(operator), name, splitting_name(splitting), status,
                res.cfl_max, res.cfl_fail, res.robust,
                best === nothing ? "-" : string(best.nsteps),
                best === nothing ? "-" : string(4 * best.nsteps), get_best(r -> r.l2),
                get_best(r -> r.linf), length(res.runs))
        flush(stdout)
        parameters = tuned_parameters(case, operator, name, splitting, T, c0, rel, floor, up,
                                      down, checks, errtol)
        write_data(tuned_data_file(datadir, case, operator, name, splitting, T, "runs"),
                   parameters,
                   ("reference", "cfl", "passed", "t", "nsteps", "nf", "dt_min", "dt_max",
                    "l2", "linf", "failure", "rho_min", "p_min", "wall"),
                   [(r.reference, repr(r.cfl), r.passed, repr(r.t), r.nsteps, r.nf,
                     repr(r.dt_min), repr(r.dt_max), repr(r.l2), repr(r.linf), r.failure,
                     repr(r.rho_min), repr(r.p_min), repr(r.wall)) for r in res.runs])
        write_data(tuned_data_file(datadir, case, operator, name, splitting, T, "result"),
                   parameters,
                   ("status", "cfl_max", "cfl_fail", "robust", "nsteps", "rhs", "l2", "linf",
                    "l2_reference", "l2_spread", "runs"),
                   [(status, repr(res.cfl_max), repr(res.cfl_fail), repr(res.robust),
                     best === nothing ? "NaN" : best.nsteps,
                     best === nothing ? "NaN" : 4 * best.nsteps,
                     repr(get_best(r -> r.l2)), repr(get_best(r -> r.linf)),
                     repr(ref === nothing ? NaN : ref.l2), repr(spread), length(res.runs))])
    end
    return nothing
end

"""
    cartesian_reduction(; kwargs...)

Relative difference `max |du_U - du_T| / max |du_T|` between the right-hand side of each of
the dissipation `variants` on a Cartesian `UnstructuredMesh2D` (`du_U`) and that of
Trixi.jl's built-in upwind FDSBP scheme on a `TreeMesh` with the same square elements
(`du_T`): 4 x 4 elements of size `H = L / 4` for the domain lengths `lengths`, Dirichlet
boundary conditions, a smooth state with subsonic and supersonic regions,
`accuracy_order = 4`, `num_nodes = 17`. Each value is the maximum over three meshes:
aligned elements, elements whose local coordinate axes are turned by multiples of 90
degrees, and the mesh rotated by 30 degrees (with the state rotated accordingly). Prints one
line per case and a summary.
"""
function cartesian_reduction(; operators = OPERATORS, accuracy_order = 4, num_nodes = 17,
                             variants = MAIN_VARIANTS, splittings = (LF, VH, DT),
                             lengths = (8.0, 2.0, 0.5))
    configurations = (("aligned", e -> 0, 0.0), ("turned", e -> mod(e, 4), 0.0),
                      ("rotated30", e -> 0, pi / 6))
    println("# Relative difference of the RHS on a Cartesian UnstructuredMesh2D (variants) ",
            "and on a TreeMesh (built-in), p = $accuracy_order, N = $num_nodes, maximum over ",
            join(first.(configurations), ", "))
    differences = Dict{Any, Float64}()
    for operator in operators
        D = upwind_operator(operator, accuracy_order, num_nodes)
        for name in variants, splitting in splittings, L in lengths
            supports(dissipation_variant(name), splitting) || continue
            diff = maximum(cartesian_difference(dissipation_variant(name), splitting, D, L,
                                                turn, angle)
                           for (_, turn, angle) in configurations)
            differences[(operator, name, splitting, L)] = diff
            @printf("%-8s %-20s %s  H = %5.3f  |Ja| = %6.4f  rel. diff %.1e\n",
                    operator_name(operator), name, splitting_name(splitting), L / 4, L / 8,
                    diff)
        end
        flush(stdout)
    end
    println("\n# Maximum relative difference")
    groups = (("all variants except original and LF-element",
               name -> !(name in ("original", "LF-element")), L -> true),
              ("original, H = 2 (|Ja| = 1)", ==("original"), ==(8.0)),
              ("original, H < 2", ==("original"), <(8.0)),
              ("LF-element", ==("LF-element"), L -> true))
    for (label, select_name, select_L) in groups
        values = [d for ((_, name, _, L), d) in differences if select_name(name) && select_L(L)]
        isempty(values) && continue
        @printf("%-45s  min %.1e  max %.1e\n", label, minimum(values), maximum(values))
    end
    return nothing
end

# Smooth state on [0, 1]^2 with subsonic and supersonic regions (primitive variables)
function prim_cartesian(x)
    return SVector(1 + 0.2 * sinpi(2 * x[1]) * cospi(2 * x[2]), 1.1 + 0.3 * cospi(2 * x[2]),
                   -0.4 + 0.9 * sinpi(2 * x[1]), 1 + 0.1 * cospi(2 * x[1]))
end

# Nodal values of `du` (variable, i, j, element) keyed by the element midpoint and the node
# position, both rotated back by `Q'` and scaled by 1 / L; interface nodes belong to several
# elements, so the midpoint is part of the key. Momentum components are rotated back.
function node_table(x, du, Q, L)
    table = Dict{NTuple{4, Int}, SVector{4, Float64}}()
    for e in axes(x, 4)
        num_nodes = length(axes(x, 2)) * length(axes(x, 3))
        mid = Q' * SVector(sum(view(x, 1, :, :, e)), sum(view(x, 2, :, :, e))) / num_nodes
        for j in axes(x, 3), i in axes(x, 2)
            y = Q' * SVector(x[1, i, j, e], x[2, i, j, e])
            m = Q' * SVector(du[2, i, j, e], du[3, i, j, e])
            table[Tuple(round.(Int, 1.0e6 * [mid; y] / L))] = SVector(du[1, i, j, e], m[1],
                                                                      m[2], du[4, i, j, e])
        end
    end
    return table
end

function cartesian_difference(dissipation, splitting, D, L, turn, angle)
    n = 4
    num_nodes = size(D.minus, 1)
    R = SMatrix{2, 2}(cos(angle), sin(angle), -sin(angle), cos(angle))
    ic_tree(x, t, equations) = prim2cons(prim_cartesian(x / L), equations)
    function ic_unstructured(x, t, equations)
        p = prim_cartesian(R' * x / L)
        v = R * SVector(p[2], p[3])
        return prim2cons(SVector(p[1], v[1], v[2], p[4]), equations)
    end
    h = L / n
    file = write_quad_mesh(joinpath(MESHDIR, "cartesian.mesh"), n,
                           (i, j) -> R * [(i - 1) * h, (j - 1) * h]; turn,
                           names = ntuple(_ -> "Outer", 4))
    mesh_u = UnstructuredMesh2D(file)
    mesh_t = TreeMesh((0.0, 0.0), (L, L); initial_refinement_level = 2,
                      periodicity = false)
    bc_u = BoundaryConditionDirichlet(ic_unstructured)
    bc_t = BoundaryConditionDirichlet(ic_tree)
    semi_u = SemidiscretizationHyperbolic(mesh_u, EQUATIONS, ic_unstructured,
                                          variant_solver(dissipation, splitting, D);
                                          boundary_conditions = (; Outer = bc_u))
    solver_t = FDSBP(D;
                     surface_integral = SurfaceIntegralStrongForm(FluxUpwind(splitting)),
                     volume_integral = VolumeIntegralUpwind(splitting))
    semi_t = SemidiscretizationHyperbolic(mesh_t, EQUATIONS, ic_tree, solver_t;
                                          boundary_conditions = (; x_neg = bc_t,
                                                                 x_pos = bc_t,
                                                                 y_neg = bc_t,
                                                                 y_pos = bc_t))
    du_u = rhs(semi_u, Trixi.compute_coefficients(0.0, semi_u))
    du_t = rhs(semi_t, Trixi.compute_coefficients(0.0, semi_t))
    a = node_table(semi_u.cache.elements.node_coordinates, nodal_array(du_u, semi_u), R, L)
    b = node_table(semi_t.cache.elements.node_coordinates, nodal_array(du_t, semi_t),
                   one(R), L)
    length(a) == length(b) == n^2 * num_nodes^2 && keys(a) == keys(b) ||
        error("node identification failed")
    return maximum(maximum(abs, a[k] - b[k]) for k in keys(b)) /
           maximum(maximum(abs, v) for v in values(b))
end

# Largest degree j <= 14 such that row i of A maps the monomials y^k, k <= j, of the local
# coordinate y = (x - x_i) / Δξ exactly: to k y^(k-1) / Δξ (`derivative = true`) or to 0
# (`derivative = false`). Local coordinates keep the entries O(1), so that a fixed relative
# tolerance separates exact from inexact degrees.
function row_exactness(A, x, i, dxi; derivative = true, tol = 1.0e-10)
    y = (x .- x[i]) ./ dxi
    row = A[i, :] .* dxi
    degree = -1
    for j in 0:14
        target = derivative ? (j == 0 ? 0.0 : j * y[i]^(j - 1)) : 0.0
        value = sum(row .* y .^ j)
        scale = sum(abs.(row) .* abs.(y) .^ j)
        abs(value - target) > tol * max(scale, 1) && break
        degree = j
    end
    return degree
end

"""
    operator_exactness(; operators = OPERATORS, accuracy_orders = 2:9, num_nodes = 41)

Polynomial exactness of the upwind operators `D^±`, of `D = (D^+ + D^-) / 2`, and of the
dissipation operator `K = (D^- - D^+) / 2` (`K y^j = 0`) on `num_nodes` nodes, separately
for the interior rows (rows with the stencil of the middle row) and the boundary rows
(minimum over the rows), together with the number `b` of boundary rows at each end and
checks that `M K` is symmetric and positive semidefinite. Prints one line per operator.
"""
function operator_exactness(; operators = OPERATORS, accuracy_orders = 2:9, num_nodes = 41)
    println("# Exactness degrees (interior rows / boundary rows), N = $num_nodes")
    for operator in operators, p in accuracy_orders
        D = upwind_operator(operator, p, num_nodes)
        x = collect(SummationByPartsOperators.grid(D))
        Dp = Matrix(D.plus)
        Dm = Matrix(D.minus)
        Base.require_one_based_indexing(x, Dp, Dm)
        Dc = (Dp + Dm) / 2
        K = (Dm - Dp) / 2
        S = mass_matrix(D) * K
        mid = num_nodes ÷ 2
        # interior rows: the same stencil as the middle row
        is_interior = map(axes(Dp, 1)) do i
            all(-8:8) do k
                all((Dp, Dm)) do A
                    a = checkbounds(Bool, A, i, i + k) ? A[i, i + k] : 0.0
                    isapprox(a, A[mid, mid + k]; atol = 1.0e-12 * abs(A[mid, mid]) + 1.0e-13)
                end
            end
        end
        rows_interior = findall(is_interior)
        rows_boundary = findall(!, is_interior)
        b = findfirst(is_interior) - 1
        dxi = x[mid + 1] - x[mid]
        exactness(A, rows; derivative = true) = minimum(row_exactness(A, x, i, dxi;
                                                                      derivative)
                                                        for i in rows)
        symmetry = norm(S - S') / norm(S)
        min_eigenvalue = minimum(eigvals(Symmetric((S + S') / 2))) / norm(S)
        @printf("%-8s p = %d  b = %2d | D+: %2d / %2d | D-: %2d / %2d | D: %2d / %2d | K: %2d / %2d | ‖MK - (MK)ᵀ‖/‖MK‖ %.1e, min eig(MK)/‖MK‖ %.1e\n",
                operator_name(operator), p, b,
                exactness(Dp, rows_interior), exactness(Dp, rows_boundary),
                exactness(Dm, rows_interior), exactness(Dm, rows_boundary),
                exactness(Dc, rows_interior), exactness(Dc, rows_boundary),
                exactness(K, rows_interior; derivative = false),
                exactness(K, rows_boundary; derivative = false), symmetry, min_eigenvalue)
    end
    return nothing
end

"""
    kelvin_helmholtz_table(; kwargs...)

Rows of the Kelvin-Helmholtz table of the paper (LaTeX), assembled from the result files of
`kelvin_helmholtz` (warped mesh, `num_nodes = 17`, and the other `sweep_num_nodes`),
`cost_per_rhs` (state "khi", mean over the runs `cost_runs` of the ratio of the median
times by default; `statistic = "min"` uses the minima), and
`tuned_time_steps(case = "khi")`, all with their default parameters unless given here;
fails if a file is missing or was written with other parameters, and for other
`accuracy_order` or `num_nodes` than 4 and 17 (those of the tuned CFL numbers). Columns: RHS evaluations
with the PID controller (final time in parentheses if the run stopped early)
for both operators and all splittings; time per RHS relative to element-scaled (range over
the operators and splittings); completed runs of the sweep over `sweep_num_nodes`;
estimated total cost (time per RHS relative to element-scaled times the RHS evaluations at
the robust CFL number) with CFL-based time steps at the tuned CFL number relative to element-scaled (range over
the configurations in which both completed, followed by their number in parentheses if
fewer than all; "fails" if none). Also prints, per
configuration, the ratios of the RHS evaluations and the estimated total costs with the
PID controller and with CFL-based time steps at the tuned CFL number.
"""
function kelvin_helmholtz_table(; operators = OPERATORS,
                                variants = (MAIN_VARIANTS..., "TreeMesh"),
                                splittings = (LF, VH, DT), accuracy_order = 4,
                                num_nodes = 17, sweep_num_nodes = (9, 13, 17, 25),
                                T = 100.0, tol = 1.0e-6, statistic = "median",
                                cost_runs = (1, 2),
                                rel = 0.04, floor = 0.2, up = 1.25, down = 1.5,
                                checks = (0.9, 0.8), errtol = 0.01, cfl_start = CFL_START,
                                datadir = DATADIR)
    statistic in ("median", "min") ||
        throw(ArgumentError("statistic must be \"median\" or \"min\""))
    ratio_column = statistic == "median" ? "ratio_median" : "ratio_min"
    "element-scaled" in variants ||
        throw(ArgumentError("the ratios refer to element-scaled, which must be in `variants`"))
    # `tuned_time_steps(case = "khi")` uses the defaults of `khi_semi`, and its result files
    # do not record the order or the number of nodes.
    (accuracy_order, num_nodes) == (4, 17) ||
        throw(ArgumentError("the tuned CFL numbers exist only for accuracy_order = 4 and " *
                            "num_nodes = 17, got $accuracy_order and $num_nodes"))
    supported(name, splitting) = name == "TreeMesh" ||
                                 supports(dissipation_variant(name), splitting)

    function pid(operator, name, splitting; N = num_nodes)
        file = kelvin_helmholtz_data_file(datadir, "warped", operator, accuracy_order, N,
                                          name, splitting, T)
        return read_row(file;
                        parameters = kelvin_helmholtz_parameters("warped", operator,
                                                                 accuracy_order, N, name,
                                                                 splitting, T, tol))
    end
    cost_rows = Dict((operator, splitting, run) => read_data(cost_data_file(datadir, operator,
                                                                            "khi",
                                                                            accuracy_order,
                                                                            num_nodes,
                                                                            splitting, run);
                                                             parameters = cost_parameters(operator,
                                                                                          "khi",
                                                                                          accuracy_order,
                                                                                          num_nodes,
                                                                                          splitting))
                     for operator in operators, splitting in splittings, run in cost_runs)
    # Mean over the runs of `cost_per_rhs` of the ratio to element-scaled
    function cost_ratio(operator, name, splitting)
        ratios = map(cost_runs) do run
            rows = cost_rows[(operator, splitting, run)]
            i = findfirst(r -> r["variant"] == name, rows)
            i === nothing && error("no time per RHS of $name for $(operator_name(operator)), ",
                                   "$(splitting_name(splitting)), run $run")
            return parse(Float64, rows[i][ratio_column])
        end
        return sum(ratios) / length(ratios)
    end
    function tuned(operator, name, splitting)
        c0 = cfl_start[("khi", operator_name(operator), name, splitting_name(splitting))]
        return read_row(tuned_data_file(datadir, "khi", operator, name, splitting, T,
                                        "result");
                        parameters = tuned_parameters("khi", operator, name, splitting, T, c0,
                                                      rel, floor, up, down, checks, errtol))
    end
    tuned_rhs(r) = parse(Float64, r["rhs"])
    # A nonmonotone search can end with status "OK" but without a robust CFL number
    function tuned_ok(r)
        robust = parse(Float64, r["robust"])
        return startswith(r["status"], "OK") && isfinite(robust) && robust > 0 &&
               isfinite(tuned_rhs(r)) && tuned_rhs(r) > 0
    end
    format_range(values) = isempty(values) ? "--" :
                           @sprintf("%.2f", minimum(values)) *
                           (round(minimum(values); digits = 2) ==
                            round(maximum(values); digits = 2) ? "" :
                            @sprintf("--%.2f", maximum(values)))

    println("% Kelvin-Helmholtz table: PID RHS evaluations (final time), ",
            "time/RHS (", statistic, ", state khi), sweep N = ", join(sweep_num_nodes, ", "),
            ", total cost with CFL-based time steps at the tuned CFL number relative to element-scaled")
    for name in variants
        cells = String[]
        for operator in operators, splitting in splittings
            supported(name, splitting) || (push!(cells, "--"); continue)
            r = pid(operator, name, splitting)
            push!(cells,
                  r["completed"] == "true" ?
                  r["nf"] :
                  @sprintf("(%.2f)", parse(Float64, r["tend"])))
        end
        if name == "TreeMesh"
            push!(cells, "--")
        else
            ratios = [cost_ratio(operator, name, splitting)
                      for operator in operators for splitting in splittings
                      if supported(name, splitting)]
            push!(cells, name == "element-scaled" ? "1" : format_range(ratios))
        end
        runs = [pid(operator, name, splitting; N)["completed"] == "true"
                for operator in operators for N in sweep_num_nodes
                for splitting in splittings if supported(name, splitting)]
        push!(cells, "$(count(runs))/$(length(runs))")
        if name == "TreeMesh"
            results = [tuned(operator, name, splitting)
                       for operator in operators for splitting in splittings]
            push!(cells, "$(count(tuned_ok, results))/$(length(results))")
        else
            totals = Float64[]
            num_cases = 0
            for operator in operators, splitting in splittings
                supported(name, splitting) || continue
                num_cases += 1
                r = tuned(operator, name, splitting)
                r_es = tuned(operator, "element-scaled", splitting)
                tuned_ok(r) && tuned_ok(r_es) || continue
                push!(totals,
                      cost_ratio(operator, name, splitting) * tuned_rhs(r) / tuned_rhs(r_es))
            end
            # Number of cases in parentheses if not all cases have a stable CFL number
            push!(cells,
                  isempty(totals) ? "fails" :
                  (name == "element-scaled" ? "1" : format_range(totals)) *
                  (length(totals) < num_cases ? " ($(length(totals))/$num_cases)" : ""))
        end
        label = name == "TreeMesh" ? "Cartesian" :
                name == "original" ? "\\vorig{}" :
                name == "element-scaled" ? "\\vel{}" :
                name == "line-frozen" ? "\\vlf{}" :
                name == "mean-corr(elem-ref)" ? "\\vmc{}" : name
        println("  ", label, " & ", join(cells, " & "), " \\\\")
    end

    println("\n# Per operator and splitting: RHS evaluations of element-scaled / variant ",
            "with the PID controller; estimated total cost relative to element-scaled with ",
            "the PID controller and with CFL-based time steps; RHS evaluations with CFL-based ",
            "time steps / with the PID controller; status of the tuned search")
    for operator in operators, splitting in splittings
        es = pid(operator, "element-scaled", splitting)
        es["completed"] == "true" ||
            error("element-scaled did not complete for $(operator_name(operator)), ",
                  "$(splitting_name(splitting))")
        nf_es = parse(Int, es["nf"])
        rt_es = tuned(operator, "element-scaled", splitting)
        for name in variants
            supported(name, splitting) || continue
            r = pid(operator, name, splitting)
            rt = tuned(operator, name, splitting)
            pid_done = r["completed"] == "true"
            nf = parse(Int, r["nf"])
            ratio = name == "TreeMesh" ? NaN : cost_ratio(operator, name, splitting)
            @printf("%-7s %s %-20s  nf(es)/nf %s  total PID %s  total tuned %s  RHS tuned/PID %s  tuned status %s\n",
                    operator_name(operator), splitting_name(splitting), name,
                    pid_done ? @sprintf("%.2f", nf_es / nf) : "-",
                    pid_done && !isnan(ratio) ? @sprintf("%.2f", ratio * nf / nf_es) : "-",
                    tuned_ok(rt) && tuned_ok(rt_es) && !isnan(ratio) ?
                    @sprintf("%.2f", ratio * tuned_rhs(rt) / tuned_rhs(rt_es)) : "-",
                    tuned_ok(rt) && pid_done ? @sprintf("%.2f", tuned_rhs(rt) / nf) : "-",
                    rt["status"])
        end
    end
    return nothing
end


#####################################################################
# Solid-body rotation on an annulus
#
# The annulus R_INNER <= r <= R_OUTER is meshed by `n_theta` x `n_r` curved elements. The
# element coordinate ξ runs radially and η angularly (counterclockwise), so that the
# elements are right-handed. Direction 2 is the angular direction: Ja^2 = (-y_ξ, x_ξ) is
# tangential and turns along the angular grid lines by the element angle 2π / n_theta,
# whereas Ja^1 has a fixed direction along the radial grid lines.

const R_INNER = 1.0
const R_OUTER = 2.0

annulus_map(s, t) = (R_INNER + (R_OUTER - R_INNER) * s) * SVector(cospi(2 * t), sinpi(2 * t))

# ISM-V2 mesh file of the annulus with `n_theta` elements in the angular and `n_r` elements
# in the radial direction. Element (i, j), i = 1:n_r radial, j = 1:n_theta angular, is the
# image of [(i - 1) / n_r, i / n_r] x [(j - 1) / n_theta, j / n_theta] under `annulus_map`.
# Every side is a curve given at `polydeg + 1` Chebyshev-Gauss-Lobatto nodes. The angular
# closure t = 1 ~ t = 0 consists of ordinary interior interfaces. The boundaries are named
# `Inner` (r = R_INNER) and `Outer` (r = R_OUTER). Edges are identified by their position in
# the element grid and not by their end vertices: for n_theta = 2, two different arcs share
# both end vertices.
function write_annulus_mesh(file, n_theta, n_r; polydeg = 8)
    n_theta >= 2 || throw(ArgumentError("n_theta must be at least 2, got $n_theta"))
    n_r >= 1 || throw(ArgumentError("n_r must be at least 1, got $n_r"))
    jw(j) = mod1(j, n_theta)
    id(i, j) = i + (jw(j) - 1) * (n_r + 1) # vertex (radial i = 1:n_r+1, angular j)
    nodes = [annulus_map((i - 1) / n_r, (j - 1) / n_theta)
             for j in 1:n_theta for i in 1:(n_r + 1)]
    elems = [(i, j) for j in 1:n_theta for i in 1:n_r]
    corners(i, j) = (id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1))
    # Edge keys: radial edge (:rad, i, j) from vertex (i, j) to (i + 1, j); angular edge
    # (:ang, i, j) from vertex (i, j) to (i, j + 1)
    function side_key(i, j, s)
        s == 1 && return (:rad, i, jw(j))
        s == 2 && return (:ang, i + 1, jw(j))
        s == 3 && return (:rad, i, jw(j + 1))
        return (:ang, i, jw(j))
    end
    # Start and end vertex of side s in the direction of the element coordinate
    function side_vertices(i, j, s)
        c = corners(i, j)
        s == 1 && return (c[1], c[2])
        s == 2 && return (c[2], c[3])
        s == 3 && return (c[4], c[3])
        return (c[1], c[4])
    end
    edges = Dict{Tuple{Symbol, Int, Int}, Vector{NTuple{4, Int}}}()
    order = Tuple{Symbol, Int, Int}[]
    for (e, (i, j)) in enumerate(elems), s in 1:4
        k = side_key(i, j, s)
        haskey(edges, k) || push!(order, k)
        a, b = side_vertices(i, j, s)
        push!(get!(edges, k, NTuple{4, Int}[]), (e, s, a, b))
    end
    all(k -> length(edges[k]) == (k[1] == :ang && k[2] in (1, n_r + 1) ? 1 : 2), order) ||
        error("inconsistent edge multiplicities in the annulus mesh")
    ξ = cgl_nodes(polydeg)
    function curve_point(i, j, s, r)
        σ = (1 + r) / 2
        s == 1 && return annulus_map((i - 1 + σ) / n_r, (j - 1) / n_theta)
        s == 2 && return annulus_map(i / n_r, (j - 1 + σ) / n_theta)
        s == 3 && return annulus_map((i - 1 + σ) / n_r, j / n_theta)
        return annulus_map((i - 1) / n_r, (j - 1 + σ) / n_theta)
    end
    function boundary_name(i, j, s)
        length(edges[side_key(i, j, s)]) == 2 && return "---"
        s == 4 && return "Inner"
        s == 2 && return "Outer"
        error("unexpected boundary side $s of element ($i, $j)")
    end
    open(file, "w") do io
        println(io, "ISM-V2")
        println(io, length(nodes), " ", length(order), " ", length(elems), " ", polydeg)
        foreach(x -> println(io, repr(x[1]), " ", repr(x[2]), " 0.0"), nodes)
        for k in order
            v = edges[k]
            (e, s, a, b) = v[1]
            if length(v) == 1
                println(io, "$a $b $e 0 $s 0")
            else
                (e2, s2, a2, b2) = v[2]
                (a2 == a && b2 == b) || (a2 == b && b2 == a) ||
                    error("edge $k: vertices ($a, $b) and ($a2, $b2) do not match")
                # For n_theta = 2, both elements traverse the radial edges in the same
                # direction.
                println(io, "$a $b $e $e2 $s ", a2 == a ? s2 : -s2)
            end
        end
        for (i, j) in elems
            println(io, join(corners(i, j), " "))
            println(io, "1 1 1 1")
            for s in 1:4, r in ξ
                x = curve_point(i, j, s, r)
                println(io, repr(x[1]), " ", repr(x[2]), " 0.0")
            end
            println(io, join([boundary_name(i, j, s) for s in 1:4], " "))
        end
    end
    return file
end

# Isentropic (homentropic) solid-body rotation, an exact steady solution of the Euler
# equations: v = ω (-y, x), p = K ρ^γ with ρ(1) = 1 and K = a1² / γ. From p' = ρ ω² r, the
# speed of sound a satisfies a²(r) = a1² + (γ - 1) / 2 ω² (r² - 1) and ρ = (a² / a1²)^(1 / (γ - 1)).
# The angular Mach number is M(r) = ω r / a(r).
struct IsentropicRotation{T}
    omega::T
    a1sq::T
end

function (rot::IsentropicRotation)(x, t, equations)
    (; omega, a1sq) = rot
    gamma = equations.gamma
    r2 = x[1]^2 + x[2]^2
    asq = a1sq + 0.5 * (gamma - 1) * omega^2 * (r2 - 1)
    rho = (asq / a1sq)^(1 / (gamma - 1))
    return prim2cons(SVector(rho, -omega * x[2], omega * x[1], a1sq / gamma * rho^gamma),
                     equations)
end

# isen-subsonic: M(1) = 0.25, M(2) = 0.5.
# isen-transonic: M = 1 at r = 1.5, M(1) = 0.71, M(2) = 1.24 (a1² = ω² ((3 - γ) / 2 r² +
# (γ - 1) / 2) at r = 1.5).
const ANNULUS_STATES = ("isen-transonic" => IsentropicRotation(1.0, 0.8 * 1.5^2 + 0.2),
                        "isen-subsonic" => IsentropicRotation(1.0, 15.4))

function annulus_state(name)
    for (n, state) in ANNULUS_STATES
        n == name && return state
    end
    throw(ArgumentError("unknown state \"$name\"; known states: " *
                        join(first.(ANNULUS_STATES), ", ")))
end

# Dirichlet data from the exact solution on both circles
function annulus_semi(mesh, solver, state)
    bc = BoundaryConditionDirichlet(state)
    semi = SemidiscretizationHyperbolic(mesh, EQUATIONS, state, solver;
                                        boundary_conditions = (; Inner = bc, Outer = bc))
    return check_jacobian(semi)
end

# One revolution (T = 2π, ω = 1) of the steady rotation `state` on the annulus mesh with
# `n_theta` x `n_r` elements, with SSPRK43 and a PID step size controller; steps with
# non-finite stage values are rejected by `isoutofdomain` as in `solve_ssprk43`. The end
# time is hit exactly. The error against the exact solution is the one of `error_norms`;
# it is NaN if the run did not reach T. Exceptions are not caught.
function annulus_rotation_run(state, n_theta, n_r, solver; tol = 1.0e-8, polydeg = 8)
    T = 2π
    meshfile = joinpath(MESHDIR, "annulus_t$(n_theta)_r$(n_r)_p$(polydeg).mesh")
    isfile(meshfile) || write_annulus_mesh(meshfile, n_theta, n_r; polydeg)
    semi = annulus_semi(UnstructuredMesh2D(meshfile), solver, state)
    u_exact = Trixi.compute_coefficients(0.0, semi)
    integrator = init(semidiscretize(semi, (0.0, T)), SSPRK43(); abstol = tol, reltol = tol,
                      save_everystep = false, tstops = [T], maxiters = 10_000_000,
                      controller = PIDController(0.55, -0.27, 0.05),
                      isoutofdomain = (u, p, t) -> any(!isfinite, u))
    step!(integrator, T - integrator.t, true)
    done = integrator.t ≈ T &&
           integrator.sol.retcode in (ReturnCode.Default, ReturnCode.Success)
    e_max, e_l2 = done ? error_norms(semi, integrator.u, u_exact) : (NaN, NaN)
    st = integrator.stats
    return (; done, tend = integrator.t, e_l2, e_max, nf = st.nf, naccept = st.naccept,
            nreject = st.nreject, retcode = string(integrator.sol.retcode))
end

"""
    annulus_rotation(; kwargs...)

Steady isentropic solid-body rotations on the annulus `1 <= r <= 2` (`states`:
`"isen-transonic"`, with angular Mach number 0.71 to 1.24, and `"isen-subsonic"`, with 0.25
to 0.5) with `accuracy_order = 4` and `num_nodes = 13`, on meshes with
`(n_theta, n_r)` elements in the angular and radial direction (`meshes`; `n_theta`
elements span an angle of `2π / n_theta` each, so that the frozen normal of `line-frozen`
turns by up to `π / n_theta` against the local metric terms). The sides of the elements are
polynomial curves of degree 8, and both circles carry Dirichlet data from the exact
solution. One revolution (`T = 2π`) is computed with SSPRK43 and a PID step size controller
with tolerance `tol`. Prints the discrete L2 error of all conserved variables (`error_norms`)
and the number of RHS evaluations, and writes one file per state, operator, variant, and
splitting to `<datadir>/annulus_rotation/` as soon as its runs are done; fails before the
first run if one of these files exists, unless `overwrite = true`. A run that does not reach
`T` is recorded with the error NaN and its return code. `annulus_rotation_table` prints the
error ratios of `line-frozen` to `element-scaled`.
"""
function annulus_rotation(; states = first.(ANNULUS_STATES), operators = OPERATORS,
                          accuracy_order = 4, num_nodes = 13,
                          meshes = ((2, 1), (4, 2), (8, 4), (16, 8)),
                          variants = MAIN_VARIANTS, splittings = (LF, VH, DT), tol = 1.0e-8,
                          datadir = DATADIR, overwrite = false)
    configurations = [(state, operator, name, splitting)
                      for state in states for operator in operators for name in variants
                      for splitting in splittings
                      if supports(dissipation_variant(name), splitting)]
    files = [annulus_rotation_data_file(datadir, state, operator, accuracy_order, num_nodes,
                                        name, splitting, meshes)
             for (state, operator, name, splitting) in configurations]
    check_new_files(files, overwrite)
    @printf("# Annulus solid-body rotation, p = %d, N = %d, T = 2π, tol = %g\n",
            accuracy_order, num_nodes, tol)
    println("# Columns: meshes (n_theta, n_r) = ", join(meshes, ", "),
            "; L2 error of all conserved variables; nf of SSPRK43")
    for ((state, operator, name, splitting), file) in zip(configurations, files)
        D = upwind_operator(operator, accuracy_order, num_nodes)
        solver = variant_solver(dissipation_variant(name), splitting, D)
        res = [annulus_rotation_run(annulus_state(state), nt, nr, solver; tol)
               for (nt, nr) in meshes]
        println(@sprintf("%-14s %-7s %-20s %s  L2 ", state, operator_name(operator), name,
                         splitting_name(splitting)),
                join([@sprintf("%.3e", r.e_l2) for r in res], " "),
                "  nf ", join([r.nf for r in res], " "),
                "  completed ", join([r.done for r in res], " "))
        flush(stdout)
        rows = [(nt, nr, repr(r.e_l2), repr(r.e_max), r.done, repr(r.tend), r.nf, r.naccept,
                 r.nreject, r.retcode) for ((nt, nr), r) in zip(meshes, res)]
        write_data(file,
                   annulus_rotation_parameters(state, operator, accuracy_order, num_nodes,
                                               name, splitting, meshes, tol),
                   ("n_theta", "n_r", "error_l2", "error_max", "completed", "tend", "nf",
                    "naccept", "nreject", "retcode"), rows)
    end
    return nothing
end

mesh_string(meshes) = join(("$(nt)x$(nr)" for (nt, nr) in meshes), ",")

function annulus_rotation_parameters(state, operator, accuracy_order, num_nodes, name,
                                     splitting, meshes, tol)
    return (; experiment = "annulus_rotation", state, operator = operator_name(operator),
            accuracy_order, num_nodes, variant = name, splitting = splitting_name(splitting),
            meshes = mesh_string(meshes), tol)
end

function annulus_rotation_data_file(datadir, state, operator, accuracy_order, num_nodes, name,
                                    splitting, meshes)
    return joinpath(datadir, "annulus_rotation",
                    join((state, operator_name(operator), "p$(accuracy_order)",
                          "N$(num_nodes)", file_component(name), splitting_name(splitting),
                          "m" * replace(mesh_string(meshes), "," => "-")), "_") * ".txt")
end

"""
    annulus_rotation_table(; kwargs...)

Prints, from the result files of `annulus_rotation` with the same keyword arguments, for each
state, operator, and splitting the L2 errors of all variants on all meshes and the ratio of
the error of `line-frozen` to that of `element-scaled` on each mesh with its range.
Afterwards, prints the range of the ratio over all meshes for each state and splitting for
each operator and for both operators together. Fails if a file is missing or was written with
other parameters; runs that did not reach `T` have the error NaN and are left out of the
ranges (their number is printed).
"""
function annulus_rotation_table(; states = first.(ANNULUS_STATES), operators = OPERATORS,
                                accuracy_order = 4, num_nodes = 13,
                                meshes = ((2, 1), (4, 2), (8, 4), (16, 8)),
                                variants = MAIN_VARIANTS, splittings = (LF, VH, DT),
                                tol = 1.0e-8, datadir = DATADIR)
    all(in(variants), ("line-frozen", "element-scaled")) ||
        throw(ArgumentError("`variants` must contain line-frozen and element-scaled"))
    function errors(state, operator, name, splitting)
        file = annulus_rotation_data_file(datadir, state, operator, accuracy_order,
                                          num_nodes, name, splitting, meshes)
        rows = read_data(file;
                         parameters = annulus_rotation_parameters(state, operator,
                                                                  accuracy_order, num_nodes,
                                                                  name, splitting, meshes,
                                                                  tol))
        length(rows) == length(meshes) ||
            error("$file has $(length(rows)) rows, expected $(length(meshes))")
        return [parse(Float64, r["error_l2"]) for r in rows]
    end
    format_range(values) = isempty(values) ? "--" :
                           @sprintf("%.2f-%.2f", minimum(values), maximum(values))
    println("# Annulus solid-body rotation, p = ", accuracy_order, ", N = ", num_nodes,
            ", tol = ", tol, ", meshes (n_theta, n_r) = ", join(meshes, ", "))
    ratios = Dict{Tuple{String, Any, Any}, Vector{Float64}}()
    for state in states
        println("\n# State ", state)
        for operator in operators, splitting in splittings
            println(operator_name(operator), " ", splitting_name(splitting),
                    ": L2 errors on the meshes")
            for name in variants
                supports(dissipation_variant(name), splitting) || continue
                println("  ", rpad(name, 20),
                        join([@sprintf("%.3e", e)
                              for e in errors(state, operator, name, splitting)], " "))
            end
            r = errors(state, operator, "line-frozen", splitting) ./
                errors(state, operator, "element-scaled", splitting)
            println("  ", rpad("line-frozen / element-scaled", 30),
                    join([@sprintf("%.2f", x) for x in r], " "),
                    "  range ", format_range(filter(isfinite, r)),
                    count(!isfinite, r) > 0 ? "  ($(count(!isfinite, r)) runs failed)" : "")
            ratios[(state, operator, splitting)] = r
        end
    end
    println("\n# Range of the ratio line-frozen / element-scaled over all meshes")
    for state in states, splitting in splittings
        parts = [filter(isfinite, ratios[(state, operator, splitting)])
                 for operator in operators]
        println(rpad(state, 15), splitting_name(splitting), "  ",
                join([operator_name(op) * " " * format_range(p)
                      for (op, p) in zip(operators, parts)], "  "),
                "  both ", format_range(reduce(vcat, parts)))
    end
    return nothing
end
