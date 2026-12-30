struct IPNewton{F,Tμ<:Union{Symbol,Number}} <: IPOptimizer{F}
    linesearch!::F
    μ0::Tμ      # Initial value for the barrier penalty coefficient μ
    show_linesearch::Bool
    # TODO: μ0, and show_linesearch were originally in options
end

Base.summary(io::IO, ::IPNewton) = print(io, "Interior Point Newton")

promote_objtype(method::IPNewton, x, autodiff::ADTypes.AbstractADType, inplace::Bool, f::TwiceDifferentiable) = f
promote_objtype(method::IPNewton, x, autodiff::ADTypes.AbstractADType, inplace::Bool, f) =
    TwiceDifferentiable(f, x, real(zero(eltype(x))); autodiff = autodiff)
promote_objtype(method::IPNewton, x, autodiff::ADTypes.AbstractADType, inplace::Bool, f, g) = TwiceDifferentiable(
    f,
    g,
    x,
    real(zero(eltype(x)));
    inplace = inplace,
    autodiff = autodiff,
)
promote_objtype(method::IPNewton, x, autodiff::ADTypes.AbstractADType, inplace::Bool, f, g, h) =
    TwiceDifferentiable(f, g, h, x, real(zero(eltype(x))); inplace = inplace)

# TODO: Add support for InitialGuess from LineSearches
"""
# Interior-point Newton
## Constructor
```julia-repl
IPNewton(; linesearch::Function = Optim.backtrack_constrained_grad,
         μ0::Union{Symbol,Number} = :auto,
         show_linesearch::Bool = false)
```

The initial barrier penalty coefficient `μ0` can be chosen as a number, or set
to `:auto` to let the algorithm decide its value, see `initialize_μ_λ!`.

*Note*: For constrained optimization problems, we recommend
always enabling `allow_f_increases` and `successive_f_tol` in the options passed to `optimize`.
The default is set to `Optim.Options(allow_f_increases = true, successive_f_tol = 2)`.

As of February 2018, the line search algorithm is specialised for constrained
interior-point methods. In future we hope to support more algorithms from
`LineSearches.jl`.

## Description
The `IPNewton` method implements an interior-point primal-dual Newton algorithm for solving
nonlinear, constrained optimization problems. See Nocedal and Wright (Ch. 19, 2006) for a discussion of
interior-point methods for constrained optimization.

## References
The algorithm was [originally written by Tim Holy](https://github.com/JuliaNLSolvers/Optim.jl/pull/303) (@timholy, tim.holy@gmail.com).

 - J Nocedal, SJ Wright (2006), Numerical optimization, second edition. Springer.
 - A Wächter, LT Biegler (2006), On the implementation of an interior-point filter line-search algorithm for large-scale nonlinear programming. Mathematical Programming 106 (1), 25-57.
"""
IPNewton(;
    linesearch::Function = backtrack_constrained_grad,
    μ0::Union{Symbol,Number} = :auto,
    show_linesearch::Bool = false,
) = IPNewton(linesearch, μ0, show_linesearch)

mutable struct IPNewtonState{T,Tx,Tg} <: AbstractBarrierState
    x::Tx                   # Current state
    g_x::Tg                 # Gradient of the objective function at x
    H_x::Matrix{T}          # Hessian of the objective function at x
    f_x::T                  # Value of objective function at x
    x_previous::Tx          # Previous state
    f_x_previous::T         # Value of the objective function at x_previous
    s::Tx                   # Step for x
    # Barrier penalty fields
    μ::T                    # coefficient of the barrier penalty
    μnext::T                # μ for the next iteration
    L_x::T                  # value of the Lagrangian (objective + barrier + equality) at x
    g_L_x::Tg               # gradient of the Lagrangian at x
    H_L_x::Matrix{T}        # Reduced Hessian with the inequality multipliers eliminated
    H_L_raw::Matrix{T}      # Lagrangian Hessian before eliminating inequalities
    L_x_previous::T           # value of the Lagrangian at x_previous
    bstate::BarrierStateVars{T}   # value of slack and λ variables (current "position")
    bgrad::BarrierStateVars{T}    # gradient of slack and λ variables at current "position"
    bstep::BarrierStateVars{T}    # search direction for slack and λ
    constr_c::Vector{T}   # value of the user-supplied constraints at x
    constr_J::Matrix{T}   # value of the user-supplied Jacobian at x
    ev::T                 # equality violation, ∑_i λ_Ei (c*_i - c_i)
    @add_linesearch_fields() # x_ls and alpha
    b_ls::BarrierLineSearchGrad{T}
    gtilde::Tx
    refining::Bool            # Whether the accepted step uses the unperturbed KKT equations
    Htilde::Any               # Positive Cholesky factorization of H from PositiveFactorizations.jl
end

function initial_state(
    method::IPNewton,
    options::Options,
    d::TwiceDifferentiable,
    constraints::TwiceDifferentiableConstraints,
    x0::AbstractArray{T},
) where {T}
    # Check feasibility of the initial state
    mc = nconstraints(constraints)
    constr_c = fill!(Vector{T}(undef, mc), NaN)
    # TODO: When we change to `value!` from NLSolversBase instead of c!
    # we can also update `initial_convergence` for ConstrainedOptimizer in interior.jl
    constraints.c!(constr_c, x0)
    if !isinterior(constraints, x0, constr_c)
        @warn("Initial guess is not an interior point")
        Base.show_backtrace(stderr, backtrace())
        println(stderr)
    end
    # Allocate fields for the objective function
    n = length(x0)

    f_x, g_x, H_x = NLSolversBase.value_gradient_hessian!(d, x0)

    # More constraints
    constr_J = fill!(Matrix{T}(undef, mc, n), NaN)
    constraints.jacobian!(constr_J, x0)
    μ = T(1)
    bstate = BarrierStateVars(constraints.bounds, x0, constr_c)
    bgrad = copy(bstate)
    bstep = copy(bstate)
    # b_ls = BarrierLineSearch(similar(constr_c), similar(bstate))
    b_ls = BarrierLineSearchGrad(copy(constr_c), copy(constr_J), copy(bstate), copy(bstate))

    state = IPNewtonState(
        copy(x0), # Maintain current state in state.x
        copy(g_x), # Store current gradient in state.g_x
        copy(H_x), # Store current Hessian in state.H_x
        f_x, # Store current f in state.f_x
        fill!(similar(x0), NaN), # Maintain previous state in state.x_previous
        oftype(f_x, NaN), # Store previous f in state.f_x_previous
        fill!(similar(x0), NaN), # Maintain current x-search direction in state.s
        μ,
        μ,
        oftype(f_x, NaN), # Store Lagrangian at x
        fill!(similar(g_x), NaN), # Store gradient of Lagrangian at x
        fill!(similar(H_x), NaN), # Store reduced Hessian of Lagrangian at x
        fill!(similar(H_x), NaN), # Store Hessian before elimination
        oftype(f_x, NaN), # Store Lagrangian at x_previous
        bstate,
        bgrad,
        bstep,
        constr_c,
        constr_J,
        T(NaN),
        @initial_linesearch()..., # Maintain a cache for line search results in state.lsr
        b_ls,
        fill!(similar(g_x), NaN), # Modified gradient at x
        false,
        0,
    )

    HcI = hessianI(x0, constraints, 1 ./ bstate.slack_c, 1)
    initialize_μ_λ!(state, constraints.bounds, HcI, method.μ0)

    # Update function value, gradient and Hessian matrix
    update_fgh!(d, constraints, state, method)

    state
end

function update_fgh!(d, constraints::TwiceDifferentiableConstraints, state, method::IPNewton)
    # Compute objective function, gradient and Hessian matrix
    f_x, g_x, H_x = NLSolversBase.value_gradient_hessian!(d, state.x)
    copyto!(state.g_x, g_x)
    copyto!(state.H_x, H_x)
    state.f_x = f_x

    # Compute value and gradient of the Lagrangian
    state.L_x, state.ev = lagrangian_fg!(
        state.g_L_x,
        state.bgrad,
        constraints.bounds,
        state.x,
        state.f_x,
        state.g_x,
        state.constr_c,
        state.constr_J,
        state.bstate,
        state.μ,
    )

    # Calculate the modified gradient (see below)
    update_gtilde!(d, constraints, state, method)

    # Compute the Hessian of the Lagrangian
    update_lagrangian_h!(d, constraints, state, method)

    return nothing
end

function update_gtilde!(
    d,
    constraints::TwiceDifferentiableConstraints,
    state,
    method::IPNewton,
)
    # Calculate the modified x-gradient for the block-eliminated problem
    # gtilde is the gradient for the affine-scaling problem, i.e.,
    # with μ=0, used in the adaptive setting of μ. Once we calculate μ we'll correct it
    (; gtilde, bstate, bgrad) = state
    bounds = constraints.bounds
    copyto!(gtilde, state.g_L_x)
    JIc = view(state.constr_J, bounds.ineqc, :)
    if !isempty(JIc)
        Hssc = Diagonal(bstate.λc ./ bstate.slack_c)
        # TODO: Can we use broadcasting / dot-notation here and eliminate gc?
        gc = JIc' * (Diagonal(bounds.σc) * (bstate.λc - Hssc * bgrad.λc))  # NOT bgrad.slack_c
        gtilde .+= gc
    end
    for (i, j) in enumerate(bounds.ineqx)
        gxi = bounds.σx[i] * (bstate.λx[i] - bgrad.λx[i] * bstate.λx[i] / bstate.slack_x[i])
        gtilde[j] += gxi
    end
    state
end

function lagrangian_x_hessian!(Hxx, constraints, state)
    (; x, bstate) = state
    bounds = constraints.bounds
    # Initialize the Hessian of the Langrangian with the Hessian of the objective function
    copyto!(Hxx, state.H_x)  # objective's Hessian

    # accumulate the constraint second derivatives
    λ = userλ(bstate.λc, constraints)
    λ[bounds.eqc] = -bstate.λcE  # the negative sign is from the Hessian
    # Important! We are assuming that constraints.h! adds the hessian of the
    # non-objective Lagrangian terms to the existing objective Hessian Hxx.
    # This follows the approach by the CUTEst interface
    constraints.h!(Hxx, x, λ)

    return Hxx
end

function update_lagrangian_h!(d, constraints::TwiceDifferentiableConstraints, state, method::IPNewton)
    Hxx, J = state.H_L_x, state.constr_J
    bstate, bounds = state.bstate, constraints.bounds
    n = size(J, 2)

    copyto!(Hxx, lagrangian_x_hessian!(state.H_L_raw, constraints, state))

    # Add the Jacobian terms (JI'*Hss*JI)
    JIc = view(J, bounds.ineqc, :)
    Hssc = Diagonal(bstate.λc ./ bstate.slack_c)
    HJ = JIc' * Hssc * JIc
    for j = 1:n, i = 1:n
        Hxx[i, j] += HJ[i, j]
    end
    # Add the variable inequalities portions of J'*Hssx*J
    for (i, j) in enumerate(bounds.ineqx)
        Hxx[j, j] += bstate.λx[i] / bstate.slack_x[i]
    end
    state.Htilde = cholesky(Positive, Hxx, Val{true})

    state
end

# TODO: This only works for method.linesearch = backtracking_constrained_grad
# TODO: How are we meant to implement backtracking_constrained?.
#       It requires both an alpha and an alphaI (αmax and αImax) ...
function update_constrained_state!(
        d,
        constraints::TwiceDifferentiableConstraints,
        state::IPNewtonState,
        method::IPNewton{typeof(backtrack_constrained_grad)},
        options::Options,
    )
    return update_state!(d, constraints, state, method, options, true)
end

function update_state!(
        d,
        constraints::TwiceDifferentiableConstraints,
        state::IPNewtonState{T},
        method::IPNewton{typeof(backtrack_constrained_grad)},
        options::Options,
        refine::Bool = false,
    ) where {T}
    state.f_x_previous, state.L_x_previous = state.f_x, state.L_x
    bstate, bstep = state.bstate, state.bstep
    # Large λ/s in the eliminated Hessian can lose the finite curvature
    # and impair the equality Schur solve before the line search fails.
    threshold = sqrt(eps(one(T)))
    try_refinement = refine && (
        state.refining ||
            any(s < threshold * λ for (s, λ) in zip(bstate.slack_x, bstate.λx)) ||
            any(s < threshold * λ for (s, λ) in zip(bstate.slack_c, bstate.λc))
    )
    state.refining = false
    if try_refinement && refine_kkt!(d, constraints, state, method)
        return false
    end
    qp = solve_step!(state, constraints, options, method.show_linesearch)
    can_step = false
    state.alpha = zero(T)
    if qp isa NTuple{3, Any} && !(
            is_smaller_eps(state.x, state.s) &&
                is_smaller_eps(bstate.slack_x, bstep.slack_x) &&
                is_smaller_eps(bstate.slack_c, bstep.slack_c) &&
                is_smaller_eps(bstate.λx, bstep.λx) &&
                is_smaller_eps(bstate.λc, bstep.λc) &&
                is_smaller_eps(bstate.λxE, bstep.λxE) &&
                is_smaller_eps(bstate.λcE, bstep.λcE)
        )
        can_step = true
        ϕ = linesearch_anon(d, constraints, state, method)
        αmax = max_barrier_step(bstate, bstep)
        state.alpha =
            method.linesearch!(ϕ, one(T), αmax, qp; show_linesearch = method.show_linesearch)
    end
    if !(state.alpha > zero(T))
        (!refine || isempty(bstate)) && return can_step
        return try_refinement || !refine_kkt!(d, constraints, state, method)
    end

    # Maintain a record of previous position
    copyto!(state.x_previous, state.x)

    # Update current position # x = x + alpha * s
    ls_update!(state.x, state.x, state.s, state.alpha)
    ls_update!(bstate, bstate, bstep, state.alpha)

    # Ensure that the primal-dual approach does not deviate too much from primal
    # (See Waechter & Biegler 2006, eq. 16)
    μ = state.μ
    for i = 1:length(bstate.slack_x)
        p = μ / bstate.slack_x[i]
        bstate.λx[i] = max(min(bstate.λx[i], 1e10 * p), 1e-10 * p)
    end
    for i = 1:length(bstate.slack_c)
        p = μ / bstate.slack_c[i]
        bstate.λc[i] = max(min(bstate.λc[i], 1e10 * p), 1e-10 * p)
    end
    state.μ = state.μnext

    # Evaluate the constraints at the new position
    constraints.c!(state.constr_c, state.x)
    constraints.jacobian!(state.constr_J, state.x)
    state.ev = equality_violation(constraints, state)

    false
end

function max_barrier_step(bstate, bstep)
    αmax = convert(eltype(bstate), Inf)
    αmax = estimate_maxstep(αmax, bstate.slack_x, bstep.slack_x)
    αmax = estimate_maxstep(αmax, bstate.slack_c, bstep.slack_c)
    αmax = estimate_maxstep(αmax, bstate.λx, bstep.λx)
    return estimate_maxstep(αmax, bstate.λc, bstep.λc)
end

# Refine the unperturbed KKT equations with Fischer–Burmeister complementarity.
# Eliminate the variable with the larger complementarity derivative. This
# retains active inequality multipliers without large Schur weights.
function refine_kkt!(d, constraints, state, method)
    (; bstate, bgrad, bstep, b_ls) = state
    bounds = constraints.bounds
    s, λ = slack(bstate), lambdaI(bstate)
    rp = lambdaI(bgrad)
    re = lambdaE(bgrad)
    JI = sigma(bounds) .* jacobianI(state, bounds)
    JE = jacobianE(state, bounds)
    keep = findall(λ .> s)
    drop = findall(λ .<= s)
    ratio_drop = complementarity_ratio.(λ[drop], s[drop])
    ratio_keep = complementarity_ratio.(s[keep], λ[keep])
    Hd = copy(state.H_L_raw)
    Jd = JI[drop, :]
    Jk = JI[keep, :]
    Hd .+= Jd' * (ratio_drop .* Jd)
    r = [
        -state.g_L_x - Jd' * (λ[drop] + ratio_drop .* (s[drop] - rp[drop]))
        -re
        s[keep] + ratio_keep .* λ[keep] - rp[keep]
    ]
    ne, nk = length(re), length(keep)
    K = [
        Hd -JE' -Jk'
        -JE zeros(eltype(s), ne, ne + nk)
        -Jk zeros(eltype(s), nk, ne) -Diagonal(ratio_keep)
    ]
    all(isfinite, K) && all(isfinite, r) || return false
    F = LinearAlgebra.lu(K; check = false)
    issuccess(F) || return false
    Δ = F \ r
    all(isfinite, Δ) || return false
    n = length(state.x)
    copyto!(state.s, view(Δ, 1:n))
    ΔE = Δ[(n + 1):(n + ne)]
    k = unpack_vec!(bstep.λxE, ΔE, 0)
    unpack_vec!(bstep.λcE, ΔE, k)
    Δs = JI * state.s - rp
    Δλ = similar(λ)
    Δλ[drop] .= -λ[drop] - ratio_drop .* (s[drop] + Δs[drop])
    Δλ[keep] .= view(Δ, (n + ne + 1):length(Δ))
    Δs[keep] .= -s[keep] - ratio_keep .* (λ[keep] + Δλ[keep])
    k = unpack_vec!(bstep.slack_x, Δs, 0)
    unpack_vec!(bstep.slack_c, Δs, k)
    k = unpack_vec!(bstep.λx, Δλ, 0)
    unpack_vec!(bstep.λc, Δλ, k)

    # Require decrease of the KKT merit along the refinement step.
    T = eltype(s)
    α = min(one(T), T(0.999) * max_barrier_step(bstate, bstep))
    αmin = sqrt(eps(one(T))) * α
    gtrial = similar(state.g_L_x)
    r0 = complementarity_merit(state.g_L_x, bstate, bgrad)
    while α >= αmin && α > zero(T)
        ls_update!(state.x_ls, state.x, state.s, α)
        ls_update!(b_ls.bstate, bstate, bstep, α)
        if !barrier_interior(b_ls.bstate)
            α /= 2
            continue
        end
        constraints.c!(b_ls.c, state.x_ls)
        constraints.jacobian!(b_ls.J, state.x_ls)
        f, g = value_gradient!(d, state.x_ls)
        lagrangian_fg!(
            gtrial, b_ls.bgrad, bounds, state.x_ls, f, g,
            b_ls.c, b_ls.J, b_ls.bstate, zero(T)
        )
        rtrial = complementarity_merit(gtrial, b_ls.bstate, b_ls.bgrad)
        if isfinite(f) && rtrial < r0 && rtrial <= (1 - α / 10000) * r0
            copyto!(state.x_previous, state.x)
            copyto!(state.x, state.x_ls)
            ls_update!(bstate, bstate, bstep, α)
            copyto!(state.constr_c, b_ls.c)
            copyto!(state.constr_J, b_ls.J)
            state.alpha = α
            state.refining = true
            if !isempty(s)
                gap = dot(bstate.slack_x, bstate.λx) + dot(bstate.slack_c, bstate.λc)
                state.μ = min(state.μ, gap / length(s))
                state.μnext = state.μ
            end
            if method.show_linesearch
                println("KKT refinement accepted α = $α, residual $r0 -> $rtrial")
            end
            return true
        end
        α /= 2
    end
    return false
end

# Ratio of Fischer–Burmeister derivatives for 0 <= a <= b.
# Rationalizing avoids cancellation as a/b approaches zero.
function complementarity_ratio(a, b)
    t = a / b
    h = hypot(t, one(t))
    return abs2(t) * (h + t) / (h + one(t))
end

function complementarity_merit(g, b, r)
    T = eltype(g)
    return max(
        Base.maximum(abs, g; init = zero(T)),
        Base.maximum(abs, r.λx; init = zero(T)),
        Base.maximum(abs, r.λc; init = zero(T)),
        Base.maximum(abs, r.λxE; init = zero(T)),
        Base.maximum(abs, r.λcE; init = zero(T)),
        fischer_burmeister_residual(b.slack_x, b.λx),
        fischer_burmeister_residual(b.slack_c, b.λc),
    )
end

function fischer_burmeister_residual(slack, multipliers)
    result = zero(eltype(slack))
    for (s, λ) in zip(slack, multipliers)
        lo, hi = minmax(s, λ)
        t = lo / hi
        result = max(result, lo * (2 / (1 + t + hypot(t, one(t)))))
    end
    return result
end

barrier_interior(b) =
    all(>(0), b.slack_x) && all(>(0), b.slack_c) && all(>(0), b.λx) && all(>(0), b.λc)

function solve_step!(
    state::IPNewtonState,
    constraints,
    options::Options,
    show_linesearch::Bool = false,
)
    x, s, μ, bounds = state.x, state.s, state.μ, constraints.bounds
    bstate, bstep, bgrad = state.bstate, state.bstep, state.bgrad
    J, Htilde = state.constr_J, state.Htilde
    # Solve the Newton step
    JE = jacobianE(state, bounds)
    gE = [
        bgrad.λxE
        bgrad.λcE
    ]
    M = JE * (Htilde \ JE')
    MF = cholesky(Positive, M, Val{true})
    # These are a solution to the affine-scaling problem (with μ=0)
    ΔλE0 = MF \ (gE + JE * (Htilde \ state.gtilde))
    Δx0 = Htilde \ (JE' * ΔλE0 - state.gtilde)
    # Check that the solution to the linear equations represents an improvement
    Hpstepx, HstepλE = Matrix(Htilde) * Δx0 - JE' * ΔλE0, -JE * Δx0  # TODO: don't use full here
    # TODO: How to handle show_linesearch?
    # This was originally in options.show_linesearch, but I removed it as none of the other Optim algorithms have it there.
    # We should move show_linesearch back to options when we refactor
    # LineSearches to work on the function ϕ(α)
    if show_linesearch
        println(
            "|gx| = $(norm(state.gtilde)), |Hstepx + gx| = $(norm(Hpstepx+state.gtilde))",
        )
        println("|gE| = $(norm(gE)), |HstepλE + gE| = $(norm(HstepλE+gE))")
    end
    if norm(gE) + norm(state.gtilde) < max(norm(HstepλE + gE), norm(Hpstepx + state.gtilde))
        # Precision problems gave us a worse solution than the one we started with, abort
        fill!(s, 0)
        fill!(bstep, 0)
        return state
    end
    # Set μ (see the predictor strategy in Nodecal & Wright, 2nd ed., section 19.3)
    solve_slack!(bstep, Δx0, bounds, bstate, bgrad, J, zero(state.μ)) # store temporarily in bstep
    αs = convert(eltype(bstate), 1.0)
    αs = estimate_maxstep(αs, bstate.slack_x, bstep.slack_x)
    αs = estimate_maxstep(αs, bstate.slack_c, bstep.slack_c)
    αλ = convert(eltype(bstate), 1.0)
    αλ = estimate_maxstep(αλ, bstate.λx, bstep.λx)
    αλ = estimate_maxstep(αλ, bstate.λc, bstep.λc)
    m = max(1, length(bstate.slack_x) + length(bstate.slack_c))
    μaff =
        (
            dot(bstate.slack_x + αs * bstep.slack_x, bstate.λx + αλ * bstep.λx) +
            dot(bstate.slack_c + αs * bstep.slack_c, bstate.λc + αλ * bstep.λc)
        ) / m
    μmean = (dot(bstate.slack_x, bstate.λx) + dot(bstate.slack_c, bstate.λc)) / m
    # When there's only one constraint, μaff can be exactly zero. So limit the decrease.
    state.μnext = NaNMath.max((μaff / μmean)^3 * μmean, μmean / 10)
    μ = state.μ
    # Solve for the *real* step (including μ)
    μsinv = μ * [bounds.σx ./ bstate.slack_x; bounds.σc ./ bstate.slack_c]
    gtildeμ = state.gtilde - jacobianI(state, bounds)' * μsinv
    ΔλE = MF \ (gE + JE * (Htilde \ gtildeμ))
    Δx = Htilde \ (JE' * ΔλE - gtildeμ)
    copyto!(s, Δx)
    k = unpack_vec!(bstep.λxE, ΔλE, 0)
    k = unpack_vec!(bstep.λcE, ΔλE, k)
    k == length(ΔλE) || error("exhausted targets before ΔλE")
    solve_slack!(bstep, Δx, bounds, bstate, bgrad, J, μ)
    # Solve for the quadratic parameters (use the real H, not the posdef H)
    Hstepx, HstepλE = state.H_L_x * Δx - JE' * ΔλE, -JE * Δx
    qp = state.L_x,
    slopealpha(state.s, state.g_L_x, bstep, bgrad),
    dot(Δx, Hstepx) + dot(ΔλE, HstepλE)
    qp
end

function solve_slack!(bstep, s, bounds, bstate, bgrad, J, μ)
    # Solve for the slack variable and λI updates
    for (i, j) in enumerate(bounds.ineqx)
        bstep.slack_x[i] = -bgrad.λx[i] + bounds.σx[i] * s[j]
        # bstep.λx[i] = -bgrad.slack_x[i] - μ*bstep.slack_x[i]/bstate.slack_x[i]^2
        # bstep.λx[i] = -bgrad.slack_x[i] - bstate.λx[i]*bstep.slack_x[i]/bstate.slack_x[i]
        bstep.λx[i] =
            -(-μ / bstate.slack_x[i] + bstate.λx[i]) -
            bstate.λx[i] * bstep.slack_x[i] / bstate.slack_x[i]
    end
    JIc = view(J, bounds.ineqc, :)
    SigmaJIΔx = Diagonal(bounds.σc) * (JIc * s)
    for i = 1:length(bstep.λc)
        bstep.slack_c[i] = -bgrad.λc[i] + SigmaJIΔx[i]
        # bstep.λc[i] = -bgrad.slack_c[i] - μ*bstep.slack_c[i]/bstate.slack_c[i]^2
        # bstep.λc[i] = -bgrad.slack_c[i] - bstate.λc[i]*bstep.slack_c[i]/bstate.slack_c[i]
        bstep.λc[i] =
            -(-μ / bstate.slack_c[i] + bstate.λc[i]) -
            bstate.λc[i] * bstep.slack_c[i] / bstate.slack_c[i]
    end
    bstep
end

function is_smaller_eps(ref, step)
    ise = true
    for (r, s) in zip(ref, step)
        ise &= (s == 0) | (abs(s) < eps(r))
    end
    ise
end

function default_options(method::ConstrainedOptimizer)
    (; allow_f_increases = true, successive_f_tol = 2)
end


# Utility functions that assist in testing: they return the "full
# Hessian" and "full gradient" for the equation with the slack and λI
# eliminated.
# TODO: should we put these elsewhere?
function Hf(bounds::ConstraintBounds, state)
    JE = jacobianE(state, bounds)
    Hf = [
        Matrix(state.Htilde) -JE'
        -JE zeros(eltype(JE), size(JE, 1), size(JE, 1))
    ]
end
Hf(constraints, state) = Hf(constraints.bounds, state)
function gf(bounds::ConstraintBounds, state)
    bstate, μ = state.bstate, state.μ
    μsinv = μ * [bounds.σx ./ bstate.slack_x; bounds.σc ./ bstate.slack_c]
    gtildeμ = state.gtilde - jacobianI(state, bounds)' * μsinv
    [gtildeμ; state.bgrad.λxE; state.bgrad.λcE]
end
gf(constraints, state) = gf(constraints.bounds, state)

function optimize(
    f,
    g,
    lower::AbstractArray,
    upper::AbstractArray,
    x0::AbstractArray,
    method::IPNewton,
    options::Options = Options(; default_options(method)...);
    inplace::Bool = true,
    autodiff::ADTypes.AbstractADType = DEFAULT_AD_TYPE,
)
    d = TwiceDifferentiable(f, g, x0; inplace, autodiff)
    optimize(d, lower, upper, x0, method, options)
end
function optimize(
    f,
    g,
    h,
    lower::AbstractArray,
    upper::AbstractArray,
    x0::AbstractArray,
    method::IPNewton = IPNewton(),
    options::Options = Options(; default_options(method)...);
    inplace::Bool = true,
    autodiff::ADTypes.AbstractADType = DEFAULT_AD_TYPE,
)
    # `autodiff` is accepted for a uniform interface; the Hessian is given
    d = TwiceDifferentiable(f, g, h, x0; inplace)
    optimize(d, lower, upper, x0, method, options)
end
function optimize(
    d::TwiceDifferentiable,
    lower::AbstractArray,
    upper::AbstractArray,
    x0::AbstractArray,
    options::Options = Options(; default_options(IPNewton())...),
)
    optimize(d, lower, upper, x0, IPNewton(), options)
end
