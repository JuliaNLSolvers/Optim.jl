function assess_convergence(state::IPNewtonState, d, options::Options)
    x, f, g, increased = assess_convergence(
        state.x,
        state.x_previous,
        state.L_x,
        state.L_x_previous,
        state,
        options.x_abstol,
        options.f_reltol,
        options.g_abstol,
    )
    # During a residual-decreasing step, an unchanged primal point or
    # Lagrangian can still accompany progress in the dual variables.
    if state.refining
        x &= !iszero(options.x_abstol)
        f &= !iszero(options.f_reltol)
    end
    return x, f, g, increased
end

g_residual(state::IPNewtonState) =
    kkt_residual(state.g_L_x, state.bstate, state.bgrad, state.μ)

function kkt_residual(g_L_x, bstate, bgrad, μ)
    z = zero(eltype(g_L_x))
    return max(
        Base.maximum(abs, g_L_x; init = z),
        Base.maximum(abs, bgrad.λx; init = z),
        Base.maximum(abs, bgrad.λc; init = z),
        Base.maximum(abs, bgrad.λxE; init = z),
        Base.maximum(abs, bgrad.λcE; init = z),
        complementarity_residual(bstate.slack_x, bstate.λx, μ) +
            complementarity_residual(bstate.slack_c, bstate.λc, μ),
    )
end

function complementarity_residual(slacks, multipliers, μ)
    r = zero(eltype(slacks))
    for (s, λ) in zip(slacks, multipliers)
        (s >= zero(s) && λ >= zero(λ)) || return oftype(r, Inf)
        product = s * λ
        # Budget for the complementarity gap and the error in the barrier equation.
        r += product + abs(product - μ)
    end
    return r
end
