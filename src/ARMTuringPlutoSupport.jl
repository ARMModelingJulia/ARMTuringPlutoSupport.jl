"""
    ARMTuringPlutoSupport

The package the ARMTuringPluto notebooks load (Gelman and Hill, *Data Analysis Using
Regression and Multilevel/Hierarchical Models*, with the models of the ARMCmdStanPluto
notebooks translated to Turing.jl).

It re-exports ARMModeling.jl (the datasets and the functions the notebook projects share),
Turing.jl and MCMCChains' `Chains`, and adds the Turing code: `turing_sample`,
`posterior_df` and `loglik` of its results, `turing_summary` and `sampler_summary`.

Running the Stan version of a model next to its translation (`compare_with_stan`) needs
`using CmdStan`.
"""
module ARMTuringPlutoSupport

using Reexport

@reexport using ARMModeling
@reexport using Turing
@reexport using MCMCChains: MCMCChains, Chains

import ARMModeling: posterior_df, loglik
using Turing: DynamicPPL
using Bijectors: ordered
using MCMCDiagnosticTools: ess_rhat
import LogDensityProblems
import ReverseDiff

# Translated models: sampling with Turing.jl and its results
include("turing/tape.jl")
include("turing/sampling.jl")
include("turing/results.jl")

# compare_with_stan, implemented in the CmdStan extension
include("stan/stubs.jl")

function __init__()
    Base.Experimental.register_error_hint(cmdstan_error_hint, MethodError)
end

export
    turing_sample,
    draws_array,
    turing_summary,
    sampler_summary,
    turing_elapsed,
    ordered,
    compare_with_stan

end # module
