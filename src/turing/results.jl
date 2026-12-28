# Turing results in the layout the notebooks use for CmdStan.jl fits.

# Stan-style column names: "b[1]" -> "b.1", "S[1, 2]" -> "S.1.2"; the factor
# of a Cholesky parameter (LKJCholesky), "L.L[2, 1]", -> "L.2.1".
stan_name(s) = replace(replace(string(s), r"\.[LU]\[" => "["),
    r"[\[\]]" => (m -> m == "[" ? "." : ""), ", " => ".", "," => ".")

"""
    posterior_df(chn::Chains) -> DataFrame

The draws of the parameters as a `DataFrame`, one column per parameter element, chains
stacked: the layout of `posterior_df` of a CmdStan.jl fit, with Stan-style names (`"b.1"` for
Turing's `b[1]`, `"S.1.2"` for `S[1, 2]`), so `model_summary`, the plotting functions and
`compare_posteriors` work unchanged. The elapsed time of the run is kept as the metadata
`"turing_elapsed"` (see [`turing_elapsed`](@ref)).
"""
function posterior_df(chn::Chains)
    A = draws_array(chn)
    nd, nc, np = size(A)
    df = DataFrame(reshape(A, nd * nc, np), stan_name.(names(chn, :parameters)))
    metadata!(df, "turing_elapsed", turing_elapsed(chn); style = :note)
end

"""
    draws_array(chn::Chains) -> Array{Float64,3}

The draws of the parameters as a `draws × chains × parameters` array, parameters in the order
of `posterior_df(chn)`.
"""
function draws_array(chn::Chains)
    ps = names(chn, :parameters)
    permutedims(Array{Float64}(chn[ps].value.data), (1, 3, 2))
end

"""
    turing_summary(chn::Chains, pars = nothing) -> DataFrame
    turing_summary(post::DataFrame, pars = nothing; nchains = 4) -> DataFrame

Mean, standard deviation, bulk ESS and R̂ per parameter element. The second method does the
same for a table of draws with the chains stacked, as `posterior_df(chn)` returns it, so
columns computed from the draws (transformed parameters, generated quantities) can be
summarized too.

`pars` (Symbols or Strings) selects parameters. A name selects the scalar of that name and
every element of a container (`:b` selects `"b.1"`, `"b.2"`, …), in the order of `pars`.
"""
turing_summary(chn::Chains, pars = nothing) =
    summary_df(draws_array(chn), stan_name.(names(chn, :parameters)), pars)
function turing_summary(post::DataFrame, pars = nothing; nchains::Integer = 4)
    A = reshape(Matrix{Float64}(post), nrow(post) ÷ nchains, nchains, ncol(post))
    summary_df(A, names(post), pars)
end

function summary_df(A, names, pars)
    if !isnothing(pars)
        i = reduce(vcat, [findall(n -> n == p || startswith(n, p * "."), names)
                          for p in string.(pars)]; init = Int[])
        A, names = A[:, :, i], names[i]
    end
    res = ess_rhat(A)
    DataFrame(parameters = names,
              mean = vec(mean(A; dims = (1, 2))),
              std = [std(vec(A[:, :, p])) for p in axes(A, 3)],
              ess = res.ess, rhat = res.rhat)
end

"""
    sampler_summary(chn::Chains) -> DataFrame

The NUTS statistics of each chain: mean acceptance rate, mean tree depth, the number of
divergent transitions (`numerical_error`) and the adapted step size.
"""
function sampler_summary(chn::Chains)
    has(s) = s in names(chn, :internals)
    col(s, c) = vec(chn[s].data[:, c])
    nc = size(chn, 3)
    DataFrame(chain = 1:nc,
        acceptance_rate = [has(:acceptance_rate) ? mean(col(:acceptance_rate, c)) : missing for c in 1:nc],
        tree_depth = [has(:tree_depth) ? mean(col(:tree_depth, c)) : missing for c in 1:nc],
        divergences = [has(:numerical_error) ? Int(sum(col(:numerical_error, c))) : missing for c in 1:nc],
        step_size = [has(:step_size) ? last(col(:step_size, c)) : missing for c in 1:nc])
end

"""
    turing_elapsed(chn::Chains) -> Union{Float64, Missing}
    turing_elapsed(post::DataFrame) -> Union{Float64, Missing}

The elapsed time in seconds of all chains of a Turing run: the sum of each chain's stop minus
start time (warmup included). `posterior_df(chn)` keeps it as the metadata `"turing_elapsed"`
of the DataFrame, so it can be found from the draws; `missing` for a DataFrame without it,
e.g. draws from a prior.
"""
function turing_elapsed(chn::Chains)
    info = chn.info
    (haskey(info, :start_time) && haskey(info, :stop_time)) || return missing
    sum(info.stop_time .- info.start_time)
end
turing_elapsed(post::DataFrame) = metadata(post, "turing_elapsed", missing)
