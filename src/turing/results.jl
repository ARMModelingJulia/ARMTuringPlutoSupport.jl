# Turing results in the layout the notebooks use for CmdStan.jl fits.

# Stan-style column names: "b[1]" -> "b.1", "S[1, 2]" -> "S.1.2"; the factor
# of a Cholesky parameter (LKJCholesky), "L.L[2, 1]", -> "L.2.1".
stan_name(s) = replace(replace(string(s), r"\.[LU]\[" => "["),
    r"[\[\]]" => (m -> m == "[" ? "." : ""), ", " => ".", "," => ".")

"""
    posterior_df(chn::Chains; nested = false) -> DataFrame

The draws of the parameters as a `DataFrame`, one column per parameter element, chains
stacked: the layout of `posterior_df` of a CmdStan.jl fit, with Stan-style names (`"b.1"` for
Turing's `b[1]`, `"S.1.2"` for `S[1, 2]`), so `model_summary`, the plotting functions and
`compare_posteriors` work unchanged. The elapsed time of the run is kept as the metadata
`"turing_elapsed"` (see [`turing_elapsed`](@ref)).

With `nested = true` there is one column per parameter, and the elements of a column are
vectors or matrices for a container parameter.
"""
function posterior_df(chn::Chains; nested::Bool = false)
    if nested
        df = DataFrame(parameter_tuples(chn))
        return metadata!(df, "turing_elapsed", turing_elapsed(chn); style = :note)
    end
    A = draws_array(chn)
    nd, nc, np = size(A)
    df = DataFrame(reshape(A, nd * nc, np), stan_name.(names(chn, :parameters)))
    metadata!(df, "turing_elapsed", turing_elapsed(chn); style = :note)
end

"""
    posterior_df(f, chn::Chains) -> DataFrame

The draws with the quantities of `f` added as columns, after the parameters. `f` gets the
NamedTuple `θ` of parameters of a draw and returns a NamedTuple, as Stan's
`transformed parameters` and `generated quantities` blocks do. A vector or matrix gives a
column for each element (`"b.1"`, `"b.2"`, …).

### Example
```julia
post = posterior_df(chn) do θ
    b = R_inv * θ.theta
    (; b, a = θ.a_c - dot(x_mean, b))
end
```
"""
function posterior_df(f, chn::Chains)
    df = posterior_df(chn)
    extra = map(f, parameter_tuples(chn))
    values = reduce(hcat, flat_values.(extra))
    for (name, column) in zip(flat_names(first(extra)), eachrow(values))
        df[!, name] = collect(column)
    end
    df
end

# Each draw as a NamedTuple of parameters, chains stacked. The elements of a vector or matrix
# parameter are separate columns of the chain (`b[1]`, `S[1, 2]`); here they are put together.
# Elements that are not in the chain (the other half of a Cholesky factor) are zero.
function parameter_tuples(chn::Chains)
    A = draws_array(chn)
    draws = reshape(A, :, size(A, 3))
    columns = Dict{Symbol,Vector{Pair{Vector{Int},Int}}}()
    parameters = Symbol[]
    for (column, name) in enumerate(stan_name.(names(chn, :parameters)))
        base, index = match(r"^(.*?)((?:\.\d+)*)$", name).captures
        p = Symbol(base)
        haskey(columns, p) || push!(parameters, p)
        push!(get!(columns, p, []), parse.(Int, split(index, "."; keepempty = false)) => column)
    end
    function element(row, cols)
        isempty(first(cols).first) && return row[only(cols).second]
        x = zeros(maximum.(eachrow(reduce(hcat, first.(cols))))...)
        for (index, column) in cols
            x[index...] = row[column]
        end
        x
    end
    [NamedTuple(p => element(row, columns[p]) for p in parameters) for row in eachrow(draws)]
end

# Stan-style column names: "mu", "b.1", "S.1.2" (column-major, like CmdStan).
flat_names(θ::NamedTuple) =
    reduce(vcat, [flat_names(string(k), v) for (k, v) in pairs(θ)]; init = String[])
flat_names(name, ::Real) = String[name]
flat_names(name, v::AbstractArray) =
    String[join((name, Tuple(i)...), ".") for i in vec(CartesianIndices(v))]

flat_values(θ::NamedTuple) =
    reduce(vcat, [flat_values(v) for v in values(θ)]; init = Float64[])
flat_values(x::Real) = [x]
flat_values(v::AbstractArray) = vec(collect(v))

"""
    loglik(f, chn::Chains) -> Matrix{Float64}

The pointwise log likelihood, draws × observations: row `s` is `f(θ)` for draw `s`, with `θ`
the NamedTuple of parameters of that draw. `f` returns the log likelihood of each
observation, as a `log_lik` vector in a Stan program's `generated quantities` does. The draws
are in the order of `posterior_df(chn)` (chains stacked).

The result can be passed to `lppd`, `psisloo` and `waic`.

### Example
```julia
ll = loglik(θ -> logpdf.(Normal.(θ.a .+ θ.b .* x, θ.sigma), y), chn)
waic(ll)
```
"""
loglik(f, chn::Chains) =
    Matrix{Float64}(permutedims(reduce(hcat, map(f, parameter_tuples(chn)))))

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
