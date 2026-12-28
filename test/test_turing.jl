@model function test_model(y)
    mu ~ Normal(0, 5)
    sigma ~ Exponential(1)
    b ~ filldist(Normal(0, 1), 2)
    for i in eachindex(y)
        y[i] ~ Normal(mu, sigma)
    end
end

const RD = NUTS(1000, 0.8; adtype = AutoReverseDiff(; compile = true))

@testset "Turing.jl helpers" begin
    m = test_model(randn(Xoshiro(1), 50) .+ 3)
    chn = turing_sample(m; ndraws = 500, nchains = 2, rng = Xoshiro(1))
    post = posterior_df(chn)

    @testset "posterior_df" begin
        @test chn isa Chains
        @test names(post) == ["mu", "sigma", "b.1", "b.2"]
        @test nrow(post) == 1000
        @test mean(post.mu) ≈ 3 atol = 0.5
        @test all(post.sigma .> 0)
        A = draws_array(chn)
        @test size(A) == (500, 2, 4)
        @test post.sigma == vec(A[:, :, 2])      # chains stacked
        @test post.mu[501:1000] == vec(chn[:mu].data[:, 2])
    end

    @testset "posterior_df with added quantities" begin
        p2 = posterior_df(θ -> (total = θ.mu + θ.b[1], S = θ.sigma .* [1 2; 3 4]), chn)
        @test names(p2) == [names(post); "total"; "S.1.1"; "S.2.1"; "S.1.2"; "S.2.2"]
        @test p2[:, names(post)] == post
        @test p2.total ≈ post.mu .+ post[:, "b.1"]
        @test p2[:, "S.2.1"] ≈ 3 .* post.sigma
        @test turing_elapsed(p2) == turing_elapsed(chn)
        # Matrix parameters, also with 10 or more elements, and a vector with one element
        x = reshape(collect(1.0:24.0), 2, 12)
        mat = Chains(reshape(x, 2, 12, 1), [["S[$i, $j]" for j in 1:4 for i in 1:2]; ["v[1]", "L.L[1, 1]", "L.L[2, 1]", "L.L[2, 2]"]])
        θ = ARMTuringPlutoSupport.parameter_tuples(mat)[2]
        @test keys(θ) == (:S, :v, :L)
        @test θ.S == [2 6 10 14; 4 8 12 16] && θ.v == [18] && θ.L == [20 0; 22 24]
    end

    @testset "nested posterior_df" begin
        pn = posterior_df(chn; nested = true)
        @test names(pn) == ["mu", "sigma", "b"]
        @test pn.mu == post.mu
        @test last.(pn.b) == post[:, "b.2"]
        @test turing_elapsed(pn) == turing_elapsed(chn)
    end

    @testset "loglik" begin
        y = m.args.y
        ll = loglik(θ -> logpdf.(Normal(θ.mu, θ.sigma), y), chn)
        @test size(ll) == (1000, 50)
        @test ll[:, 7] ≈ logpdf.(Normal.(post.mu, post.sigma), y[7])
        @test isfinite(waic(ll).WAIC) && isfinite(psisloo(ll)[1])
    end

    @testset "elapsed time" begin
        @test turing_elapsed(chn) > 0
        @test turing_elapsed(post) == turing_elapsed(chn)
        @test turing_elapsed(post[:, ["mu", "sigma"]]) == turing_elapsed(chn)
        @test ismissing(turing_elapsed(DataFrame(mu = [1.0])))
    end

    @testset "summaries" begin
        s = turing_summary(chn)
        @test s.parameters == names(post)
        @test all(s.rhat .< 1.05)
        ss = sampler_summary(chn)
        @test nrow(ss) == 2 && all(0 .< ss.acceptance_rate .<= 1)
        # The same from a table of draws, also with a computed column
        ps = copy(post)
        @test Matrix(turing_summary(ps; nchains = 2)[:, 2:end]) ≈ Matrix(s[:, 2:end])
        @test turing_summary(chn, [:b, :mu]) == s[[3, 4, 1], :]
        @test turing_summary(ps, ["b.2"]; nchains = 2).parameters == ["b.2"]
        ps.two_mu = 2 .* ps.mu
        @test last(turing_summary(ps; nchains = 2).mean) ≈ 2 * s.mean[1]
    end

    @testset "names" begin
        # As in CmdStan
        stan_name = ARMTuringPlutoSupport.stan_name
        @test stan_name(Symbol("b[2]")) == "b.2"
        @test stan_name("S[1, 2]") == "S.1.2"
        @test stan_name(:sigma) == "sigma"
        @test stan_name("L.L[2, 1]") == "L.2.1"
    end

    @testset "init" begin
        # Two modes far apart: a chain stays in the one where it starts
        @model function modes()
            mu ~ Flat()
            @addlogprob! log(pdf(Normal(-20, 1), mu) + pdf(Normal(20, 1), mu))
        end
        for start in (-20.0, 20.0)
            ci = turing_sample(modes(); ndraws = 200, nchains = 2, rng = Xoshiro(3), init = (; mu = start))
            @test size(ci, 3) == 2
            @test all(sign.(posterior_df(ci).mu) .== sign(start))
        end
        # Starting values for each chain
        ci = turing_sample(modes(); ndraws = 200, nchains = 2, rng = Xoshiro(3), init = [(; mu = -20.0), (; mu = 20.0)])
        @test sign.(vec(mean(draws_array(ci)[:, :, 1]; dims = 1))) == [-1, 1]
        @test_throws ArgumentError turing_sample(modes(); nchains = 2, init = [(; mu = 1.0)])
    end

    @testset "ReverseDiff" begin
        rf = turing_summary(turing_sample(m; rng = Xoshiro(3)))
        rr = turing_summary(turing_sample(m; rng = Xoshiro(3), sampler = RD))
        @test maximum(abs.(rr.mean .- rf.mean) ./ rf.std) < 0.15
        # A compiled tape is not valid for a model with a branch
        @model function branch()
            a ~ Flat()
            @addlogprob! (a > 0 ? -a^2 : -5 * a^2)
        end
        @test_throws "wrong gradient" turing_sample(branch(); sampler = RD)
        # Without a compiled tape there is nothing to check
        rb = turing_sample(branch(); ndraws = 50, nchains = 1, rng = Xoshiro(4),
            sampler = NUTS(100, 0.8; adtype = AutoReverseDiff()))
        @test size(rb, 1) == 50
    end

    @testset "ordered" begin
        @model function mo()
            c ~ ordered(MvNormal(zeros(3), 2.0 * I))
        end
        po = posterior_df(turing_sample(mo(); ndraws = 200, nchains = 1, rng = Xoshiro(2)))
        @test names(po) == ["c.1", "c.2", "c.3"]
        @test all(po[!, "c.1"] .< po[!, "c.2"] .< po[!, "c.3"])
    end
end
