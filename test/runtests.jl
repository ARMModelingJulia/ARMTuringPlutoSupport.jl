using ARMTuringPlutoSupport
using Test

# Before CmdStan.jl is loaded: the package works without it
@testset "Without CmdStan.jl" begin
    @test Base.get_extension(ARMTuringPlutoSupport, :CmdStanExt) === nothing
    @test !isdefined(@__MODULE__, :StanModel)
    err = try
        compare_with_stan("m", "", nothing, DataFrame())
    catch e
        e
    end
    @test err isa MethodError
    @test occursin("using CmdStan", sprint(showerror, err))
end

using CmdStan

@testset "ARMTuringPlutoSupport" begin
    @testset "Re-exports" begin
        for f in (:arm_datadir, :posterior_df, :model_summary, :compare_posteriors, :jitter,
                  :CSV, :DataFrame, :Normal, Symbol("@model"), :NUTS, :Flat, :FlatPos, :Chains, :ordered)
            @test isdefined(@__MODULE__, f)
        end
        @test Base.get_extension(ARMTuringPlutoSupport, :CmdStanExt) !== nothing
        @test isfile(arm_datadir("KidIQ", "kidiq.csv"))
    end
    include("test_turing.jl")
    include("test_kidiq.jl")
end
