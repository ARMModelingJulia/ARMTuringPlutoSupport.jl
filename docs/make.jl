using ARMTuringPlutoSupport, Documenter

makedocs(
    sitename = "ARMTuringPlutoSupport.jl",
    authors = "Rob J Goedman and contributors.",
    modules = [ARMTuringPlutoSupport],
    checkdocs = :exports,
    repo = Remotes.GitHub("ARMModelingJulia", "ARMTuringPlutoSupport.jl"),
    format = Documenter.HTML(prettyurls = haskey(ENV, "GITHUB_ACTIONS"), edit_link = "main"),
    pages = ["Home" => "index.md", "Contents" => "contents.md", "Example" => "example.md",
        "Functions" => "functions.md"],
)

deploydocs(
    repo = "github.com/ARMModelingJulia/ARMTuringPlutoSupport.jl.git",
    devbranch = "main",
    push_preview = true,
)
