using Documenter
using PhyloARG

makedocs(
    sitename = "PhyloARG.jl",
    modules = [PhyloARG],
    authors = "Simon D. W. Frost",
    doctest = false,
    checkdocs = :exports,
    format = Documenter.HTML(
        canonical = "https://evorecipes.github.io/PhyloARG.jl/",
        prettyurls = get(ENV, "CI", "false") == "true",
        size_threshold_ignore = ["api.md"],
    ),
    pages = [
        "Home" => "index.md",
        "Mathematical Formulation" => "theory.md",
        "Tutorials" => "tutorials.md",
        "Influenza A/H3N2 Vignette" => "influenza_vignette.md",
        "API Reference" => "api.md",
    ],
)
