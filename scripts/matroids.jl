#!/usr/bin/env julia
#
# Triangulations of the base polytopes of classical matroids on 7-9 elements
# (hypersimplices, Fano, non-Fano, Vamos, AG(3,2), wheels, K33, direct sums),
# in dimensions 5-8. Every matroid base polytope has a regular unimodular
# triangulation (Backman-Liu), so every polytope must come out regularly
# triangulatable. These are a stress test: each takes minutes to hours.
#
#     julia -t auto scripts/matroids.jl
#
# The exhaustive set of matroids on <= 6 elements runs in the test suite
# (test/runtests.jl, and `julia -t auto test.jl --matroids`). Both files are
# written by Polytopes/matroids/generate_matroid_polytopes.py.

include(joinpath(@__DIR__, "_setup.jl"))

using StyledStrings
using UniTriSat

check_source(UniTriSat)

infile = polytope("matroids", "named_matroids")

println("-")
println(styled"{bold, blue:Named matroid base polytopes}")
println(infile)
println("-")

triangulate(
    infile,
    terminal_output = "initial, running, table, final",
    regular = true,
    return_triangulations = "none",
    log_file = logfile("matroids_run"),
    solver = "cadical",
)
