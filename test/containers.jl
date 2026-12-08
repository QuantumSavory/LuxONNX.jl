@testset "Residual MLP" begin
    rng = Xoshiro(10)
    model = Chain(Dense(2 => 5),
        SkipConnection(Chain(Dense(5 => 3, tanh), Dense(3 => 5)), +),
        Dense(5 => 2, sigmoid))
    ps, st = Lux.setup(rng, model)
    @test compare(model, ntuple(_ -> randn(rng, Float32, 2, 4), 2), ps, st)
end

@testset "Parallel towers and prediction heads" begin
    rng = Xoshiro(55)
    towers = Parallel(+, Dense(3 => 5, tanh), Dense(2 => 5))
    heads = Parallel(nothing, Dense(5 => 3), Dense(5 => 1, sigmoid))
    model = Chain(towers, heads)
    ps, st = Lux.setup(rng, model)
    pairs = ntuple(_ -> (randn(rng, Float32, 3, 4), randn(rng, Float32, 2, 4)), 2)
    @test compare(model, pairs, ps, st)
end
