@testset "Residual MLP" begin
    rng = Xoshiro(10)
    model = Chain(Dense(2 => 5),
        SkipConnection(Chain(Dense(5 => 3, tanh), Dense(3 => 5)), +),
        Dense(5 => 2, sigmoid))
    ps, st = Lux.setup(rng, model)
    @test compare(model, ntuple(_ -> randn(rng, Float32, 2, 4), 2), ps, st)
end
