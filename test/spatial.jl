@testset "Spatial convolutions" begin
    rng = Xoshiro(307)
    samples = ntuple(_ -> randn(rng, Float32, 8, 7, 4, 2), 2)
    for model in (
        Lux.Conv((3, 2), 4 => 6, tanh; groups=2, pad=(1, 0, 2, 1),
            stride=(2, 1), dilation=(1, 2)),
        Lux.Conv((2, 3), 4 => 3; cross_correlation=true, use_bias=false, pad=(1, 2)),
    )
        ps, st = Lux.setup(rng, model)
        @test compare(model, samples, ps, st)
    end
end

@testset "Flatten a convolution into dense features" begin
    rng = Xoshiro(308)
    model = Lux.Chain(Lux.Conv((2, 3), 1 => 3), Lux.FlattenLayer(), Lux.Dense(36 => 2))
    ps, st = Lux.setup(rng, model)
    samples = ntuple(_ -> randn(rng, Float32, 5, 5, 1, 2), 2)
    @test compare(model, samples, ps, st)
end
