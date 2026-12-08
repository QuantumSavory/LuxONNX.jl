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

@testset "Padded pooling windows" begin
    rng = Xoshiro(309)
    samples = ntuple(_ -> randn(rng, Float32, 8, 7, 2, 2), 2)
    for model in (
        Lux.MaxPool((3, 2); stride=(2, 1), dilation=(1, 2), pad=(1, 0, 1, 0)),
        Lux.Chain(Lux.MeanPool((2, 3); stride=(1, 2), pad=(0, 1, 1, 0)),
            Lux.FlattenLayer(), Lux.Dense(48 => 3)),
    )
        ps, st = Lux.setup(rng, model)
        @test compare(model, samples, ps, st)
    end
    model = Lux.MeanPool((2, 3); dilation=(1, 2))
    ps, st = Lux.setup(rng, model)
    @test_throws ArgumentError export_onnx(tempname(), model, first(samples), ps, st)
end

@testset "Spatial operators across scalar types" begin
    rng = Xoshiro(310)
    model = Lux.Chain(Lux.Conv((3,), 1 => 2), Lux.MeanPool((2,)))
    ps, st = Lux.setup(rng, model)
    samples = ntuple(_ -> randn(rng, Float32, 7, 1, 2), 2)
    @test compare(model, Lux.f16(samples), Lux.f16(ps), st; rtol=0.005, atol=0.001)
    # ONNX Runtime's CPU provider has no double-precision Conv or AveragePool kernel.
    @test compare(model, Lux.f64(samples), Lux.f64(ps), st; backend=:reference, atol=1e-12)

    model = Lux.MaxPool((2,))
    ps, st = Lux.setup(rng, model)
    for T in (Int8, UInt8)
        samples = ntuple(_ -> rand(rng, T, 7, 2, 3), 2)
        @test compare(model, samples, ps, st)
    end
end

@testset "Negative spatial padding" begin
    x = ones(Float32, 6, 1, 1)
    for model in (Conv((2,), 1 => 1; pad=-1), MaxPool((2,); pad=-1))
        ps, st = Lux.setup(Xoshiro(311), model)
        @test_throws "nonnegative" export_onnx(tempname(), model, x, ps, st)
    end
end
