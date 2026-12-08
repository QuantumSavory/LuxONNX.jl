@testset "Batch normalization without affine parameters" begin
    rng = Xoshiro(37)
    layer = Lux.BatchNorm(3; affine=false)
    ps, st = Lux.setup(rng, layer)
    _, st = layer(randn(rng, Float32, 3, 8) .+ 2f0, ps, st)
    samples = (randn(rng, Float32, 3, 4), randn(rng, Float32, 3, 4))
    @test compare(layer, samples, ps, st)

    untracked = Lux.BatchNorm(3; track_stats=false)
    ps, st = Lux.setup(rng, untracked)
    mktempdir() do dir
        @test_throws "track_stats=true" LuxONNX.export_onnx(joinpath(dir, "untracked.onnx"), untracked, first(samples), ps, st)
    end
end

@testset "Calibrated residual block in inference mode" begin
    rng = Xoshiro(41)
    branch = Lux.Chain(; norm=Lux.BatchNorm(3, Lux.relu; epsilon=0.04f0), dropout=Lux.Dropout(0.6f0))
    model = Lux.SkipConnection(branch, +)
    ps, st = Lux.setup(rng, model)
    ps.norm.scale .= Float32[-1.5, 0.25, 1.25]
    ps.norm.bias .= Float32[0.75, -0.5, 0.25]

    calibration = 4f0 .* randn(rng, Float32, 5, 2, 3, 4) .+ 3f0
    _, calibrated = model(calibration, ps, st)
    samples = (randn(rng, Float32, 5, 2, 3, 4), randn(rng, Float32, 5, 2, 3, 4))
    @test compare(model, samples, ps, calibrated)
end

@testset "BatchNorm rounds epsilon to the input precision" begin
    layer = BatchNorm(2; epsilon=1f-8)
    ps, st = Lux.setup(Xoshiro(43), layer)
    st.running_var .= 0
    x = ones(Float16, 2, 3)
    @test compare(layer, (x, -x), Lux.f16(ps), Lux.f16(st))
end

@testset "BatchNorm epsilon outside the ONNX attribute range" begin
    for epsilon in (1e-60, 1e60)
        layer = BatchNorm(2; epsilon)
        ps, st = Lux.setup(Xoshiro(44), layer)
        @test_throws "Float32 attribute" export_onnx(tempname(), layer, ones(2, 3), Lux.f64(ps), Lux.f64(st))
    end
end
