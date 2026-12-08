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
