@testset "Dense layers on vectors, batches, and sequences" begin
    rng = Xoshiro(41)
    model = Chain(Dense(3 => 5, relu), Dense(5 => 2, tanh; use_bias=false))
    ps, st = Lux.setup(rng, model)
    for dims in ((3,), (3, 7), (3, 4, 2))
        samples = ntuple(_ -> randn(rng, Float32, dims), 2)
        @test compare(model, samples, ps, st)
    end
end

@testset "Dense parameter types" begin
    model = Dense(2 => 3)
    st = (;)
    for T in (Float16, BFloat16, Float32, Float64, Int32, Int64, UInt32, UInt64)
        ps = (; weight=T[1 0; 3 5; 0 7], bias=T[3, 1, 2])
        x = T[1 2 4; 3 1 5]
        backend = T === BFloat16 ? :reference : :runtime
        @test compare(model, (x, reverse(x)), ps, st; backend)
    end
    @test_throws "expected Float64 parameters" export_onnx(tempname(), model, ones(2),
        (; weight=ones(Float32, 3, 2)), st)
    @test_throws "MatMul" export_onnx(tempname(), model, ones(ComplexF32, 2),
        (; weight=ones(ComplexF32, 3, 2)), st)
end

@testset "Single-feature dense layer" begin
    rng = Xoshiro(42)
    model = Dense(1 => 3)
    ps, st = Lux.setup(rng, model)
    for dims in ((), (1, 4, 2))
        @test compare(model, ntuple(_ -> randn(rng, Float32, dims), 2), ps, st)
    end
end
