@testset "Broadcast integer scale and bias" begin
    rng = Xoshiro(42)
    model = Lux.Scale((2, 1, 3))
    for T in (Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64)
        @testset "$T" begin
            ps = (; weight=reshape(T[2, 3, 5, 7, 11, 13], 2, 1, 3),
                   bias=reshape(T[1, 4, 6, 8, 9, 12], 2, 1, 3))
            samples = ntuple(_ -> rand(rng, T, 2, 4, 3, 5), 2)
            @test compare(model, samples, ps, (;))
        end
    end
end

@testset "Scale without bias" begin
    model = Lux.Scale(2; use_bias=false)
    x = BFloat16[1.25 -3.5; -2.5 0.25]
    @test compare(model, (x, -x), (; weight=BFloat16[2, -3]), (;); backend=:reference)

    ps = (; weight=ComplexF32[1, im])
    @test_throws "ONNX Mul does not support" export_onnx(tempname(), model, ComplexF32.(x), ps, (;))
end
