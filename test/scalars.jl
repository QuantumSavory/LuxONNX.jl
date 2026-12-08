@testset "ONNX scalar types" begin
    model = Lux.NoOpLayer()
    ps, st = Lux.setup(Xoshiro(2), model)
    for T in (Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64, Float16, Float32, Float64)
        @testset "$T" begin
            x = T[1 2 3; 5 8 13]
            @test compare(model, (x, reverse(x)), ps, st)
        end
    end
    for x in ([true false; false true], ["alpha" "β" ""])
        @test compare(model, (x, reverse(x)), ps, st)
    end

    # The CPU runtime lacks complex kernels and its NumPy interface omits BF16.
    for x in (ComplexF32[1+2im, -3im], ComplexF64[2-im, 3+4im], BFloat16[1.5, -2.25])
        @test compare(model, (x, -x), ps, st; backend=:reference)
    end
    @test compare(model, (3.5, -0.25), ps, st)
    @test_throws ArgumentError export_onnx(tempname(), model, Int128[1], ps, st)
end
