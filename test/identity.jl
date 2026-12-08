@testset "First round trip" begin
    model = Lux.NoOpLayer()
    ps, st = Lux.setup(Xoshiro(1), model)
    x = Float32[1 3 5; 2 4 6]
    @test compare(model, (x, -x), ps, st)
    redirect_stderr(devnull) do
        for wrong_reference in (reverse, vec, x -> Float64.(x))
            @test_throws ProcessFailedException compare(model, (x,), ps, st; reference=wrong_reference)
        end
    end
end
