@testset "First round trip" begin
    model = Lux.NoOpLayer()
    ps, st = Lux.setup(Xoshiro(1), model)
    x = Float32[1 3 5; 2 4 6]
    @test compare(model, (x, -x), ps, st)
end
