@testset "Embedding indices and feature order" begin
    rng = Xoshiro(12)
    table = Lux.Embedding(7 => 3)
    ps, st = Lux.setup(rng, table)

    for T in (Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64)
        ids = T[7, 1, 4, 4]
        @test compare(table, (ids, reverse(ids)), ps, st)
    end
    @test compare(table, (Int16(1), Int16(7)), Lux.f64(ps), st)

    model = Lux.Chain(table, Lux.Dense(3 => 4))
    ps, st = Lux.setup(rng, model)
    sequences = UInt16[7 4 2; 1 4 7]
    @test compare(model, (sequences, reverse(sequences)), ps, st)
end
