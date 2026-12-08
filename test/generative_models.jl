import GenerativeModelProtocols as GMP

@testset "Gaussian mixture categorization" begin
    Random.seed!(23)
    model = GMP.GaussianMixtureModel(3, 2; hidden_layers=2, hidden_layer_size=5)
    protocol = GMP.GenerativeModelProtocol(model; normalize_data=false)
    samples = (randn(Float32, 3, 4), randn(Float32, 3, 4))

    @test compare(model.predictor_network, samples,
        model._ps[].predictor_network, model._st[].predictor_network;
        reference=x -> GMP.categorize(protocol, x))
end
