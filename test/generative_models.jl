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

@testset "Variational autoencoder decoding" begin
    Random.seed!(29)
    model = GMP.VariationalAutoencoder(5, 2, 1; hidden_layers=2, hidden_layer_size=7)
    protocol = GMP.GenerativeModelProtocol(model; normalize_data=false)
    latents = (randn(Float32, 2, 3), randn(Float32, 2, 3))

    # With one latent layer, the supplied latent contains all of the sampling noise.
    @test compare(only(model.decoders), latents, only(model._ps[].decoders), only(model._st[].decoders);
        reference=z -> GMP.decode(protocol, z))
end

@testset "Diffusion denoiser with sinusoidal time conditioning" begin
    Random.seed!(31)
    diffusion = GMP.DiffusionModel(3, 5; res_net_layers=2, hidden_layers=1, hidden_layer_size=7)
    denoise = diffusion.denoiser_model
    x = randn(Float32, 3, 4)
    time = Float32[1, 3, 4, 5]
    prediction = denoise(x, time)
    @test size(prediction) == size(x)
    @test prediction != denoise(x, reverse(time))

    model = Lux.WrappedFunction(splat(denoise))
    ps, st = Lux.setup(Random.default_rng(), model)
    mktempdir() do dir
        @test_throws "WrappedFunction" LuxONNX.export_onnx(joinpath(dir, "denoiser.onnx"), model, (x, time), ps, st)
    end
end
