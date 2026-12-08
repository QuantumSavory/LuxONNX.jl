# LuxONNX.jl

Export Lux inference models to ONNX opset 18 with Julia 1.13 or later.

```julia
using Lux, LuxONNX, Random

rng = Xoshiro(77)
model = Chain(Dense(3 => 8, tanh), Dense(8 => 2))
ps, st = Lux.setup(rng, model)
x = randn(rng, Float32, 3, 5)
export_onnx("model.onnx", model, x, ps, st)
```

`export_onnx(path, model, x, ps, st)` freezes the supplied parameters and
`Lux.testmode(st)`. Supply the trained parameters and running statistics for a
trained model. The example input fixes the tensor shapes and element types.
A tensor or a flat tuple of tensors can be used for inputs and outputs.

ONNX axes follow reverse Julia order. The example takes an ONNX input of shape
`[5, 3]` and returns `[5, 2]`. A Lux image batch `(width, height, channels,
batch)` becomes `[batch, channels, height, width]`. Single ports are named
`input` and `output`. Multiple ports are numbered from one in tuple order.

## Layer coverage

| Lux layer | Supported configuration |
| --- | --- |
| `Dense`, `Scale` | Optional bias and activation. Inputs and parameters share an element type. |
| `Embedding` | One-dimensional vocabulary. Each index is an integer in `1:vocabulary_size`. |
| `Conv` | Convolution or cross-correlation, groups, stride, dilation, nonnegative asymmetric padding. |
| `MaxPool`, `MeanPool` | Fixed windows and nonnegative padding. Mean pooling uses unit dilation. ONNX Runtime CPU requires each side of a pad to be smaller than its kernel dimension. |
| `FlattenLayer()` | Flatten the feature dimensions and preserve the batch dimension. |
| `BatchNorm` | Stored running statistics, optional affine parameters and activation. ONNX stores epsilon as Float32. |
| `Dropout`, `NoOpLayer` | Inference mode. |
| `Chain`, `SkipConnection`, `Parallel` | Sequential layers, additive residuals, parallel branches with addition or tuple output. |

Supported activations are `identity`, `relu`, `tanh`, `sigmoid`, and `swish`.
Convolution and batch normalization use the input precision for weights and stored statistics.
Tensor types include Bool, signed and unsigned 8-, 16-, 32-, and 64-bit integers,
Float16, BFloat16, Float32, Float64, ComplexF32, ComplexF64, and String.
Each operator enforces its ONNX type constraints. For example, `Scale` supports
8-bit integer arithmetic, `Dense` requires at least 32 bits for integer weights,
and complex tensors can pass through `FlattenLayer()`. Runtime kernel coverage
also depends on the execution provider.

## Compare an export

Run the suite from the package checkout with Julia and `uv` on the path.

```sh
julia --project -e 'using Pkg; Pkg.test()'
```

To check an existing file, start Julia with `--project=test`. With the model
and parameters from the example above, run

```julia
include("test/harness.jl")
samples = ntuple(_ -> randn(rng, Float32, 3, 5), 2)
compare_export("model.onnx", samples, x -> first(model(x, ps, Lux.testmode(st))))
```

The harness checks the saved graph with the ONNX checker, runs each example
with ONNX Runtime on CPU, and checks output shape, element type, and values.
Pass `rtol` and `atol` for floating-point comparisons, or `backend=:reference`
to use the ONNX reference evaluator. To replay saved ONNX test datasets, run
`uv run --script test/run_onnx.py model.onnx test_data_set_0`.

## Generative model tests

The tests use a pinned revision of GenerativeModelProtocols.jl. They compare
the Gaussian-mixture predictor with `categorize` and the one-level variational
decoder with `decode` on supplied latent samples. Both use the protocol's
stored parameters and disable data normalization. The diffusion test runs the
two-input denoiser in Julia and checks that export reports the unsupported
wrapped function. Its sinusoidal time embedding and residual loop are Julia
code and require tracing or an explicit graph representation.
[Upstream models](https://github.com/JoseRodriguezRomero/GenerativeModelProtocols.jl/tree/4c296aecc8c8bece0c0a40c60da8a3c8b937dbf8/src)

## Original generation prompt

Create a new Julia package that implements ONNX exports for Lux.jl. There seems to be an existing Flux.jl package for the same purpose that you can use as an initial reference, but you do not need to commit to its design if there are better alternatives. To do so prepare the following harness:

- a script that can load ONNX exports and run them on mock input data and compare the output to the original Lux.jl implementation of whatever was being originally exported to ONNX.

Test the resulting package on increasingly complicated Lux.jl models, not only on simple neural networks. Once your initial attempts at such tests are done, continue with explicitly testing models from https://github.com/JoseRodriguezRomero/GenerativeModelProtocols.jl . All of these tests should be neatly structured in the test suite of the package, containing the harness for comparisons between ONNX and the original Lux.jl.

Once the complexity of the codebase reaches a point where unidiomatic hacks are necessary, stop and report the underlying issue. The elegance and simplicity of the codebase is paramount.

Make sure that all scalar data types that are idiomatic are supported.

Have documentation of various APIs be minimal and techical, with very simple docstrings.

Heavily use subagents for subtasks in order to preserve context. 

Structure the commit history (and the various tests that are being added one by one and the various fixes related to correcting discovered issues) as a pleasant to read narrative that clearly shows the incremental nature of adding missing features and capabilities. Stop and report if a particular difficulty appears that would make the codebase complicated and hacky.

Use uv if you need access to python. Use julia (already installed the latest stable version). Do not bother supporting julia versions older than 1.13.

Do not hesitate pursuing tricks like converting Lux to another format that can then be more easily converted to ONNX.
