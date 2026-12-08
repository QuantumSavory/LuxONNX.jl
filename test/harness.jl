import Lux
import LuxONNX
import ONNXLowLevel as ONNX
using BFloat16s: BFloat16
using ProtoBuf: ProtoEncoder, encode

fixture_tensor(x) = ONNX.TensorProto(x)

function fixture_tensor(x::AbstractArray{BFloat16})
    return ONNX.TensorProto(;
        dims=collect(reverse(size(x))),
        data_type=Int32(ONNX.var"TensorProto.DataType".BFLOAT16),
        raw_data=reinterpret(UInt8, vec(Array(x))),
    )
end

function write_fixture(path, x)
    tensor = fixture_tensor(x isa AbstractArray ? x : fill(x))
    open(path, "w") do io
        encode(ProtoEncoder(io), tensor)
    end
end

"""Compare a saved ONNX graph with `reference(x)` for each input tensor."""
function compare_export(path, samples, reference; backend=:runtime, rtol=1e-5, atol=1e-6)
    isempty(samples) && throw(ArgumentError("provide at least one sample"))
    mktempdir() do dir
        datasets = map(enumerate(samples)) do (i, x)
            dataset = mkdir(joinpath(dir, "test_data_set_$(i - 1)"))
            write_fixture(joinpath(dataset, "input_0.pb"), x)
            result = reference(x)
            outputs = result isa Tuple ? result : (result,)
            for (j, output) in enumerate(outputs)
                write_fixture(joinpath(dataset, "output_$(j - 1).pb"), output)
            end
            return dataset
        end
        script = joinpath(@__DIR__, "run_onnx.py")
        run(`uv run --script $script --backend $backend --rtol $rtol --atol $atol $path $datasets`)
    end
    return true
end

"""Export a Lux model once and compare its predictions on the supplied inputs."""
function compare(
    model, samples::Tuple, ps, st;
    reference=x -> first(Lux.apply(model, x, ps, Lux.testmode(st))), kwargs...,
)
    mktempdir() do dir
        path = joinpath(dir, "model.onnx")
        LuxONNX.export_onnx(path, model, first(samples), ps, st)
        return compare_export(path, samples, reference; kwargs...)
    end
end
