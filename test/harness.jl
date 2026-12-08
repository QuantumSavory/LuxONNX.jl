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

function write_fixtures(dataset, prefix, values)
    tensors = values isa Tuple ? values : (values,)
    for (i, x) in enumerate(tensors)
        tensor = fixture_tensor(x isa AbstractArray ? x : fill(x))
        open(joinpath(dataset, "$(prefix)_$(i - 1).pb"), "w") do io
            encode(ProtoEncoder(io), tensor)
        end
    end
end

"""Compare a saved ONNX graph with `reference(x)` on tensors or flat tuples of tensors."""
function compare_export(path, samples, reference; backend=:runtime, rtol=1e-5, atol=1e-6)
    isempty(samples) && throw(ArgumentError("provide at least one sample"))
    mktempdir() do dir
        datasets = map(enumerate(samples)) do (i, x)
            dataset = mkdir(joinpath(dir, "test_data_set_$(i - 1)"))
            write_fixtures(dataset, "input", x)
            write_fixtures(dataset, "output", reference(x))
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
