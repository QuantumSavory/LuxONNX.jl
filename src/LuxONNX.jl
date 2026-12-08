module LuxONNX

using BFloat16s: BFloat16
using ProtoBuf: OneOf
import Lux
import ONNXLowLevel as ONNX

export export_onnx

include("tensors.jl")

struct Value{T}
    name::String
end

struct Graph
    nodes::Vector{ONNX.NodeProto}
    initializers::Vector{ONNX.TensorProto}
end

function node!(g, op, x::Value{T}, rest::Value...; outtype=T, attrs...) where {T}
    name = "v$(length(g.nodes) + 1)"
    attribute = [ONNX.AttributeProto(string(k), v) for (k, v) in pairs(attrs)]
    push!(g.nodes, ONNX.NodeProto(; op_type=op, input=[x.name, (r.name for r in rest)...],
                                  output=[name], attribute))
    return Value{outtype}(name)
end

function lower!(g, layer, x, ps, st)
    throw(ArgumentError("unsupported Lux layer: $(typeof(layer))"))
end

lower!(g, ::Lux.NoOpLayer, x, ps, st) = x
include("layers.jl")
include("containers.jl")
include("normalization.jl")
include("embedding.jl")
include("spatial.jl")


"""
    export_onnx(path, model, x, ps, st)

Write a fixed-shape inference graph using example input `x` and frozen parameters and state.
ONNX tensor dimensions are in reverse Julia order.
"""
function export_onnx(path::AbstractString, model, x::Union{AbstractArray, Number, AbstractString}, ps, st)
    g = Graph(ONNX.NodeProto[], ONNX.TensorProto[])
    state = Lux.testmode(st)
    sample = asarray(x)
    input = value_info("input", sample)
    result = lower!(g, model, Value{eltype(sample)}("input"), ps, state)
    prediction, _ = Lux.apply(model, x, ps, state)
    y = asarray(prediction)
    result isa Value{eltype(y)} || throw(ArgumentError("incompatible output type $(eltype(y))"))
    push!(g.nodes, ONNX.NodeProto(; op_type="Identity", input=[result.name], output=["output"]))
    graph = ONNX.GraphProto(; name="Lux", input=[input], output=[value_info("output", y)],
                            node=g.nodes, initializer=g.initializers)
    model_proto = ONNX.ModelProto(; graph, ir_version=8, producer_name="LuxONNX.jl",
                                  opset_import=[ONNX.OperatorSetIdProto(; version=18)])
    ONNX.save(path, model_proto)
    return path
end

end
