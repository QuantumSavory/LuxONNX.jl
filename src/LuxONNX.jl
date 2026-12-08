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
include("scale.jl")
include("containers.jl")
include("normalization.jl")
include("embedding.jl")
include("spatial.jl")


ports(x) = (x,)
ports(x::Tuple) = x
portname(base, i, n) = n == 1 ? base : "$(base)_$i"

"""
    export_onnx(path, model, x, ps, st)

Write a fixed-shape inference graph for tensor or tuple input `x`.
Freeze parameters and test-mode state. ONNX tensor axes are in reverse Julia order.
"""
function export_onnx(path::AbstractString, model, x, ps, st)
    g = Graph(ONNX.NodeProto[], ONNX.TensorProto[])
    state = Lux.testmode(st)
    samples = map(asarray, ports(x))
    names = ntuple(i -> portname("input", i, length(samples)), length(samples))
    inputs = map(value_info, names, samples)
    values = map((name, a) -> Value{eltype(a)}(name), names, samples)
    result = lower!(g, model, x isa Tuple ? values : only(values), ps, state)

    prediction, _ = Lux.apply(model, x, ps, state)
    ys = map(asarray, ports(prediction))
    results = ports(result)
    length(ys) == length(results) || throw(ArgumentError("incompatible output count"))
    outputs = map(eachindex(ys)) do i
        y, value = ys[i], results[i]
        value isa Value{eltype(y)} || throw(ArgumentError("incompatible output type $(eltype(y))"))
        name = portname("output", i, length(ys))
        push!(g.nodes, ONNX.NodeProto(; op_type="Identity", input=[value.name], output=[name]))
        return value_info(name, y)
    end
    graph = ONNX.GraphProto(; name="Lux", input=collect(inputs), output=outputs,
                            node=g.nodes, initializer=g.initializers)
    model_proto = ONNX.ModelProto(; graph, ir_version=8, producer_name="LuxONNX.jl",
                                  opset_import=[ONNX.OperatorSetIdProto(; version=18)])
    ONNX.save(path, model_proto)
    return path
end

end
