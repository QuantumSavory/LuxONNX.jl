# ONNX lists all lower pads before all upper pads, in ONNX spatial axis order.
function spatial_pads(pad, rank)
    if length(pad) == rank
        sides = collect(reverse(pad))
        return vcat(sides, sides)
    end
    return [reverse(pad[1:2:end])..., reverse(pad[2:2:end])...]
end

function lower!(g, layer::Lux.Conv, x::Value, ps, st)
    require_type(x, "Conv", (Float16, Float32, Float64))
    n = length(layer.kernel_size)
    # ONNX Conv computes cross-correlation.
    kernel = Bool(layer.cross_correlation) ? ps.weight : reverse(ps.weight; dims=Tuple(1:n))
    weight = weight!(g, x, kernel)
    bias = hasproperty(ps, :bias) ? (weight!(g, x, vec(ps.bias)),) : ()
    y = node!(g, "Conv", x, weight, bias...;
        group=layer.groups, strides=collect(reverse(layer.stride)),
        dilations=collect(reverse(layer.dilation)), pads=spatial_pads(layer.pad, n))
    return activation!(g, layer.activation, y)
end

lower!(g, ::Lux.FlattenLayer{Nothing}, x::Value, ps, st) =
    node!(g, "Flatten", x; axis=1)
