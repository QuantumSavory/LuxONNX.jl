spatial_axes(xs) = collect(reverse(xs))

# ONNX lists all lower pads before all upper pads, in ONNX spatial axis order.
function spatial_pads(pad, rank)
    all(>=(0), pad) || throw(ArgumentError("ONNX spatial padding must be nonnegative"))
    if length(pad) == rank
        sides = spatial_axes(pad)
        return vcat(sides, sides)
    end
    return vcat(spatial_axes(pad[1:2:end]), spatial_axes(pad[2:2:end]))
end

function lower!(g, layer::Lux.Conv, x::Value, ps, st)
    require_type(x, "Conv", (Float16, Float32, Float64))
    n = length(layer.kernel_size)
    # ONNX Conv computes cross-correlation.
    kernel = Bool(layer.cross_correlation) ? ps.weight : reverse(ps.weight; dims=Tuple(1:n))
    weight = weight!(g, x, kernel)
    bias = hasproperty(ps, :bias) ? (weight!(g, x, vec(ps.bias)),) : ()
    y = node!(g, "Conv", x, weight, bias...;
        group=layer.groups, strides=spatial_axes(layer.stride),
        dilations=spatial_axes(layer.dilation), pads=spatial_pads(layer.pad, n))
    return activation!(g, layer.activation, y)
end

lower!(g, ::Lux.FlattenLayer{Nothing}, x::Value, ps, st) =
    node!(g, "Flatten", x; axis=1)

function pool_attrs(mode)
    return (; kernel_shape=spatial_axes(mode.kernel_size), strides=spatial_axes(mode.stride),
        pads=spatial_pads(mode.pad, length(mode.kernel_size)))
end

function lower!(g, layer::Lux.MaxPool, x::Value, ps, st)
    require_type(x, "MaxPool", (Float16, Float32, Float64, Int8, UInt8))
    mode = layer.layer.mode
    return node!(g, "MaxPool", x; pool_attrs(mode)..., dilations=spatial_axes(mode.dilation))
end

function lower!(g, layer::Lux.MeanPool, x::Value, ps, st)
    require_type(x, "AveragePool", (Float16, Float32, Float64))
    mode = layer.layer.mode
    all(isone, mode.dilation) || throw(ArgumentError("ONNX opset 18 requires unit MeanPool dilation"))
    return node!(g, "AveragePool", x; pool_attrs(mode)..., count_include_pad=1)
end
