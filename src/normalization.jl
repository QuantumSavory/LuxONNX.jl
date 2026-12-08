function lower!(g, layer::Lux.BatchNorm, x::Value{T}, ps, st) where {T}
    Bool(layer.track_stats) || throw(ArgumentError("BatchNorm requires stored running statistics (track_stats=true)"))
    require_type(x, "BatchNormalization", (Float16, Float32, Float64, BFloat16))
    scale = weight!(g, x, Bool(layer.affine) ? ps.scale : ones(T, layer.chs))
    bias = weight!(g, x, Bool(layer.affine) ? ps.bias : zeros(T, layer.chs))
    mean = weight!(g, x, st.running_mean)
    variance = weight!(g, x, st.running_var)
    y = node!(g, "BatchNormalization", x, scale, bias, mean, variance; epsilon=Float32(layer.epsilon))
    return activation!(g, layer.activation, y)
end

lower!(g, ::Lux.Dropout, x::Value, ps, st) = x
