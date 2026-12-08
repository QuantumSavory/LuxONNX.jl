function lower!(g, layer::Lux.BatchNorm, x::Value{T}, ps, st) where {T}
    Bool(layer.track_stats) || throw(ArgumentError("BatchNorm requires stored running statistics (track_stats=true)"))
    require_type(x, "BatchNormalization", (Float16, Float32, Float64, BFloat16))
    scale = weight!(g, x, Bool(layer.affine) ? ps.scale : ones(T, layer.chs))
    bias = weight!(g, x, Bool(layer.affine) ? ps.bias : zeros(T, layer.chs))
    mean = weight!(g, x, st.running_mean)
    variance = weight!(g, x, st.running_var)
    epsilon = T(layer.epsilon)
    stored = Float32(epsilon)
    if iszero(stored) != iszero(epsilon) || isfinite(stored) != isfinite(epsilon)
        throw(ArgumentError("BatchNorm epsilon is outside the ONNX Float32 attribute range"))
    end
    y = node!(g, "BatchNormalization", x, scale, bias, mean, variance; epsilon=stored)
    return activation!(g, layer.activation, y)
end

lower!(g, ::Lux.Dropout, x::Value, ps, st) = x
