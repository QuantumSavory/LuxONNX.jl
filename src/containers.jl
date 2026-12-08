function add!(g, x::Value{T}, y::Value) where {T}
    y isa Value{T} || throw(ArgumentError("residual inputs must have the same element type"))
    require_type(x, "Add", (floats..., integers...))
    return node!(g, "Add", x, y)
end

function lower!(g, layer::Lux.SkipConnection, x, ps, st)
    layer.connection === (+) || throw(ArgumentError("SkipConnection requires +"))
    return add!(g, lower!(g, layer.layers, x, ps, st), x)
end
