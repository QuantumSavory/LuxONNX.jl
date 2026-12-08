function add!(g, x::Value{T}, y::Value) where {T}
    y isa Value{T} || throw(ArgumentError("residual inputs must have the same element type"))
    require_type(x, "Add", (floats..., integers...))
    return node!(g, "Add", x, y)
end

function lower!(g, layer::Lux.SkipConnection, x, ps, st)
    layer.connection === (+) || throw(ArgumentError("SkipConnection requires +"))
    return add!(g, lower!(g, layer.layers, x, ps, st), x)
end

function lower!(g, layer::Lux.Parallel, x, ps, st)
    connection = layer.connection
    connection in (nothing, +) || throw(ArgumentError("Parallel requires + or nothing"))
    names = keys(layer.layers)
    if x isa Tuple && length(x) != length(names)
        throw(ArgumentError("Parallel requires one input per branch"))
    end
    ys = ntuple(length(names)) do i
        key = names[i]
        input = x isa Tuple ? x[i] : x
        lower!(g, layer.layers[key], input, ps[key], st[key])
    end
    return isnothing(connection) ? ys : reduce((a, b) -> add!(g, a, b), ys)
end
