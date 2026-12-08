function require_type(::Value{T}, op, allowed) where {T}
    T in allowed || throw(ArgumentError("ONNX $op does not support $T"))
end

function initializer!(g, a::AbstractArray{T}) where {T}
    T in tensor_types || throw(ArgumentError("no ONNX tensor type for $T"))
    name = "c$(length(g.initializers) + 1)"
    push!(g.initializers, tensor(name, a))
    return Value{T}(name)
end

function weight!(g, ::Value{T}, a) where {T}
    eltype(a) === T || throw(ArgumentError("expected $T parameters, got $(eltype(a))"))
    return initializer!(g, a)
end

function activation!(g, f, x)
    f === identity && return x
    if f === Lux.relu
        require_type(x, "Relu", (floats..., Int8, Int16, Int32, Int64))
        return node!(g, "Relu", x)
    end
    if f === Lux.swish
        require_type(x, "Sigmoid", floats)
        return node!(g, "Mul", x, node!(g, "Sigmoid", x))
    end
    if f === tanh || f === Lux.sigmoid
        op = f === tanh ? "Tanh" : "Sigmoid"
        require_type(x, op, floats)
        return node!(g, op, x)
    end
    throw(ArgumentError("unsupported Lux activation: $f"))
end

function lower!(g, layer::Lux.Dense, x, ps, st)
    require_type(x, "MatMul", (floats..., Int32, Int64, UInt32, UInt64))
    # A single feature can also arrive as a rank-zero tensor in Lux.
    y = if size(ps.weight, 2) == 1
        node!(g, "Mul", x, weight!(g, x, vec(ps.weight)))
    else
        node!(g, "MatMul", x, weight!(g, x, ps.weight))
    end
    if hasproperty(ps, :bias)
        y = node!(g, "Add", y, weight!(g, x, vec(ps.bias)))
    end
    return activation!(g, layer.activation, y)
end

function lower!(g, chain::Lux.Chain, x, ps, st)
    for (key, layer) in pairs(chain.layers)
        x = lower!(g, layer, x, ps[key], st[key])
    end
    return x
end
