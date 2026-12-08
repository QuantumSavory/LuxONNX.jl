function lower!(g, layer::Lux.Scale, x, ps, st)
    require_type(x, "Mul", (floats..., integers...))
    y = node!(g, "Mul", x, weight!(g, x, ps.weight))
    if Bool(layer.use_bias)
        y = node!(g, "Add", y, weight!(g, x, ps.bias))
    end
    return activation!(g, layer.activation, y)
end
