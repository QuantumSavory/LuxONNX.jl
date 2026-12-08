function lower!(g, layer::Lux.Embedding, x::Value{T}, ps, st) where {T}
    layer.in_dims isa Tuple && throw(ArgumentError("Embedding requires a one-dimensional vocabulary"))
    require_type(x, "Embedding indices", integers)
    indices = if T === Int64
        x
    else
        node!(g, "Cast", x; outtype=Int64, to=Int(ONNX.var"TensorProto.DataType".INT64))
    end
    # Lux indices are in 1:vocabulary_size. Gather uses zero-based indices.
    rows = node!(g, "Sub", indices, initializer!(g, fill(Int64(1))))
    return node!(g, "Gather", initializer!(g, ps.weight), rows; axis=0)
end
