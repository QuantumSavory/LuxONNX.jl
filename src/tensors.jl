const floats = (Float16, BFloat16, Float32, Float64)
const integers = (Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64)
const tensor_types = (floats..., integers..., Bool, String, ComplexF32, ComplexF64)

asarray(x::AbstractArray) = x
asarray(x::Union{Number,AbstractString}) = fill(x)

function value_info(name, a)
    eltype(a) in tensor_types || throw(ArgumentError("no ONNX tensor type for $(eltype(a))"))
    return ONNX.ValueInfoProto(name, eltype(a), collect(reverse(size(a))))
end

tensor(name, a) = ONNX.TensorProto(name, a)

# ONNXLowLevel's Julia convenience constructors do not yet map BFloat16.
const bf16_code = Int32(ONNX.var"TensorProto.DataType".BFLOAT16)

function value_info(name, a::AbstractArray{BFloat16})
    dims = ONNX.var"TensorShapeProto.Dimension".(collect(reverse(size(a))))
    t = ONNX.var"TypeProto.Tensor"(bf16_code, ONNX.TensorShapeProto(; dim=dims))
    return ONNX.ValueInfoProto(; name, var"#type"=ONNX.TypeProto(; value=OneOf(:tensor_type, t)))
end

function tensor(name, a::AbstractArray{BFloat16})
    return ONNX.TensorProto(; name, dims=collect(reverse(size(a))), data_type=bf16_code,
                            raw_data=reinterpret(UInt8, vec(Array(a))))
end
