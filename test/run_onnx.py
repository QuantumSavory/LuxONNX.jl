# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26", "onnx==1.23.2", "onnxruntime==1.32.0"]
# ///
"""Compare an ONNX model with saved ONNX backend-test datasets."""

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx.reference import ReferenceEvaluator


def load_tensor(path):
    return onnx.numpy_helper.to_array(onnx.load_tensor(path))


def compare_tensor(actual, expected, rtol, atol):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise AssertionError(
            f"got {actual.dtype}{actual.shape}, expected {expected.dtype}{expected.shape}"
        )
    if np.iscomplexobj(expected):
        compare_tensor(actual.real, expected.real, rtol, atol)
        compare_tensor(actual.imag, expected.imag, rtol, atol)
    elif np.issubdtype(expected.dtype, np.floating) or expected.dtype.name == "bfloat16":
        np.testing.assert_allclose(
            actual.astype(np.float64), expected.astype(np.float64),
            rtol=rtol, atol=atol, equal_nan=True,
        )
    else:
        np.testing.assert_array_equal(actual, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("datasets", type=Path, nargs="+")
    parser.add_argument("--backend", choices=["runtime", "reference"], default="runtime")
    parser.add_argument("--rtol", type=float, default=1e-5)
    parser.add_argument("--atol", type=float, default=1e-6)
    args = parser.parse_args()

    model = onnx.load(args.model)
    onnx.checker.check_model(model, full_check=True)
    if args.backend == "reference":
        session = ReferenceEvaluator(model)
        input_names = session.input_names
    else:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(
            str(args.model), options, providers=["CPUExecutionProvider"]
        )
        input_names = [input.name for input in session.get_inputs()]

    for dataset in args.datasets:
        inputs = {
            name: load_tensor(dataset / f"input_{i}.pb") for i, name in enumerate(input_names)
        }
        if len(inputs) != len(list(dataset.glob("input_*.pb"))):
            raise ValueError(f"{dataset} has the wrong number of input fixtures")
        outputs = session.run(None, inputs)
        if len(outputs) != len(list(dataset.glob("output_*.pb"))):
            raise ValueError(f"{dataset} has the wrong number of output fixtures")
        for i, actual in enumerate(outputs):
            path = dataset / f"output_{i}.pb"
            try:
                compare_tensor(actual, load_tensor(path), args.rtol, args.atol)
            except AssertionError as exc:
                exc.add_note(str(path))
                raise


if __name__ == "__main__":
    main()
