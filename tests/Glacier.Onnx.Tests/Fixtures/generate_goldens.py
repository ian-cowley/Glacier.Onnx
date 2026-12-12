#!/usr/bin/env python3
"""
Generates deterministic seeded (seed=1234) input and golden output fixtures
for real ONNX Model Zoo and TFLite MobileNet v1 models using onnxruntime
and ai-edge-litert. Run offline only; CI tests consume the generated .bin/.json files.
"""

import json
from pathlib import Path
import numpy as np
import onnxruntime as ort
import ai_edge_litert.interpreter as litert

SEED = 1234
FIXTURES_DIR = Path(__file__).resolve().parent


def write_tensor_files(prefix: Path, name: str, arr: np.ndarray, scale: float = 0.0, zero_point: int = 0) -> None:
    arr_le = np.ascontiguousarray(arr)
    bin_path = Path(f"{prefix}.bin")
    json_path = Path(f"{prefix}.json")
    bin_path.write_bytes(arr_le.tobytes(order="C"))
    meta = {
        "name": name,
        "dtype": str(arr_le.dtype),
        "shape": list(arr_le.shape),
        "scale": float(scale),
        "zero_point": int(zero_point),
    }
    json_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def generate_onnx(model_name: str) -> None:
    rng = np.random.default_rng(SEED)
    model_path = FIXTURES_DIR / model_name
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    shape = [d if isinstance(d, int) and d > 0 else 1 for d in inp.shape]
    if inp.type == "tensor(float)":
        x = rng.uniform(0.0, 1.0, size=shape).astype(np.float32)
    elif inp.type == "tensor(uint8)":
        x = rng.integers(0, 256, size=shape, dtype=np.uint8)
    elif inp.type == "tensor(int8)":
        x = rng.integers(-128, 128, size=shape, dtype=np.int8)
    else:
        raise ValueError(f"Unsupported ONNX input type: {inp.type}")

    out_meta = sess.get_outputs()[0]
    outputs = sess.run([out_meta.name], {inp.name: x})
    y = np.asarray(outputs[0])

    stem = FIXTURES_DIR / model_path.stem
    write_tensor_files(Path(str(stem) + ".input"), inp.name, x)
    write_tensor_files(Path(str(stem) + ".golden"), out_meta.name, y)
    top1 = int(np.argmax(y))
    print(f"[ONNX] {model_name}: in={x.shape} ({x.dtype}) -> out={y.shape} ({y.dtype}), top1={top1}")


def generate_tflite(model_name: str) -> None:
    rng = np.random.default_rng(SEED)
    model_path = FIXTURES_DIR / model_name
    interp = litert.Interpreter(model_path=str(model_path))
    interp.allocate_tensors()

    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    shape = [int(d) for d in in_det["shape"]]
    dtype = in_det["dtype"]

    if dtype == np.float32:
        x = rng.uniform(-1.0, 1.0, size=shape).astype(np.float32)
    elif dtype == np.uint8:
        x = rng.integers(0, 256, size=shape, dtype=np.uint8)
    elif dtype == np.int8:
        x = rng.integers(-128, 128, size=shape, dtype=np.int8)
    else:
        raise ValueError(f"Unsupported TFLite input dtype: {dtype}")

    interp.set_tensor(in_det["index"], x)
    interp.invoke()
    y = interp.get_tensor(out_det["index"]).copy()

    in_q = in_det.get("quantization", (0.0, 0))
    out_q = out_det.get("quantization", (0.0, 0))

    stem = FIXTURES_DIR / model_path.stem
    write_tensor_files(Path(str(stem) + ".input"), in_det["name"], x, scale=in_q[0], zero_point=in_q[1])
    write_tensor_files(Path(str(stem) + ".golden"), out_det["name"], y, scale=out_q[0], zero_point=out_q[1])
    top1 = int(np.argmax(y))
    print(f"[TFLITE] {model_name}: in={x.shape} ({x.dtype}) -> out={y.shape} ({y.dtype}), top1={top1}")


def main() -> None:
    for m in ["mnist-12.onnx", "mnist-12-int8.onnx", "squeezenet1.0-12-int8.onnx"]:
        generate_onnx(m)
    for m in ["mobilenet_v1_0.25_128.tflite", "mobilenet_v1_0.25_128_quant.tflite"]:
        generate_tflite(m)


if __name__ == "__main__":
    main()
