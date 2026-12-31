import json
from pathlib import Path

import numpy as np
import onnx

ROOT = Path(__file__).resolve().parent.parent


def main():
    head = np.load(ROOT / "models" / "artreal-head.npz")
    t = json.loads((ROOT / "config" / "thresholds.json").read_text())
    values = {
        "wrapped.head.weight": head["weight"][None] * t["slope"],
        "wrapped.head.bias": np.array([head["bias"] * t["slope"] + t["shift"]]),
    }
    model = onnx.load(str(ROOT / "models" / "frontier-2026-08.onnx"))
    for tensor in model.graph.initializer:
        if tensor.name in values:
            old = onnx.numpy_helper.to_array(tensor)
            new = values[tensor.name].astype(old.dtype).reshape(old.shape)
            tensor.CopyFrom(onnx.numpy_helper.from_array(new, tensor.name))
    model.producer_name = "ArtReal"
    onnx.checker.check_model(model)
    onnx.save(model, str(ROOT / "models" / "artreal.onnx"))
    print("saved models/artreal.onnx")


if __name__ == "__main__":
    main()
