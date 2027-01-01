import json
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nets
from common import ROOT

MODELS = ROOT / "models"
CLOSE = 2304


def scorer(data, weight, bias):
    model = onnx.load_from_string(data)
    graph = model.graph
    graph.initializer.append(numpy_helper.from_array(weight.astype(np.float32)[:, None], "ar_weight"))
    graph.initializer.append(numpy_helper.from_array(np.array([bias], np.float32), "ar_bias"))
    graph.node.append(helper.make_node("MatMul", ["ar_features", "ar_weight"], ["ar_product"]))
    graph.node.append(helper.make_node("Add", ["ar_product", "ar_bias"], ["score"]))
    del graph.output[:]
    graph.output.append(helper.make_tensor_value_info("score", TensorProto.FLOAT, None))
    used = {i for n in graph.node for i in n.input}
    kept = [t for t in graph.initializer if t.name in used]
    del graph.initializer[:]
    graph.initializer.extend(kept)
    model.producer_name = "ArtReal"
    return model


def split(model, name, limit=96_000_000):
    part, offset, files = 0, 0, {}
    for t in model.graph.initializer:
        raw = numpy_helper.to_array(t).tobytes()
        if len(raw) < 4096:
            continue
        if offset + len(raw) > limit:
            part, offset = part + 1, 0
        file = f"{name}-{part + 1}.bin"
        files.setdefault(file, []).append(raw)
        t.ClearField("raw_data")
        for field in ("float_data", "int32_data", "int64_data"):
            t.ClearField(field)
        t.data_location = TensorProto.EXTERNAL
        del t.external_data[:]
        for k, v in (("location", file), ("offset", offset), ("length", len(raw))):
            t.external_data.add(key=k, value=str(v))
        offset += len(raw)
    for file, chunks in files.items():
        (MODELS / file).write_bytes(b"".join(chunks))
    onnx.save(model, str(MODELS / f"{name}.onnx"))
    return [f"{name}.onnx", *files]


def main():
    head = np.load(MODELS / "artreal-head.npz")
    t = json.loads((ROOT / "config" / "thresholds.json").read_text())
    w, b = head["weight"] * t["slope"], float(head["bias"]) * t["slope"] + t["shift"]
    close = nets.expose(nets.FORENSIC, "/wrapped/blocks/blocks.{}/Add_1_output_0", "/wrapped/Gather_1_output_0", True)
    wide = nets.expose(nets.VISION, "/vision_model/encoder/layers.{}/Add_1_output_0", "graph_output_cast_1", False)
    onnx.save(scorer(close, w[:CLOSE], 0.0), str(MODELS / "artreal.onnx"))
    made = ["artreal.onnx", *split(scorer(wide, w[CLOSE:], b), "artreal-whole")]
    for name in made:
        print(name, round((MODELS / name).stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
