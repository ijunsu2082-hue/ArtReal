import os
import sys
import threading

if os.environ.get("ORT_PATH"):
    sys.path.insert(0, os.environ["ORT_PATH"])

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

import fetch
from common import DATA, ROOT, resize_short
from artreal.detector import CROP, RESIZE, crop_at, to_array

FORENSIC = ROOT / "models" / "frontier-2026-08.onnx"
VISION = DATA / "candidates" / "siglip2.onnx"
SOURCES = {
    FORENSIC: f"{fetch.HF}/Thermostatic/community-forensics-frontier-detector-2026-08/resolve/main/community_forensics_frontier_fp16.onnx",
    VISION: f"{fetch.HF}/onnx-community/siglip2-base-patch16-384-ONNX/resolve/main/onnx/vision_model_fp16.onnx",
}
LAYERS = [2, 4, 6, 8, 10]
SPOTS = [(0.5, 0.5), (0.0, 0.0), (1.0, 1.0)]
GPU = threading.Lock()


def expose(path, pattern, pooled, token):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(fetch.get(SOURCES[path]).content)
    model = onnx.load(str(path))
    graph = model.graph
    version = next(o.version for o in model.opset_import if o.domain in ("", "ai.onnx"))
    parts = [pooled]
    graph.initializer.append(numpy_helper.from_array(np.array([1], np.int64), "ar_axis"))
    graph.initializer.append(numpy_helper.from_array(np.array(0, np.int64), "ar_first"))
    for i in LAYERS:
        name, out = pattern.format(i), f"ar_layer_{i}"
        if token:
            graph.node.append(helper.make_node("Gather", [name, "ar_first"], [out], axis=1))
        elif version >= 18:
            graph.node.append(helper.make_node("ReduceMean", [name, "ar_axis"], [out], keepdims=0))
        else:
            graph.node.append(helper.make_node("ReduceMean", [name], [out], axes=[1], keepdims=0))
        parts.append(out)
    for k, part in enumerate(parts):
        graph.node.append(helper.make_node("Cast", [part], [f"ar_out_{k}"], to=TensorProto.FLOAT))
    graph.node.append(helper.make_node("Concat", [f"ar_out_{k}" for k in range(len(parts))], ["ar_features"], axis=1))
    del graph.output[:]
    graph.output.append(helper.make_tensor_value_info("ar_features", TensorProto.FLOAT, None))
    return model.SerializeToString()


class Net:
    def __init__(self, data):
        gpu = "DmlExecutionProvider" in ort.get_available_providers()
        opts = ort.SessionOptions()
        opts.log_severity_level = 4
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        opts.intra_op_num_threads = 2
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        for name, size in (("batch", 1), ("batch_size", 1), ("num_channels", 3), ("height", 384), ("width", 384)):
            opts.add_free_dimension_override_by_name(name, size)
        self.session = ort.InferenceSession(data, opts, providers=["DmlExecutionProvider" if gpu else "CPUExecutionProvider"])
        self.name = self.session.get_inputs()[0].name


    def __call__(self, x):
        with GPU:
            return self.session.run(None, {self.name: x[None]})[0].ravel().astype(np.float16)


def load():
    forensic = Net(expose(FORENSIC, "/wrapped/blocks/blocks.{}/Add_1_output_0", "/wrapped/Gather_1_output_0", True))
    vision = Net(expose(VISION, "/vision_model/encoder/layers.{}/Add_1_output_0", "graph_output_cast_1", False))
    return forensic, vision


def whole(img):
    from PIL import Image

    x = np.asarray(img.resize((384, 384), Image.BILINEAR), np.float32) / 127.5 - 1
    return x.transpose(2, 0, 1)


def describe(img, forensic, vision, spots=SPOTS):
    small = resize_short(img, RESIZE)
    close = np.stack([forensic(to_array(crop_at(small, a, b))) for a, b in spots])
    return close, vision(whole(img))
