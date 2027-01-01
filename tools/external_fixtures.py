"""Repackage local comparison models with shared external initializer files."""
import argparse
from pathlib import Path
import shutil

import onnx


def convert(source, dest, name):
    model = onnx.load(source / f"{name}.onnx")
    graph = model.graph
    # The OCR fixtures export their weights as Constant nodes.
    for node in list(graph.node) if name not in ("mobile", "resnet") else ():
        if (node.op_type == "Constant" and len(node.attribute) == 1
                and node.attribute[0].name == "value"):
            tensor = graph.initializer.add()
            tensor.CopyFrom(node.attribute[0].t)
            tensor.name = node.output[0]
            graph.node.remove(node)
    for tensor in graph.initializer:
        if not tensor.raw_data:
            array = onnx.numpy_helper.to_array(tensor)
            tensor.CopyFrom(onnx.numpy_helper.from_array(array, tensor.name))
    onnx.save_model(model, dest / f"{name}.onnx", save_as_external_data=True,
                    all_tensors_to_one_file=True, location=f"{name}.bin", size_threshold=64)
    if name == "MatMulNBits":
        shutil.copyfile(source / f"{name}.npy", dest / f"{name}.npy")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path, help="new directory for generated files")
    parser.add_argument("models", nargs="+", choices="mobile resnet rec det minilm silero MatMulNBits".split())
    args = parser.parse_args()
    args.dest.mkdir()
    for model_name in dict.fromkeys(args.models):
        convert(args.source, args.dest, model_name)
