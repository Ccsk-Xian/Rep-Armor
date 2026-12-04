"""Fold the inverse, per-tensor INT8 layout conversions in final_best1.tflite."""

import argparse
import copy
from collections import Counter, defaultdict
from pathlib import Path

import flatbuffers
import numpy as np
import tensorflow as tf
from tensorflow.lite.python import schema_py_generated as schema


def rewrite(source):
    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(source, 0))
    assert len(model.subgraphs) == 1
    graph = model.subgraphs[0]
    ops = graph.operators
    kind = [model.operatorCodes[op.opcodeIndex].builtinCode for op in ops]
    builtin = schema.BuiltinOperator
    consumers = defaultdict(list)
    for i, op in enumerate(ops):
        for t in op.inputs:
            consumers[int(t)].append(i)
    public_outputs = set(graph.outputs)

    def const(t):
        return model.buffers[graph.tensors[t].buffer].data

    def permutation(t):
        return np.frombuffer(const(t), dtype="<i4")

    def quantization(t):
        tensor = graph.tensors[t]
        q = tensor.quantization
        assert tensor.type == schema.TensorType.INT8 and len(q.scale) == 1
        return tuple(q.scale), tuple(q.zeroPoint)

    removed, paths = set(), []
    for first, k in enumerate(kind):
        if k != builtin.TRANSPOSE or first in removed:
            continue
        tensor = int(ops[first].outputs[0])
        middle = []
        while tensor not in public_outputs and len(consumers[tensor]) == 1:
            i = consumers[tensor][0]
            op = ops[i]
            if kind[i] == builtin.TRANSPOSE and int(op.inputs[0]) == tensor:
                p = permutation(ops[first].inputs[1])
                q = permutation(op.inputs[1])
                if (p.size == q.size == 4 and np.array_equal(p[q], np.arange(4))
                    and all(quantization(ops[j].inputs[0]) == quantization(ops[j].outputs[0])
                            for j in (first, i))):
                    paths.append((first, middle, i, q.tolist()))
                    removed.update((first, i))
                break
            if kind[i] == builtin.PAD and int(op.inputs[0]) == tensor:
                pad = const(int(op.inputs[1]))
                if pad is None or len(pad) != 8 * 4:
                    break
            elif kind[i] == builtin.MUL and len(op.inputs) == 2 and list(op.inputs).count(tensor) == 1:
                scalar = next(t for t in op.inputs if t != tensor)
                data = const(scalar)
                shape = graph.tensors[scalar].shape
                if data is None or len(data) == 0 or (shape is not None and np.prod(shape) != 1):
                    break
            else:
                break
            middle.append(i)
            tensor = int(op.outputs[0])

    if len(removed) != 40 or len(removed) != kind.count(builtin.TRANSPOSE):
        raise ValueError(f"Expected exactly 40 removable transposes; found {len(removed)}")

    aliases = {}
    for first, middle, last, order in paths:
        aliases[int(ops[first].outputs[0])] = int(ops[first].inputs[0])
        aliases[int(ops[last].outputs[0])] = int(ops[last].inputs[0])
        for i in middle:
            op = ops[i]
            tensor = graph.tensors[op.outputs[0]]
            assert tensor.sparsity is None
            quantization(op.outputs[0])
            tensor.shape = np.asarray(tensor.shape)[order].copy()
            if tensor.shapeSignature is not None and len(tensor.shapeSignature) == 4:
                tensor.shapeSignature = np.asarray(tensor.shapeSignature)[order].copy()
            if kind[i] == builtin.PAD:
                pad_tensor = copy.copy(graph.tensors[op.inputs[1]])
                pad_tensor.name = (pad_tensor.name or b"paddings") + b"_nhwc"
                pad_buffer = schema.BufferT()
                pad_buffer.data = np.frombuffer(const(op.inputs[1]), dtype="<i4").reshape(4, 2)[order].copy().view(np.uint8).ravel()
                pad_tensor.buffer = len(model.buffers)
                model.buffers.append(pad_buffer)
                op.inputs = list(op.inputs)
                op.inputs[1] = len(graph.tensors)
                graph.tensors.append(pad_tensor)

    def resolve(t):
        while t in aliases:
            t = aliases[t]
        return t

    graph.operators = [op for i, op in enumerate(ops) if i not in removed]
    for op in graph.operators:
        op.inputs = [resolve(t) for t in op.inputs]
    graph.outputs = [resolve(t) for t in graph.outputs]
    for signature in model.signatureDefs or []:
        for output in signature.outputs or []:
            output.tensorIndex = resolve(output.tensorIndex)

    builder = flatbuffers.Builder(len(source))
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    print(f"Folded {len(removed)} TRANSPOSE ops: {len(ops)} -> {len(graph.operators)} operators.")
    print("Paths by number of interior operators:", dict(Counter(len(p[1]) for p in paths)))
    return bytes(builder.Output())


def verify(before, after):
    def interpreter(content):
        it = tf.lite.Interpreter(
            model_content=content, num_threads=1,
            experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        it.allocate_tensors()
        return it

    a, b = map(interpreter, (before, after))
    i1, i2 = a.get_input_details()[0], b.get_input_details()[0]
    o1, o2 = a.get_output_details()[0], b.get_output_details()[0]
    for left, right in ((i1, i2), (o1, o2)):
        assert np.array_equal(left["shape"], right["shape"])
        assert left["dtype"] == right["dtype"] == np.int8
        assert left["quantization"] == right["quantization"]

    shape = tuple(i1["shape"])
    rng = np.random.default_rng(0xC0FFEE01)
    tests = [np.full(shape, x, np.int8) for x in (-128, -14, 0, 127)]
    tests += [rng.integers(-128, 128, size=shape, dtype=np.int8) for _ in range(28)]
    for n, image in enumerate(tests, start=1):
        a.set_tensor(i1["index"], image)
        b.set_tensor(i2["index"], image)
        a.invoke()
        b.invoke()
        np.testing.assert_array_equal(a.get_tensor(o1["index"]), b.get_tensor(o2["index"]),
                                      err_msg=f"INT8 scores differ on input {n}")
    print(f"Verified bit-identical {int(np.prod(o1['shape']))} INT8 scores on each of {len(tests)} inputs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.destination.exists():
        parser.error("Destination already exists")
    source = args.source.read_bytes()
    output = rewrite(source)
    verify(source, output)
    with args.destination.open("xb") as f:
        f.write(output)
