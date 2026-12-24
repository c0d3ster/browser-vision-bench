"""Run with: python -m pytest scripts"""
import hashlib
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from pack8 import pack, unpack

FIXTURES = Path(__file__).resolve().parent.parent / 'test' / 'fixtures'
# test/pack8.test.ts expects the same from the page's unpacker.
TINY_REBUILT = '88bb869f835abc88ddf526973c024457d355e97bbb258be1a03280c3597913e9'


def model_with(**weights: np.ndarray) -> bytes:
    output = helper.make_tensor_value_info('y', TensorProto.FLOAT16, None)
    tensors = [numpy_helper.from_array(values, name) for name, values in weights.items()]
    graph = helper.make_graph([helper.make_node('Identity', [tensors[0].name], ['y'])], 'g', [], [output], tensors)
    return helper.make_model(graph).SerializeToString()


def weights_of(model: bytes) -> dict[str, np.ndarray]:
    return {tensor.name: numpy_helper.to_array(tensor) for tensor in onnx.load_from_string(model).graph.initializer}


def test_big_weights_come_back_within_half_a_step_and_the_rest_unchanged():
    random = np.random.default_rng(0)
    # Channels of very different sizes, which one scale for the whole tensor would flatten.
    big = (random.normal(size=(64, 128)) * np.logspace(-3, 1, 64)[:, None]).astype(np.float16)
    bias = random.normal(size=128).astype(np.float16)
    ints = np.arange(5000).reshape(50, 100)
    model = model_with(big=big, bias=bias, ints=ints)
    packed = pack(model)
    rebuilt = weights_of(unpack(packed))
    assert len(packed) < len(model) - big.size + 1000
    step = np.abs(big).max(axis=1, keepdims=True).astype(np.float32) / 127
    # Half a step, plus what rounding the result to FP16 adds.
    assert (np.abs(rebuilt['big'].astype(np.float32) - big) <= step * 0.54).all()
    np.testing.assert_array_equal(rebuilt['bias'], bias)
    np.testing.assert_array_equal(rebuilt['ints'], ints)


def test_two_tensors_with_the_same_bytes_keep_their_own_places():
    same = np.random.default_rng(1).normal(size=(64, 64)).astype(np.float16)
    rebuilt = weights_of(unpack(pack(model_with(a=same, b=same))))
    np.testing.assert_array_equal(rebuilt['a'], rebuilt['b'])


def test_a_model_with_nothing_to_pack_is_unchanged():
    model = model_with(small=np.ones((4, 4), np.float16))
    assert unpack(pack(model)) == model


def test_packs_and_rebuilds_the_fixture_the_page_is_tested_with():
    packed = (FIXTURES / 'tiny-fp16.pack8').read_bytes()
    assert pack((FIXTURES / 'tiny-fp16.onnx').read_bytes()) == packed
    assert hashlib.sha256(unpack(packed)).hexdigest() == TINY_REBUILT
