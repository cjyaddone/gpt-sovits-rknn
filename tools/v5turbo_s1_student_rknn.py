"""Export the student's static semantic decoder and invoke it through RKNN C API."""

import argparse
import ctypes
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from v5turbo_s1_student import CODEBOOK


class DecoderGraph(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, state, valid, text=None, text_valid=None):
        memory = (text, text_valid) if self.model.cross else None
        return self.model.decode_features(state, valid, memory)


class RKNNDecoder:
    def __init__(self, lib, model_path, model, frames, text_frames=64):
        self.lib = ctypes.CDLL(str(lib.resolve()))
        self.model = model
        self.frames = frames
        self.text_frames = text_frames
        self.context = ctypes.c_uint64()
        self.width = model.frame_position.embedding_dim
        ptr = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
        self.lib.student_open.argtypes = (ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint64),
                                          ctypes.c_uint32, ctypes.c_uint32)
        self.lib.student_run.argtypes = (ctypes.c_uint64, ptr, ptr, ptr, ctypes.c_uint32, ctypes.c_uint32)
        self.lib.student_close.argtypes = (ctypes.c_uint64,)
        inputs = (bytes(model_path), ctypes.byref(self.context), frames, self.width)
        if model.cross:
            self.lib.student_cross_open.argtypes = (*self.lib.student_open.argtypes, ctypes.c_uint32)
            self.lib.student_cross_run.argtypes = (ctypes.c_uint64, ptr, ptr, ptr, ptr, ptr,
                                                  ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32)
            status = self.lib.student_cross_open(*inputs, text_frames)
        else:
            status = self.lib.student_open(*inputs)
        if status:
            raise RuntimeError(f"RKNN student init failed ({status})")
        self.logits = np.empty((1, frames, CODEBOOK), dtype=np.float32)

    def __call__(self, frame, valid, codes, memory=None):
        if frame.device.type != "cpu" or frame.shape[0] != 1 or frame.shape[1] > self.frames:
            raise ValueError("RKNN student requires batch 1 with a matching static bucket")
        count = frame.shape[1]
        h = self.model.decoder_input(frame, codes)
        state = F.pad(h, (0, 0, 0, self.frames - count)).contiguous().numpy()
        mask = F.pad(valid, (0, self.frames - count)).float().contiguous().numpy()
        if self.model.cross:
            text, text_valid = memory
            padding = self.text_frames - text.shape[1]
            if padding < 0:
                raise ValueError("Text exceeds the static cross-attention bucket")
            text = F.pad(text, (0, 0, 0, padding)).contiguous().numpy()
            text_mask = F.pad(text_valid, (0, padding)).float().contiguous().numpy()
            status = self.lib.student_cross_run(self.context, state, mask, text, text_mask, self.logits,
                                                self.frames, self.width, self.text_frames)
        else:
            status = self.lib.student_run(self.context, state, mask, self.logits, self.frames, self.width)
        if status:
            raise RuntimeError(f"RKNN student decoder failed ({status})")
        return torch.from_numpy(self.logits[:, :count])

    def close(self):
        status = self.lib.student_close(self.context)
        if status:
            raise RuntimeError(f"RKNN student close failed ({status})")


@torch.inference_mode()
def export(args):
    import onnx
    import onnxruntime as ort
    from v5turbo_s1_student_run import loaded_student

    torch.set_num_threads(4)
    model = loaded_student(args.checkpoint, torch.device("cpu"))
    graph = DecoderGraph(model).eval()
    generator = torch.Generator().manual_seed(876)
    state = torch.randn((1, args.frames, model.frame_position.embedding_dim), generator=generator)
    valid = torch.arange(args.frames)[None].lt(args.frames // 2).float()
    inputs = {"state": state, "valid": valid}
    if model.cross:
        inputs["text"] = torch.randn((1, args.text_frames, model.frame_position.embedding_dim), generator=generator)
        inputs["text_valid"] = torch.arange(args.text_frames)[None].lt(args.text_frames // 2).float()
    expected = graph(**inputs).numpy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(graph, tuple(inputs.values()), str(args.output), input_names=list(inputs),
                      output_names=["logits"], opset_version=17, dynamo=False)
    onnx.checker.check_model(str(args.output))
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 4
    runtime = ort.InferenceSession(str(args.output), sess_options=settings, providers=["CPUExecutionProvider"])
    actual, = runtime.run(None, {name: tensor.numpy() for name, tensor in inputs.items()})
    np.testing.assert_allclose(actual, expected, atol=5e-5, rtol=2e-4)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--frames", type=int, choices=(64, 128), default=128)
    p.add_argument("--text-frames", type=int, choices=(64, 128), default=64)
    p.add_argument("--output", required=True, type=Path)
    export(p.parse_args())


if __name__ == "__main__":
    main()
