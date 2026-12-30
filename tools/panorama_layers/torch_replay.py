"""CPU replay of the two pinned PTRDMS YOLOv8 checkpoints without Ultralytics."""
import hashlib
from io import BytesIO
import pickle
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision.ops import nms


DETECTOR = "168fc5eb556ebc5a8266b9d934af0c953da221d1de8ab41fb9bcb7f736bafabd"
CLASSIFIER = "934d2f956117e02e45bdb1e03922c85a51820c007c990497b2df4b68a295563c"


class Layer(nn.Module):
    """Forward operations for the blocks present in these two saved models."""
    def forward(self, x):
        kind = type(self).__name__
        if kind == "Conv":
            return self.act(self.bn(self.conv(x)))
        if kind == "Bottleneck":
            y = self.cv2(self.cv1(x))
            return x + y if self.add else y
        if kind == "C2f":
            parts = list(self.cv1(x).chunk(2, 1))
            for block in self.m:
                parts.append(block(parts[-1]))
            return self.cv2(torch.cat(parts, 1))
        if kind == "SPPF":
            parts = [self.cv1(x)]
            for _ in range(3):
                parts.append(self.m(parts[-1]))
            return self.cv2(torch.cat(parts, 1))
        if kind == "Concat":
            return torch.cat(x, self.d)
        if kind == "Classify":
            return self.linear(self.drop(self.pool(self.conv(x)).flatten(1))).softmax(1)
        if kind == "Detect":
            return decode(self, x)
        if kind in ("DetectionModel", "ClassificationModel"):
            outputs = []
            for mod in self.model:
                src = mod.f
                if isinstance(src, list):
                    x = [outputs[i] for i in src]
                elif src != -1:
                    x = outputs[src]
                x = mod(x)
                outputs.append(x)
            return x
        raise ValueError(kind)


class CheckpointReader(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("ultralytics.nn."):
            return type(name, (Layer,), {})
        return super().find_class(module, name)


def load_pinned(path, digest):
    # Only deserialize the exact two reviewed checkpoints, checking the bytes in memory.
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Unrecognized checkpoint. Use the standard backend for other models.")
    reader = SimpleNamespace(Unpickler=CheckpointReader, __name__="ptrdms_checkpoint")
    checkpoint = torch.load(BytesIO(data), map_location="cpu", weights_only=False,
                            pickle_module=reader)
    return checkpoint["model"].float().eval()


def decode(head, maps):
    """Decode distributional distances on the three feature grids in input pixels."""
    scales = []
    for i, feature in enumerate(maps):
        batch, _, h, w = feature.shape
        weights = head.cv2[i](feature).reshape(batch, 4, head.reg_max, h, w).softmax(2)
        bins = torch.arange(head.reg_max, dtype=weights.dtype).view(1, 1, -1, 1, 1)
        left, top, right, bottom = (weights * bins).sum(2).unbind(1)
        y, x = torch.meshgrid(torch.arange(h) + .5, torch.arange(w) + .5, indexing="ij")
        boxes = torch.stack((x-left, y-top, x+right, y+bottom), 1) * head.stride[i]
        score = head.cv3[i](feature).sigmoid()
        scales.append(torch.cat((boxes, score), 1).flatten(2).transpose(1, 2))
    return torch.cat(scales, 1)


class Predictor:
    def __init__(self, model):
        self.model = model
        self.names = model.names

    @torch.inference_mode()
    def predict(self, inputs, imgsz, verbose=False, conf=None):
        if conf is None:
            if imgsz != 224:
                raise ValueError("Expected classifier input size 224")
            rgb = Image.fromarray(inputs[:, :, ::-1])
            probs = self.model(self.model.transforms(rgb)[None])[0]
            return [SimpleNamespace(probs=SimpleNamespace(top1=probs.argmax(), top1conf=probs.max()))]
        if any(a.shape[0] != a.shape[1] for a in inputs) or imgsz % 32:
            raise ValueError("Replay expects square views and a multiple of 32")
        frames = np.stack([cv2.resize(a, (imgsz, imgsz)) for a in inputs])
        tensor = torch.from_numpy(frames[..., ::-1].copy()).permute(0, 3, 1, 2).float() / 255
        outputs = []
        for pred, frame in zip(self.model(tensor), inputs):
            pred = pred[pred[:, 4] > conf]
            keep = nms(pred[:, :4], pred[:, 4], 0.7)[:300]
            boxes = pred[keep, :4].clamp(0, imgsz) * (frame.shape[0] / imgsz)
            outputs.append(SimpleNamespace(boxes=[
                SimpleNamespace(xyxy=box[None], conf=pred[idx, 4:5])
                for idx, box in zip(keep, boxes)
            ]))
        return outputs


def build_replay(detector_path, classifier_path, confidence=.25):
    from ripeness_demo.detectors import TwoStageYoloDetector
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    obj = TwoStageYoloDetector.__new__(TwoStageYoloDetector)
    obj.detector = Predictor(load_pinned(detector_path, DETECTOR))
    obj.classifier = Predictor(load_pinned(classifier_path, CLASSIFIER))
    obj.confidence = confidence
    obj.brightness_gain = 1.25
    obj.detector_imgsz = 1280
    obj.classifier_imgsz = 224
    obj.name = "pinned_torch_cpu_replay"
    obj.taxonomy = "paper_four_stage"
    return obj
