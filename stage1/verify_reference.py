"""Optional independent check against the authors' pinned training-repository modules."""
import copy
import hashlib
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
import torch
from torch import nn

if __package__:
    from .lewm_inference import load_clip, load_model, predict_next, preprocess_actions, preprocess_rgb
    from .lewm_training import sigreg
else:
    from lewm_inference import load_clip, load_model, predict_next, preprocess_actions, preprocess_rgb
    from lewm_training import sigreg


def author_module(folder, name, checksum):
    url = "https://raw.githubusercontent.com/lucas-maes/le-wm/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/"
    with urlopen(url + name, timeout=60) as response:
        source = response.read()
    if hashlib.sha256(source).hexdigest() != checksum:
        raise ValueError(f"Unexpected author source for {name}")
    path = Path(folder) / name
    path.write_bytes(source)
    spec = importlib.util.spec_from_file_location("stage1_author_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@torch.inference_mode()
def main():
    model, clip = load_model(), load_clip()
    with TemporaryDirectory() as folder:
        jepa = author_module(folder, "jepa.py", "41bad7fd21e0f14aea4c9c3d39a9c87037e787746d953ab62cdc0677e938ce96")
        layers = author_module(folder, "module.py", "0b258a9e8dc24c29fcb1e8c50a09ec78b8ea85aeb79e21dd8adf712396646620")
    author = jepa.JEPA(
        encoder=copy.deepcopy(model.encoder),
        projector=layers.MLP(192, 2048, 192, norm_fn=nn.BatchNorm1d),
        action_encoder=layers.Embedder(input_dim=10, emb_dim=192),
        predictor=layers.ARPredictor(num_frames=3, depth=6, heads=16, mlp_dim=2048, input_dim=192,
                                     hidden_dim=192, output_dim=192, dim_head=64, dropout=.1),
        pred_proj=layers.MLP(192, 2048, 192, norm_fn=nn.BatchNorm1d),
    ).eval()
    author.load_state_dict(model.state_dict(), strict=True)
    encoded = author.encode(dict(pixels=preprocess_rgb(clip["rgb"][None]),
                                 action=preprocess_actions(clip["action"][None])))
    z, actions = encoded["emb"][0], encoded["act_emb"][0]
    predictions, targets = [], []
    for t in range(len(z) - 3):
        prediction = author.predict(z[None, t:t+3], actions[None, t:t+3])[0, -1]
        result = predict_next(model, clip, t)
        predictions.append(np.max(np.abs(result["prediction"] - prediction.numpy())))
        targets.append(np.max(np.abs(result["target"] - z[t+3].numpy())))
    if max(predictions + targets) > 5e-5:
        raise AssertionError("Published wrappers disagree on the same checkpoint and frames.")
    # Same minibatch and random directions in both evaluations of the training statistic.
    torch.manual_seed(17)
    test_z = torch.randn(8, 4, 192)
    torch.manual_seed(19)
    expected = layers.SIGReg()(test_z.transpose(0, 1))
    torch.manual_seed(19)
    torch.testing.assert_close(sigreg(test_z), expected, rtol=1e-6, atol=1e-7)
    print(f"30 fixed-format next-frame predictions, max absolute difference {max(predictions):.9g}")
    print(f"30 real targets, max absolute difference {max(targets):.9g}")
    print("SIGReg matches the authors' implementation for identical projections.")


if __name__ == "__main__":
    main()
