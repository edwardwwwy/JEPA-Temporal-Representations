"""Predict one real future frame's embedding with the published Reacher LeWM."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import ViTConfig, ViTModel

if __package__:
    from .official_modules import load_official_modules
else:
    from official_modules import load_official_modules

HERE = Path(__file__).resolve().parent
MODEL_ID = "quentinll/lewm-reacher"
REVISION = "62adae4b71dc474ddf8f794c476ebfe737a743ca"
WEIGHT_SHA = "eb70b1fd5409f8f81875d62f5ee5a20dd220a3128a477de66b5760f475f0f469"


def load_clip(path=HERE / "data/reacher_clip.npz"):
    """Load episode 0. RGB is [33,H,W,3]; action[i] drives RGB[i] to RGB[i+1]."""
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def load_model(weights=None):
    """Return the checkpoint in CPU inference mode. A local weights path is optional."""
    if weights is None:
        weights = HERE.parent / "local_inputs/reacher/weights.pt"
        if not weights.is_file():
            from huggingface_hub import hf_hub_download
            weights = Path(hf_hub_download(MODEL_ID, "weights.pt", revision=REVISION))
    with Path(weights).open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != WEIGHT_SHA:
            raise ValueError("Expected the published Reacher checkpoint at the pinned revision.")
    return load_lewm_tiny(weights)


def load_lewm_tiny(weights):
    """Load the shared 3-slot architecture after the caller verifies its checkpoint."""
    wrapper, layers = load_official_modules()
    config = ViTConfig(image_size=224, patch_size=14, hidden_size=192, num_hidden_layers=12,
                       num_attention_heads=3, intermediate_size=768)
    model = wrapper.LeWM(
        encoder=ViTModel(config, add_pooling_layer=False, use_mask_token=False),
        projector=layers.MLP(192, 2048, 192, norm_fn=nn.BatchNorm1d),
        action_encoder=layers.Embedder(input_dim=10, emb_dim=192),
        predictor=layers.Predictor(num_frames=3, depth=6, heads=16, mlp_dim=2048,
                                   input_dim=192, hidden_dim=192, output_dim=192,
                                   dim_head=64, dropout=.1, emb_dropout=0.),
        pred_proj=layers.MLP(192, 2048, 192, norm_fn=nn.BatchNorm1d),
    )
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    if len(state) != 303:
        raise ValueError("Unexpected LeWM checkpoint inventory.")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    return model.eval()


def preprocess_rgb(rgb):
    """Map uint8 [batch,time,H,W,RGB] to normalized float [batch,time,RGB,H,W]."""
    x = torch.from_numpy(rgb).permute(0, 1, 4, 2, 3).float() / 255.
    mean = x.new_tensor([.485, .456, .406]).view(1, 1, 3, 1, 1)
    std = x.new_tensor([.229, .224, .225]).view(1, 1, 3, 1, 1)
    return (x - mean) / std


def preprocess_actions(action):
    """Standardize each motor; flatten each group of five chronological pairs to 10."""
    stats = json.loads((HERE / "data/action_normalization.json").read_text(encoding="utf-8"))
    standardized = ((action - np.asarray(stats["mean"])) / np.asarray(stats["std_ddof1"])).astype("float32")
    return torch.from_numpy(standardized.reshape(*action.shape[:-2], 10))


@torch.inference_mode()
def predict_next(model, clip, start=0):
    """Use three observed frames. Return their encodings, predicted/true future and MSE."""
    if not 0 <= start <= len(clip["rgb"]) - 4:
        raise ValueError("start must select three observed frames followed by a real target.")
    future = start + 3
    observed = preprocess_rgb(clip["rgb"][None, start:future])
    actions = preprocess_actions(clip["action"][None, start:future])
    context = model.encode({"pixels": observed, "action": actions})
    prediction = model.predict(context["emb"], context["act_emb"])[0, -1]
    target_pixels = preprocess_rgb(clip["rgb"][None, future:future + 1])
    target = model.encode({"pixels": target_pixels})["emb"][0, 0]
    return dict(context_z=context["emb"][0].numpy(), prediction=prediction.numpy(),
                target=target.numpy(), mse=(prediction - target).square().mean().item(),
                target_frame=future, target_source_step=int(clip["frame_index"][future]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    result = predict_next(load_model(args.weights), load_clip(), args.start)
    print("Target frame:", result["target_frame"], "; original control step:", result["target_source_step"])
    print("Prediction and real embedding shapes:", result["prediction"].shape, result["target"].shape)
    print(f"Next-embedding MSE: {result['mse']:.9f}")
