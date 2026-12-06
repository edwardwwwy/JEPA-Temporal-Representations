"""Take one CPU optimizer step on eight real Reacher snippets, leaving the checkpoint untouched."""
import json

import numpy as np
import torch

if __package__:
    from .lewm_inference import HERE, load_model, preprocess_actions, preprocess_rgb
else:
    from lewm_inference import HERE, load_model, preprocess_actions, preprocess_rgb


def sigreg(embeddings):
    # Axes are time, independent trajectories, latent coordinates.
    time_by_batch = embeddings.transpose(0, 1)
    directions = torch.randn(time_by_batch.size(-1), 1024)
    directions /= directions.norm(dim=0)
    knots = torch.linspace(0, 3, 17)
    gaussian = torch.exp(-knots.square() / 2)
    weights = torch.full_like(knots, 2 * 3 / 16)
    weights[[0, -1]] *= .5
    phases = (time_by_batch @ directions).unsqueeze(-1) * knots
    error = (phases.cos().mean(1) - gaussian).square() + phases.sin().mean(1).square()
    return ((error @ (weights * gaussian)) * time_by_batch.size(1)).mean()


def grad_norm(module):
    return torch.stack([p.grad.detach().norm() for p in module.parameters() if p.grad is not None]).norm().item()


def one_update_check():
    """Train a fresh in-memory copy for exactly one step; return scalar diagnostics."""
    with np.load(HERE / "data/reacher_train8.npz", allow_pickle=False) as data:
        pixels = preprocess_rgb(data["rgb"])
        action = preprocess_actions(data["action"])
        episodes = data["episode_ids"].tolist()
        source_steps = data["frame_index"].tolist()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3072)
        model = load_model().train()
        optim = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=.001)
        batch = model.encode({"pixels": pixels, "action": action})
        z = batch["emb"]                                  # [8,4,192]
        predicted = model.predict(z[:, :3], batch["act_emb"])  # [8,3,192]
        mse = (predicted - z[:, 1:]).square().mean()
        reg = sigreg(z)
        loss = mse + .09 * reg
        optim.zero_grad(set_to_none=True)
        loss.backward()
        encoder_gradient = grad_norm(model.encoder)
        predictor_gradient = grad_norm(model.predictor)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.)
        # Check data gradients for both entire modules and actual change in two named tensors.
        vision_w = model.encoder.embeddings.patch_embeddings.projection.weight
        predictor_w = model.predictor.pos_embedding
        before = vision_w.detach().clone(), predictor_w.detach().clone()
        optim.step()
        vision_step = (vision_w.detach() - before[0]).norm().item()
        predictor_step = (predictor_w.detach() - before[1]).norm().item()
    if not all(np.isfinite(v) and v > 0 for v in (encoder_gradient, predictor_gradient, vision_step, predictor_step)):
        raise RuntimeError("Expected finite nonzero gradients and parameter updates in both modules.")
    return dict(mse=mse.item(), sigreg=reg.item(), sigreg_weight=.09, loss=loss.item(),
                encoder_grad_norm=encoder_gradient, predictor_grad_norm=predictor_gradient,
                encoder_step_norm=vision_step, predictor_step_norm=predictor_step, episode_ids=episodes,
                window_source_steps=source_steps, steps=1)


if __name__ == "__main__":
    print(json.dumps(one_update_check(), indent=2))
