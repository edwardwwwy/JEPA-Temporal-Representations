"""Fine-tune the official Reacher encoder's last feed-forward block from cached RGB features.

Only four tensors change. The 16D PCA basis, published action encoder, predictor,
projectors, and every other visual parameter stay frozen. Training uses pixels
(upstream of the cached residual) and controls; no physical labels enter the loss.
"""
import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from stage1.lewm_inference import load_model, preprocess_actions
from .reacher_capacity import DATA, pca


HERE = Path(__file__).resolve().parent
RESIDUALS = HERE / "data/reacher_last_block.npz"
WEIGHTS = HERE / "results/reacher_adapt_weights.npz"
SEEDS = (17, 31, 47)
HISTORIES = (1, 3)
STEPS, BATCH = 200, 32
DIRECTIONS = 1024
LOSS_FIELDS = ("prediction", "sigreg", "total", "grad_norm_before_clip")
PARAM_NAMES = ("intermediate.dense.weight", "intermediate.dense.bias",
               "output.dense.weight", "output.dense.bias")


def trainable(model):
    block = model.encoder.encoder.layer[-1]
    return {name: block.get_parameter(name) for name in PARAM_NAMES}


def tail_z(model, residual):
    """Finish the official final ViT block at its CLS token and apply the official projector."""
    block = model.encoder.encoder.layer[-1]
    hidden = block.intermediate(block.layernorm_after(residual))
    cls = model.encoder.layernorm(block.output(hidden, residual))
    # The official projector uses BatchNorm1d, so combine all leading frame axes.
    return model.projector(cls.reshape(-1, 192)).reshape_as(residual)


def encode_tail(model, residual, basis, mean):
    return (tail_z(model, residual)-mean) @ basis


def predict_tail(model, y_past, embedded_actions, history, basis, mean):
    """Prediction from 3 action slots and 1 or 3 distinct observations in the PCA coordinates."""
    if history == 1:
        y_past = y_past[:, -1:].expand(-1, 3, -1)
    elif history != 3:
        raise ValueError("The adaptation protocol uses one or three distinct observations.")
    lifted = y_past @ basis.T + mean
    return (model.predict(lifted, embedded_actions)[:, -1]-mean) @ basis


@torch.inference_mode()
def encode_array(model, residual_np, basis, mean):
    """Run saved (or initial) weights on arrays [...,192], returning raw 16D codes."""
    flat = torch.as_tensor(residual_np, dtype=torch.float32).reshape(-1, 192)
    pieces = [encode_tail(model, x.to(basis.device), basis, mean).cpu().numpy() for x in flat.split(256)]
    return np.concatenate(pieces).reshape(*residual_np.shape[:-1], 16)


@torch.inference_mode()
def predict_array(model, codes, actions, history, basis, mean):
    """Score t+1 for t=2..39; actions are raw five-step blocks for all 3 input slots."""
    n, frames, d = codes.shape
    if (frames, d) != (41, 16) or actions.shape != (n,40,5,2):
        raise ValueError("Expected 41 aligned 16D observations and 40 raw 5-step action blocks.")
    x = torch.as_tensor(codes, dtype=torch.float32)
    a = preprocess_actions(actions)
    xs = torch.stack([x[:, i:i+38] for i in range(3)], dim=2).reshape(-1, 3, 16)
    acts = torch.stack([a[:, i:i+38] for i in range(3)], dim=2).reshape(-1, 3, 10)
    preds = []
    for obs, control in zip(xs.split(64), acts.split(64), strict=True):
        emb_a = model.action_encoder(control.to(basis.device))
        preds.append(predict_tail(model,obs.to(basis.device),emb_a,history,basis,mean).cpu().numpy())
    return np.concatenate(preds).reshape(n,38,16)


def load_tail(archive, history, seed, device="cpu"):
    """Load the common initial (history=0) or fine-tuned model from an open NPZ file."""
    model = load_model().eval().requires_grad_(False)
    prefix = "initial" if history == 0 else f"h{history}_s{seed}"
    with torch.no_grad():
        for name, param in trainable(model).items():
            param.copy_(torch.from_numpy(archive[f"{prefix}_{name}"]))
    basis = torch.as_tensor(archive["basis"], device=device)
    mean = torch.as_tensor(archive["mean"], device=device)
    return model.to(device), basis, mean


def batch_plan(seed):
    """Sample distinct training trajectories in each minibatch, then their four-frame starts."""
    rng = np.random.default_rng(seed)
    episodes, starts = [], []
    for _ in range(STEPS):
        episodes.append(rng.choice(64, size=BATCH, replace=False))
        starts.append(rng.integers(38, size=BATCH))
    return np.stack(episodes), np.stack(starts)


def sigreg_with_directions(y, directions):
    """Official statistic, with explicit directions held identical across histories."""
    knots = torch.linspace(0, 3, 17, device=y.device)
    gaussian = torch.exp(-knots.square()/2)
    weights = torch.full_like(knots, 2*3/16)
    weights[[0,-1]] *= .5
    directions = directions / directions.norm(dim=0)
    phases = (y.transpose(0,1) @ directions).unsqueeze(-1) * knots
    error = (phases.cos().mean(1)-gaussian).square() + phases.sin().mean(1).square()
    return ((error @ (weights*gaussian))*len(y)).mean()


def train_condition(model, fit_residual, fit_actions, basis, mean, history, seed):
    """One arm. Only fitting trajectories' cached visual residuals and motor commands are passed in."""
    params = list(trainable(model).values())
    for param in params:
        param.requires_grad_(True)
    optimizer = torch.optim.AdamW(params, lr=5e-5, weight_decay=.001)
    ep, starts = batch_plan(seed)
    device = basis.device
    ep = torch.as_tensor(ep, device=device)
    starts = torch.as_tensor(starts, device=device)
    direction_rng = torch.Generator(device="cpu").manual_seed(seed+10000)
    # Independent CPU generator gives both arms identical directions, also across devices.
    direction_hash = hashlib.sha256()
    with torch.no_grad():
        actions = model.action_encoder(fit_actions)
    offsets = torch.arange(4, device=device)
    records = []
    for it in range(STEPS):
        times = starts[it,:,None] + offsets
        batch_ep = ep[it,:,None]
        y = encode_tail(model, fit_residual[batch_ep,times], basis, mean)
        estimate = predict_tail(model,y[:,:3],actions[batch_ep,times[:,:3]],history,basis,mean)
        mismatch = (estimate-y[:,3]).square().mean()
        directions = torch.randn(16, DIRECTIONS, generator=direction_rng)
        direction_hash.update(directions.numpy().tobytes())
        reg = sigreg_with_directions(y, directions.to(device))
        loss = mismatch + .09 * reg
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.,error_if_nonfinite=True)
        optimizer.step()
        if it in (0,STEPS-1):
            records.append(torch.stack([mismatch,reg,loss,norm]).detach().cpu().numpy())
    diagnostics = np.stack(records)
    if not np.isfinite(diagnostics).all():
        raise FloatingPointError("Non-finite training diagnostic.")
    return diagnostics, direction_hash.hexdigest()


def run(device, output=WEIGHTS, residual_path=RESIDUALS, data_path=DATA):
    torch.set_float32_matmul_precision("highest")
    with np.load(residual_path,allow_pickle=False) as raw, np.load(data_path,allow_pickle=False) as data:
        np.testing.assert_array_equal(raw["episode_id"],data["episode_id"])
        np.testing.assert_array_equal(raw["frame_step"],data["frame_step"])
        fit = (raw["episode_id"] >= 41) & (raw["episode_id"] <= 104)
        np.testing.assert_array_equal(raw["episode_id"][fit],np.arange(41,105))
        fit_residual = torch.as_tensor(raw["residual"][fit],dtype=torch.float32,device=device)
        fit_actions = preprocess_actions(data["action"][fit]).to(device)
        z_fit = data["z"][fit]
    mu, axes, _ = pca(z_fit)
    basis = torch.tensor(axes[:,:16].copy(),dtype=torch.float32,device=device)
    mean = torch.tensor(mu,dtype=torch.float32,device=device)
    model = load_model().eval().requires_grad_(False).to(device)
    with torch.no_grad():
        actual = tail_z(model, fit_residual).cpu().numpy()
    difference = float(np.max(np.abs(actual-z_fit)))
    np.testing.assert_allclose(actual,z_fit,rtol=3e-5,atol=5e-5)
    archive = dict(basis=basis.cpu().numpy(), mean=mean.cpu().numpy(), seed=SEEDS,
                   histories=HISTORIES, train_ids=np.arange(41,105), steps=STEPS,
                   batch_size=BATCH, diagnostic_names=LOSS_FIELDS, tensor_names=PARAM_NAMES,
                   initial_forward_max_abs_error=difference)
    for name,param in trainable(model).items():
        archive[f"initial_{name}"] = param.detach().cpu().numpy().copy()
    for seed in SEEDS:
        ep,starts = batch_plan(seed)
        archive[f"s{seed}_batch_sha256"] = hashlib.sha256(np.stack([ep,starts]).tobytes()).hexdigest()
        for history in HISTORIES:
            with torch.no_grad():
                for name,param in trainable(model).items():
                    param.copy_(torch.from_numpy(archive[f"initial_{name}"]))
            stats, directions_digest = train_condition(model,fit_residual,fit_actions,basis,mean,history,seed)
            prefix = f"h{history}_s{seed}"
            archive[f"{prefix}_diagnostics"] = stats
            if history==3 and archive[f"s{seed}_directions_sha256"] != directions_digest:
                raise AssertionError("Direction schedules did not match.")
            archive[f"s{seed}_directions_sha256"] = directions_digest
            updates = []
            for name,param in trainable(model).items():
                value = param.detach().cpu().numpy().copy()
                archive[f"{prefix}_{name}"] = value
                updates.append(float(np.linalg.norm(value - archive[f"initial_{name}"])))
            if min(updates)<=0 or not np.isfinite(updates).all():
                raise AssertionError("Expected finite changes in each of the four trainable tensors.")
            archive[f"{prefix}_update_norms"] = updates
            print(f"Trained H={history}, seed={seed}, final minibatch loss={stats[-1,2]:.6f}",flush=True)
    path = Path(output)
    path.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        stage = Path(directory)/path.name
        np.savez_compressed(stage,**archive)
        stage.replace(path)
    return path


def verify_rgb_gradient(archive, residual_path=RESIDUALS, data_path=DATA):
    """Compare real-RGB and cached forward/backward passes after one saved adaptation.

    The sample is an archived four-frame original RGB window. It was excluded
    from fitting. It is used only to verify arithmetic, without updating any weights.
    """
    from stage1.lewm_inference import preprocess_rgb
    from stage1.lewm_training import sigreg
    with np.load(HERE/"data/reacher_example.npz") as clip, np.load(residual_path) as cache, np.load(data_path) as data:
        rgb = clip["rgb"][None]
        episode = int(clip["episode_id"])
        source = np.flatnonzero(cache["episode_id"] == episode).item()
        np.testing.assert_array_equal(cache["episode_id"], data["episode_id"])
        source_steps = clip["frame_step"].copy()
        times = np.searchsorted(cache["frame_step"],source_steps)
        np.testing.assert_array_equal(cache["frame_step"][times],clip["frame_step"])
        np.testing.assert_array_equal(np.diff(times),np.ones(3))
        residual = torch.from_numpy(cache["residual"][source,times][None])
        controls = preprocess_actions(data["action"][source,times[:3]][None])
    model,basis,mean = load_tail(archive,3,SEEDS[0])
    for param in trainable(model).values():
        param.requires_grad_(True)
    # Full model uses every 224px RGB frame, the published image encoder and its projector.
    with torch.random.fork_rng(devices=[]):
        direct = model.encode({"pixels":preprocess_rgb(rgb),"action":controls})
        y_full = (direct["emb"]-mean) @ basis
        x = y_full[:,:3] @ basis.T + mean
        p_full = (model.predict(x,direct["act_emb"])[:,-1]-mean) @ basis
        torch.manual_seed(2026)
        full_loss = (p_full-y_full[:,3]).square().mean() + .09*sigreg(y_full)
        full_loss.backward()
    gradients = [param.grad.detach().clone() for param in trainable(model).values()]
    model.zero_grad(set_to_none=True)
    y_cache = encode_tail(model,residual,basis,mean)
    p_cache = predict_tail(model,y_cache[:,:3],model.action_encoder(controls),3,basis,mean)
    directions = torch.randn(16,DIRECTIONS,generator=torch.Generator().manual_seed(2026))
    cached_loss = (p_cache-y_cache[:,3]).square().mean() + .09*sigreg_with_directions(y_cache,directions)
    cached_loss.backward()
    torch.testing.assert_close(y_full,y_cache,atol=5e-5,rtol=3e-5)
    torch.testing.assert_close(p_full,p_cache,atol=5e-5,rtol=3e-5)
    differences = []
    for grad, param in zip(gradients,trainable(model).values(),strict=True):
        differences.append(float((grad-param.grad).norm()/grad.norm()))
    if not np.isfinite(differences).all() or max(differences) > 5e-4:
        raise AssertionError(f"RGB and cached parameter gradients differ: {differences}")
    return dict(episode=episode, source_steps=source_steps.tolist(),
                code_max_abs=float((y_full-y_cache).abs().max().detach()),
                predicted_code_max_abs=float((p_full-p_cache).abs().max().detach()),
                loss_abs=float((full_loss-cached_loss).abs().detach()),
                gradient_relative_l2=differences)



if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", choices=("cpu","cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    cli.add_argument("--output",type=Path,default=WEIGHTS)
    cli.add_argument("--residuals",type=Path,default=RESIDUALS)
    cli.add_argument("--data",type=Path,default=DATA)
    cli.add_argument("--verify-rgb",action="store_true",help="Verify real RGB gradients using saved weights in --output.")
    args = cli.parse_args()
    if args.verify_rgb:
        with np.load(args.output) as packet:
            print(verify_rgb_gradient(packet,args.residuals,args.data))
    else:
        print(run(args.device,args.output,args.residuals,args.data))
