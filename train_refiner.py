"""Train the two conditional branches, then fine-tune on the selected cost."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from ra_ntc.refiner import WaterRefiner, gaussian_scores, project


DEN = 64 * math.log(2.0)  # 128 real coefficient positions per segment


def read_split(path):
    with np.load(path, allow_pickle=False) as data:
        h, r = (torch.from_numpy(np.ascontiguousarray(data[key], dtype=np.float32)) for key in ("h", "r"))
    if h.ndim != 3 or not len(h) or h.shape != r.shape or h.shape[1:] != (16, 128):
        raise ValueError("Expected h and r with shape [N,16,128].")
    if not torch.isfinite(h).all() or not torch.isfinite(r).all():
        raise ValueError("Non-finite training inputs.")
    return h, r


def read_dictionary(path, device):
    with np.load(path, allow_pickle=False) as data:
        def get(key, alias, dtype):
            return torch.tensor(data[key] if key in data else data[alias], device=device, dtype=dtype)
        basis = get("component_bases", "basis", torch.float32)
        eigen = get("component_eigenvalues", "eigen", torch.float64)
        pi = get("component_priors", "pi", torch.float64)
    if basis.shape != (len(pi), 128, 128) or len(pi) < 4:
        raise ValueError("Expected [K,128,128] bases with K >= 4.")
    if not torch.allclose(basis.transpose(1, 2) @ basis, torch.eye(128, device=device), atol=2e-5):
        raise ValueError("Bases must be orthogonal.")
    return basis, eigen, pi


@torch.no_grad()
def prepare(split, net, basis, eigen, levels, stage, batch):
    """Cache targets for (25) or (26). Full selection is recomputed in (27)."""
    h, r = split
    if stage == "joint":
        return h, r, None
    width = len(eigen) if stage == "pi" else 128
    targets = torch.empty(len(levels), len(h), 16, width)
    labels = torch.empty(len(levels), len(h), 16, dtype=torch.long) if stage == "nu" else None
    for start in range(0, len(h), batch):
        sl = slice(start, start + batch)
        n = len(h[sl])
        power = project(r[sl].to(basis.device), basis).square()
        scores = gaussian_scores(power, eigen, levels)
        if stage == "pi":
            targets[:, sl] = (scores - scores.amax(-1, keepdim=True)).reshape(len(levels), n, 16, width)
        else:
            log_mu = levels.log().float()[:, None].expand(-1, n).reshape(-1, 1)
            _, lp = net.context(h[sl].to(basis.device).repeat(len(levels), 1, 1), log_mu)
            ids = (scores + lp.reshape_as(scores)).argmax(-1)
            labels[:, sl] = ids.view(len(levels), n, 16)
            rows = torch.arange(n * 16, device=basis.device)
            targets[:, sl] = power[rows, ids].view(len(levels), n, 16, 128)
    return h, targets, labels


def joint_loss(net, h, residual, basis, eigen, mu):
    """Eq. (27). Use gradients of the winning cost within each new shortlist."""
    b, k = len(h), len(eigen)
    log_mu = mu.log().expand(b, 1)
    features, lp = net.context(h, log_mu)
    lp = lp.reshape(-1, k)
    power = project(residual, basis).square()
    u = eigen.float().clamp_min(mu)
    energy = torch.bmm(power.transpose(0, 1), u.reciprocal().unsqueeze(-1)).squeeze(-1).T
    scores = -0.5 * (u.log() - mu.log()).sum(-1) - 0.5 * energy
    ids = (scores + lp.detach()).topk(4, dim=-1).indices.T.contiguous()
    rows = torch.arange(b * 16, device=h.device)
    lv = net.logvar(features.repeat(4, 1, 1), ids.view(-1, 16), log_mu.repeat(4, 1))
    log_u = lv.view(4, -1, 128).clamp_min(mu.log())
    coeff = 0.5 * (log_u - mu.log() + power[rows, ids] * (-log_u).exp()).sum(-1)
    return (coeff - lp[rows, ids]).min(dim=0).values.mean() / DEN


def fit_stage(args, net, book, levels, splits, stage, epochs):
    basis, eigen, _ = book
    device = basis.device
    joint = stage == "joint"
    batch = args.joint_batch if joint else args.batch
    lr = 3e-5 if joint else 1e-4
    net.train_stage(stage)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr, fused=device.type == "cuda")
    train, val = [prepare(split, net, basis, eigen, levels, stage, batch) for split in splits]
    log_levels = levels.log().float()
    n = len(train[0])
    nv = min(3000, len(val[0])) if joint else len(val[0])
    destination = args.out / {"pi": "prior.pt", "nu": "variance.pt", "joint": "refiner.pt"}[stage]

    def loss(dataset, idx, slot):
        base, targets, labels = dataset
        h = base[idx].to(device)
        if joint:
            return joint_loss(net, h, targets[idx].to(device), basis, eigen, levels[slot].float())
        log_mu = log_levels[slot].reshape(-1, 1).expand(len(h), 1)
        f, lp = net.context(h, log_mu)
        target = targets[slot, idx].to(device)
        if stage == "pi":
            # The subtracted peak is constant with respect to the network.
            return -torch.logsumexp(lp + target, dim=-1).mean() / DEN
        lv = net.logvar(f, labels[slot, idx].to(device), log_mu)
        log_u = torch.maximum(lv, log_mu[:, :, None])
        return (log_u - log_mu[:, :, None] + target * (-log_u).exp()).mean() / math.log(2)

    @torch.no_grad()
    def validate():
        net.eval()
        total = torch.zeros(len(levels), dtype=torch.float64, device=device)
        for start in range(0, nv, batch):
            end = min(start + batch, nv)
            for j in range(len(levels)):
                total[j] += loss(val, slice(start, end), j).double() * (end - start)
        return (total / nv).tolist()

    best, best_epoch = math.inf, -1
    for epoch in range(epochs + 1):
        if epoch:
            net.train()
            rng = torch.Generator(device=device).manual_seed(args.seed + epoch)
            order = torch.randperm(n, device=device, generator=rng).cpu()
            draws = math.ceil(n / batch) if joint else n
            slots = (torch.randperm(draws, device=device, generator=rng) % len(levels)).cpu()
            for j, idx in enumerate(order.split(batch)):
                slot = int(slots[j]) if joint else slots[j * batch:j * batch + len(idx)]
                opt.zero_grad(set_to_none=True)
                value = loss(train, idx, slot)
                value.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                opt.step()
        if joint and epoch not in (1, epochs) and epoch % 2:
            continue
        costs = validate()
        avg = sum(costs) / len(costs)
        if not math.isfinite(avg):
            raise FloatingPointError("Non-finite validation loss.")
        if avg < best:
            best, best_epoch = avg, epoch
            state = {key: t.cpu() for key, t in net.state_dict().items()
                     if stage != "pi" or not key.startswith("nu_")}
            torch.save(dict(format="water_film_v1", stage="nu" if joint else stage,
                            phase=stage, epoch=epoch, val=avg, levels=costs, theta=levels.tolist(),
                            seed=args.seed, batch=batch, lr=lr, model=state), destination)
        row = dict(stage=stage, epoch=epoch, validation=avg, best_epoch=best_epoch)
        with (args.out / "training.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
        print(f"{stage} epoch {epoch} validation={avg:.8f} best={best_epoch}", flush=True)
    checkpoint = torch.load(destination, map_location="cpu", weights_only=True)
    net.load_state_dict(checkpoint["model"], strict=stage != "pi")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--val", "--validation", type=Path, required=True)
    p.add_argument("--dictionary", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--mu", type=float, nargs=5, help="Five calibrated training levels")
    group.add_argument("--levels", type=Path, help="Training metadata from prepare_refiner.py")
    p.add_argument("--epochs", type=int, nargs=3, default=[100, 100, 16], metavar=("PRIOR", "VAR", "JOINT"))
    p.add_argument("--batch", "--batch-size", type=int, default=50)
    p.add_argument("--joint-batch", type=int, default=100)
    p.add_argument("--seed", type=int, default=20260911)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)
    if min(*args.epochs, args.batch, args.joint_batch) < 1:
        p.error("Epoch and batch sizes must be positive.")
    if args.train.resolve() == args.val.resolve():
        p.error("Supply separate training and validation inputs.")
    if args.levels:
        info = json.loads(args.levels.read_text(encoding="utf-8"))
        if info["dictionary_sha256"] != hashlib.sha256(args.dictionary.read_bytes()).hexdigest():
            p.error("The dictionary differs from the one used during preparation.")
        args.mu = info["mu"]
    if len(args.mu) != 5 or not all(math.isfinite(v) and v > 0 for v in args.mu):
        p.error("All five water levels must be finite and positive.")
    if any((args.out / f).exists() for f in ("training.jsonl", "prior.pt", "variance.pt", "refiner.pt")):
        p.error("Select a fresh output directory.")
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    levels = torch.tensor(args.mu, device=args.device, dtype=torch.float64)
    book = read_dictionary(args.dictionary, args.device)
    net = WaterRefiner(book[2], book[1]).to(args.device)
    splits = (read_split(args.train), read_split(args.val))
    args.out.mkdir(parents=True, exist_ok=True)
    for stage, epochs in zip(("pi", "nu", "joint"), args.epochs):
        fit_stage(args, net, book, levels, splits, stage, epochs)


if __name__ == "__main__":
    main()
