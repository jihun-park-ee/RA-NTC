"""Pretrain the base NTC and run the full-likelihood optimization in Algorithm 1."""
import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from ra_ntc.data import load_csi, segments
from training.gmm import ResidualGMM, fit_em, load_dictionary, save_dictionary
from training.ntc import BaseNTC
from training.validation import validation_rd


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--validation", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--components", type=int, choices=(64, 128), default=128)
    p.add_argument("--pretrained", type=Path, help="Pretrained lambda=2 NTC, skips both pretraining stages")
    p.add_argument("--dictionary", type=Path, help="Initial GMM fitted to this pretrained NTC")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--bootstrap-epochs", type=int, default=500)
    p.add_argument("--pretrain-epochs", type=int, default=500)
    p.add_argument("--joint-epochs", type=int, default=600)
    p.add_argument("--batch-size", type=int, default=50)
    p.add_argument("--validation-count", type=int, default=1000)
    p.add_argument("--refit-every", type=int, default=10)
    p.add_argument("--anchor-every", type=int, default=50)
    p.add_argument("--em-iters", type=int, default=15)
    p.add_argument("--em-chunk", type=int, default=2048)
    p.add_argument("--seed", type=int, default=1024)
    args = p.parse_args(argv)
    if args.train.resolve() == args.validation.resolve():
        p.error("Training and validation require separate splits")
    if args.dictionary and not args.pretrained:
        p.error("--dictionary requires its matching --pretrained checkpoint")
    if min(args.batch_size, args.validation_count, args.refit_every,
           args.anchor_every, args.em_iters, args.em_chunk) < 1 or args.joint_epochs < 0:
        p.error("Invalid epoch or batch counts")
    if not args.pretrained and min(args.bootstrap_epochs, args.pretrain_epochs) < 1:
        p.error("Train both stages or supply --pretrained")
    if args.out.exists() and any(args.out.iterdir()):
        p.error("Use an empty output directory to avoid mixing runs")
    return args


def log(out, **row):
    line = json.dumps(row, allow_nan=False)
    print(line, flush=True)
    with (out / "history.jsonl").open("a", encoding="utf-8") as fp:
        fp.write(line + "\n")


def batches(x, args, shuffle=False):
    indices = torch.randperm(len(x)) if shuffle else torch.arange(len(x))
    for ids in indices.split(args.batch_size):
        yield x[ids].to(args.device)


def optimizers(ntc, lr):
    q = ntc.entropy_bottleneck.quantiles
    main = torch.optim.Adam([p for p in ntc.parameters() if p is not q], lr=lr)
    return main, torch.optim.Adam([q], lr=10 * lr)


def train_epoch(ntc, data, args, optim, *, weight=None, mixture=None, gmm_opt=None, epoch):
    ntc.train()
    main, aux = optim
    total = torch.zeros((), device=args.device)
    steps = math.ceil(len(data) / args.batch_size)
    for i, x in enumerate(batches(data, args, shuffle=True), 1):
        main.zero_grad(set_to_none=True)
        aux.zero_grad(set_to_none=True)
        if gmm_opt is not None:
            gmm_opt.zero_grad(set_to_none=True)
        recon, rate = ntc(x)
        error = x - recon
        if mixture is None:
            loss = error.square().flatten(1).sum(1).mean() + weight * rate
        else:
            loss = rate + mixture(segments(error))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ntc.parameters(), 0.5, error_if_nonfinite=True)
        main.step()
        if mixture is not None:
            torch.nn.utils.clip_grad_norm_(mixture.parameters(), 1.0, error_if_nonfinite=True)
            gmm_opt.step()
            with torch.no_grad():
                mixture.logits.clamp_(-30, 30)
                mixture.raw.clamp_(-10, 10)
                if ((epoch - 1) * steps + i) % args.anchor_every == 0:
                    mixture.refresh()
        aux.zero_grad(set_to_none=True)
        ntc.auxiliary_loss().backward()
        aux.step()
        total += len(x) * loss.detach()
    return total.item() / len(data)


@torch.no_grad()
def evaluate_base(ntc, validation, args, weight):
    ntc.eval()
    total = 0.0
    for x in batches(validation, args):
        recon, rate = ntc(x)
        total += ((recon - x).square().sum() + len(x) * weight * rate).item()
    return total / len(validation)


def save_ntc(path, ntc, epoch):
    state = {k: v.detach().cpu() for k, v in ntc.state_dict().items()}
    torch.save({"model": state, "epoch": epoch}, path)


def load_ntc(path, ntc):
    state = torch.load(path, map_location="cpu", weights_only=True)
    ntc.load_state_dict(state.get("model", state), strict=True)


def pretrain(ntc, train, valid, args, stage, weight, epochs, directory):
    path = directory / (stage + ".pt")
    optim = optimizers(ntc, 1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optim[0], patience=5, factor=0.5, min_lr=1e-7
    )
    best = evaluate_base(ntc, valid, args, weight)
    save_ntc(path, ntc, 0)
    for epoch in range(1, epochs + 1):
        loss = train_epoch(ntc, train, args, optim, weight=weight, epoch=epoch)
        if epoch % 5 and epoch != epochs:
            continue
        score = evaluate_base(ntc, valid, args, weight)
        log(args.out, stage=stage, epoch=epoch, loss=loss, validation=score)
        scheduler.step(score)
        if score < best:
            best = score
            save_ntc(path, ntc, epoch)
    load_ntc(path, ntc)


@torch.no_grad()
def refit(ntc, train, args):
    ntc.eval()
    residual = torch.empty(len(train), 16, 128)
    offset = 0
    for x in batches(train, args):
        residual[offset:offset + len(x)].copy_(segments(x - ntc(x)[0]))
        offset += len(x)
    return fit_em(residual.flatten(0, 1), args.components, args.device, args.em_iters,
                  args.em_chunk, args.seed)


def main(argv=None):
    args = arguments(argv)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    train = torch.from_numpy(load_csi(args.train))
    valid = torch.from_numpy(load_csi(args.validation, limit=args.validation_count))
    if not len(train) or not len(valid) or 16 * len(train) < args.components:
        raise ValueError("Need nonempty splits and at least K training segments")
    args.out.mkdir(parents=True, exist_ok=True)
    ntc = BaseNTC().to(args.device)
    if args.pretrained:
        load_ntc(args.pretrained, ntc)
    else:
        # Reload the best high-rate state before discarding its temporary file.
        with TemporaryDirectory(dir=args.out) as tmp:
            pretrain(ntc, train, valid, args, "bootstrap", 1e-3, args.bootstrap_epochs, Path(tmp))
        pretrain(ntc, train, valid, args, "pretrained", 2.0, args.pretrain_epochs, args.out)
    initial = load_dictionary(args.dictionary, args.device) if args.dictionary else refit(ntc, train, args)
    if initial[1].shape != (args.components, 128, 128):
        raise ValueError("The supplied dictionary must match K and M=128")
    mixture = ResidualGMM(*initial)
    optim = optimizers(ntc, 1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optim[0], patience=5, threshold=0.03, threshold_mode="abs",
        factor=0.5, cooldown=1, min_lr=1e-7,
    )
    best = math.inf
    targets = None
    gmm_opt = None
    for epoch in range(args.joint_epochs + 1):
        if epoch:
            loss = train_epoch(ntc, train, args, optim, mixture=mixture, gmm_opt=gmm_opt, epoch=epoch)
            log(args.out, stage="joint", epoch=epoch, loss=loss, lr=optim[0].param_groups[0]["lr"])
            if epoch % args.refit_every and epoch != args.joint_epochs:
                continue
            # Refit from the current base residuals. Discard stale GMM moments.
            initial = refit(ntc, train, args) if not epoch % args.refit_every else mixture.dictionary()
            mixture = ResidualGMM(*initial)
        score, curve, targets = validation_rd(ntc.eval(), batches(valid, args), initial, targets)
        if score is not None and not math.isfinite(score):
            raise FloatingPointError("Invalid validation score")
        improved = score is not None and score < best
        log(args.out, stage="selection", epoch=epoch, validation_db=score,
            curve=curve, selected=improved, target_rates=targets.tolist())
        if improved:
            save_ntc(args.out / "base.pt", ntc, epoch)
            save_dictionary(args.out / "dictionary.npz", initial)
            best = score
        if score is not None:
            scheduler.step(score)
        gmm_opt = torch.optim.Adam(mixture.parameters(), lr=0.1 * optim[0].param_groups[0]["lr"])


if __name__ == "__main__":
    main()

