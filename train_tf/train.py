"""Train the K-branch histogram transformer on fixed pretraining chunks (README §5).

    ../sim/.venv/bin/python train.py --name pilot_w11 --chunks 1
    ../sim/.venv/bin/python train.py --name timing --chunks 1 --max-steps 40   # timing only
    # the large job (README §5.17): see run_large.sh

Loss: joint empirical cross-entropy (3), averaged over the m query rows of each task
(README §5.14: m = 64; each query attends to the n context rows only). AdamW (weight decay 1e-3),
gradient clipping 1.0, linear warm-up then cosine decay over all steps (Ching's schedule,
fitted to our budget) to 0, or to --lr-floor x lr. Every --eval-every steps: metrics on the first --eval-sub
validation tasks (for the curves). After every epoch, and every --ckpt-every steps if set:
metrics on the full validation set and a checkpoint; the checkpoint with the lowest full
validation KL(p0 || p_hat) is kept as best.pt (README §5.10, §5.17).

Data: the chunks are memory-mapped from disk (torch.load(mmap=True)) and each batch of
--batch tasks is read when needed, so memory does not grow with the number of tasks.

Outputs in runs/<name>/: train_log.csv, eval_log.csv, config.json, last.pt, best.pt,
epochNN.pt (every epoch), stepNNNNNN.pt (every --ckpt-every steps).
--resume continues an interrupted run from runs/<name>/last.pt (same arguments).
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch

from model import HistTransformer

HERE = Path(__file__).resolve().parent


class ChunkStore:
    """The training chunks, memory-mapped; batch(idx) reads tasks idx (global numbering)."""

    def __init__(self, chunks, device):
        self.S, self.Y, ns, sizes = [], [], set(), []
        for j in chunks:
            d = torch.load(HERE / "data" / f"train_chunk{j:02d}.pt", mmap=True)
            self.S.append(d["S"]), self.Y.append(d["Y"]), ns.add(d["meta"]["n"])
            sizes.append(len(d["S"]))
        assert len(ns) == 1, ns
        widths = {s.shape[1] for s in self.S}
        assert len(widths) == 1, f"chunks have different row counts: {widths}"
        self.n = ns.pop()
        self.width = widths.pop()
        self.starts = torch.tensor([0] + sizes).cumsum(0)               # chunk c holds [starts[c], starts[c+1])
        self.T = int(self.starts[-1])
        self.device = device

    def batch(self, idx):
        c = torch.searchsorted(self.starts, idx, right=True) - 1
        r = idx - self.starts[c]
        S = torch.stack([self.S[ci][ri] for ci, ri in zip(c.tolist(), r.tolist())])
        Y = torch.stack([self.Y[ci][ri] for ci, ri in zip(c.tolist(), r.tolist())])
        return S.to(self.device), Y.to(self.device)


@torch.no_grad()
def evaluate(model, val, idx, batch=32):
    """Metrics at the validation queries, against the exact 20-bin targets. A model with
    K < 20 bins (K dividing 20) has each probability split evenly over its 20 // K fine bins
    (the same piecewise-constant density), so every K is scored on the same scale and its
    coarser binning counts against it. 'ce' is the one-sample cross-entropy at the model's
    own K (comparable with its training loss)."""
    model.eval()
    K = model.K
    dev = next(model.parameters()).device
    P = []
    for a in range(0, len(idx), batch):
        i = idx[a:a + batch]
        P.append(model(val["S"][i].to(dev), val["Y"][i].to(dev)).cpu().double())
    model.train()
    pK = torch.cat(P)
    r = 20 // K
    p = pK.repeat_interleave(r, dim=1) / r                     # onto the 20 bins
    p0 = val["p0_query_K20"][idx]
    mu0 = val["mu0_query"][idx]
    yq = val["Y"][idx, -1]
    b = torch.clamp((yq * K).long(), max=K - 1)
    mid = (torch.arange(20, dtype=torch.float64) + 0.5) / 20
    return {
        "kl": (p0 * torch.log(p0 / p)).sum(1).mean().item(),
        "dens_l2": (20 * ((p - p0) ** 2).sum(1)).mean().item(),
        "mean_mse": (((p * mid).sum(1) - mu0) ** 2).mean().item(),
        "ce": (-torch.log(pK[torch.arange(len(pK)), b])).mean().item(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--chunks", type=int, nargs="+", default=[1])
    ap.add_argument("--chunk-range", type=int, nargs=2, metavar=("FIRST", "LAST"),
                    help="use chunks FIRST..LAST (inclusive); overrides --chunks")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--lr-floor", type=float, default=0.0,
                    help="cosine decays to this fraction of --lr instead of 0 (README §5.18)")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-sub", type=int, default=500)
    ap.add_argument("--ckpt-every", type=int, default=0,
                    help="also checkpoint + full validation every this many steps (0: epochs only)")
    ap.add_argument("--max-steps", type=int, default=0, help="stop early (timing runs)")
    ap.add_argument("--init", default="", help="warm start: model weights from this checkpoint")
    ap.add_argument("--resume", action="store_true", help="continue from runs/<name>/last.pt")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--K", type=int, default=20, help="number of bins = branches (divides 20)")
    ap.add_argument("--qkv-std", type=float, default=0.1, help="init SD of Q, K (and V unless --v-std)")
    ap.add_argument("--v-std", type=float, default=None, help="init SD of V (0: attention adds nothing at start)")
    args = ap.parse_args()
    if args.chunk_range:
        args.chunks = list(range(args.chunk_range[0], args.chunk_range[1] + 1))

    out = HERE / "runs" / args.name
    out.mkdir(parents=True, exist_ok=True)
    if not args.resume:
        (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    torch.manual_seed(args.seed)
    dev = torch.device(args.device)

    data = ChunkStore(args.chunks, dev)
    n_ctx, m_query, T = data.n, data.width - data.n, data.T
    val = torch.load(HERE / "data" / "val.pt")
    assert 20 % args.K == 0
    model = HistTransformer(K=args.K, qkv_std=args.qkv_std, v_std=args.v_std).to(dev)
    if args.init and not args.resume:
        model.load_state_dict(torch.load(args.init, map_location=dev, weights_only=False)["model"])
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    steps_per_epoch = T // args.batch
    total = steps_per_epoch * args.epochs

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        c = 0.5 * (1 + math.cos(math.pi * (step - args.warmup) / (total - args.warmup)))
        return args.lr * (args.lr_floor + (1 - args.lr_floor) * c)

    step, best = 0, float("inf")
    if args.resume:
        ck = torch.load(out / "last.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, best = ck["step"], ck.get("best", ck["val"]["kl"])
    sub = torch.arange(args.eval_sub)
    full = torch.arange(len(val["S"]))
    mode = "a" if args.resume else "w"
    tlog = open(out / "train_log.csv", mode, newline="")
    elog = open(out / "eval_log.csv", mode, newline="")
    tw, ew = csv.writer(tlog), csv.writer(elog)
    if not args.resume:
        tw.writerow(["step", "epoch", "lr", "train_ce", "sec_per_step", "elapsed_sec"])
        ew.writerow(["step", "epoch", "set", "kl", "dens_l2", "mean_mse", "ce", "eval_sec"])

    def log_eval(step, epoch, which, idx):
        t = time.time()
        m = evaluate(model, val, idx)
        ew.writerow([step, epoch, which, m["kl"], m["dens_l2"], m["mean_mse"], m["ce"],
                     round(time.time() - t, 1)])
        elog.flush()
        return m

    def checkpoint(step, epoch, tag):
        nonlocal best
        m = log_eval(step, epoch, "full", full)
        is_best = m["kl"] < best
        best = min(best, m["kl"])
        ck = {"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "epoch": epoch,
              "val": m, "best": best, "args": vars(args)}
        torch.save(ck, out / "last.pt")
        torch.save(ck, out / f"{tag}.pt")
        if is_best:
            torch.save(ck, out / "best.pt")
        print(f"checkpoint {tag} (step {step}) at {(time.time() - t0) / 3600:.2f} h: full-val KL "
              f"{m['kl']:.4f}{' (best)' if is_best else ''}", flush=True)

    if not args.resume:
        log_eval(0, 0, "sub", sub)
    step0, t0, run_loss, t_last = step, time.time(), [], time.time()
    print(f"T={T} tasks in {len(args.chunks)} chunks, n={n_ctx}, {m_query} queries/task, "
          f"{steps_per_epoch} steps/epoch, {total} steps in all"
          f"{f', resuming at step {step}' if args.resume else ''}", flush=True)
    for epoch in range(1, args.epochs + 1):
        if step >= epoch * steps_per_epoch:                        # epoch already done (resume)
            continue
        gen = torch.Generator().manual_seed(args.seed * 1000 + epoch)   # same order on resume
        perm = torch.randperm(T, generator=gen)
        for a in range(step - (epoch - 1) * steps_per_epoch, steps_per_epoch):
            S, Y = data.batch(perm[a * args.batch:(a + 1) * args.batch])
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            p = model(S, Y, n=n_ctx).reshape(len(S), m_query, model.K)
            yq = torch.clamp((Y[:, n_ctx:] * model.K).long(), max=model.K - 1)
            loss = -torch.log(p.gather(2, yq[..., None])).mean()   # mean over tasks x queries
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            run_loss.append(loss.item())
            if not math.isfinite(run_loss[-1]):
                raise SystemExit(f"non-finite loss at step {step}")
            if step % 10 == 0:
                now = time.time()
                tw.writerow([step, epoch, f"{lr_at(step):.3e}", sum(run_loss) / len(run_loss),
                             round((now - t_last) / 10, 3), round(now - t0, 1)])
                tlog.flush()
                run_loss, t_last = [], now
            if step - step0 in (20, 100):
                sps = (time.time() - t0) / (step - step0)
                print(f"step {step}: {sps:.2f} s/step -> {sps * steps_per_epoch / 60:.0f} min/epoch, "
                      f"{sps * (total - step0) / 3600:.1f} h for the remaining {total - step0} steps "
                      f"(+ evaluation)", flush=True)
            if step % args.eval_every == 0:
                m = log_eval(step, epoch, "sub", sub)
                print(f"step {step} (epoch {epoch}): val-sub KL {m['kl']:.4f}, dens L2 "
                      f"{m['dens_l2']:.4f}, mean MSE {m['mean_mse']:.5f}", flush=True)
            if args.ckpt_every and step % args.ckpt_every == 0 and step % steps_per_epoch:
                checkpoint(step, epoch, f"step{step:06d}")
            if args.max_steps and step >= args.max_steps:
                print(f"stopped at --max-steps {step}; {(time.time() - t0) / (step - step0):.2f} s/step")
                return
        checkpoint(step, epoch, f"epoch{epoch:02d}")
        print(f"epoch {epoch} done at {(time.time() - t0) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
