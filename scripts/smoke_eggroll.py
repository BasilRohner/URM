"""
CPU smoke test for the EGGROLL ES machinery (models/eggroll.py) against the real
URM model + ACTLossHead. Validates CORRECTNESS ONLY (not results or performance):

  1. exact snapshot-restore leaves every param bitwise-unchanged;
  2. seed-based perturbation reconstruction is deterministic (pass 1 == pass 2);
  3. a real es_optimize_step actually moves the weights;
  4. pass_at_k_fitness is finite across every {metric} x {transform} x {antithetic}
     x {k} combination the ablation sweeps;
  5. the hybrid puzzle-embedding GRADIENT path populates local_weights.grad.

Runs on CPU with a tiny model. Imports only models.* (no hydra/wandb/adam_atan2),
so it needs just torch + einops + pydantic. flash-attn is absent on CPU, so the
attention SDPA fallback in models/layers.py is exercised too.

Run from the repo root (with nix gcc libs on LD_LIBRARY_PATH so torch loads):
  LD_LIBRARY_PATH=<gcc-lib>/lib .venv-smoke/bin/python scripts/smoke_eggroll.py
"""

import os
import sys

# repo root on sys.path so `models` imports work when run as a script
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from models.urm.urm import URM
from models.losses import ACTLossHead, IGNORE_LABEL_ID
from models.eggroll import (
    EggrollES,
    es_optimize_step,
    make_perturbation,
    shape_fitness,
    pass_at_k_fitness,
)

torch.manual_seed(0)
DEV = torch.device("cpu")

# --- tiny model ------------------------------------------------------------
B, S, H, V, NP = 4, 12, 64, 12, 4
MODEL_CFG = dict(
    batch_size=B, seq_len=S, puzzle_emb_ndim=H, num_puzzle_identifiers=NP,
    vocab_size=V, num_layers=2, hidden_size=H, expansion=2.0, num_heads=4,
    pos_encodings="rope", loops=2, L_cycles=1, H_cycles=1, forward_dtype="float32",
)


def build_model():
    with torch.device(DEV):
        model = URM(MODEL_CFG)
        model = ACTLossHead(model, loss_type="stablemax_cross_entropy")
    return model


def make_batch():
    g = torch.Generator().manual_seed(1)
    inputs = torch.randint(0, V, (B, S), generator=g)
    labels = torch.randint(0, V, (B, S), generator=g)
    labels[:, -2:] = IGNORE_LABEL_ID          # exercise the ignore mask
    pid = torch.randint(0, NP, (B,), generator=g)
    return {"inputs": inputs.to(DEV), "labels": labels.to(DEV), "puzzle_identifiers": pid.to(DEV)}


def es_named(model):
    return [(n, p) for n, p in model.named_parameters() if p.requires_grad and "q_head" not in n]


PASS, FAIL = [], []
def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{('  -- ' + detail) if detail else ''}")


def main():
    model = build_model()
    batch = make_batch()
    named = es_named(model)
    n_es = sum(p.numel() for _, p in named)
    print(f"model: {sum(p.numel() for p in model.parameters())} params | ES-trained: {len(named)} tensors / {n_es} scalars")

    # --- 5. puzzle-emb GRADIENT path (autograd active, before any inference_mode) ---
    model.train()
    with torch.device(DEV):
        carry = model.initial_carry(batch)
    carry, loss, _m, _o, _f = model(carry=carry, batch=batch, return_keys=[], compute_target_q=True)
    (loss / (B)).backward()
    pe_grad = model.model.puzzle_emb.local_weights.grad
    check("puzzle_emb gradient path populates local_weights.grad",
          pe_grad is not None and torch.isfinite(pe_grad).all().item())
    for p in model.parameters():
        p.grad = None

    # --- ES engine tests (no_grad / inference) ---
    model.eval()
    es = EggrollES(named, sigma=0.02, alpha=0.05, rank_r=1, base_seed=0,
                   antithetic=False, transform="centered_rank", population=8)
    es.assert_bound(named)
    check("EggrollES binds to live params (data_ptr identity)", True)

    # 2. determinism of seed-based perturbation
    es.begin_step(3)
    spec0 = es.specs[0]
    e_a = make_perturbation(spec0, es.base_seed, 3, 5, es.rank_r)
    e_b = make_perturbation(spec0, es.base_seed, 3, 5, es.rank_r)
    e_diff = make_perturbation(spec0, es.base_seed, 3, 6, es.rank_r)
    check("perturbation is deterministic for a fixed seed", torch.equal(e_a, e_b))
    check("perturbation varies across members", not torch.equal(e_a, e_diff))
    check("perturbation Var ~= 1", abs(float(e_a.float().var()) - 1.0) < 0.6,
          f"var={float(e_a.float().var()):.3f}")

    # 1. exact snapshot-restore
    before = [p.detach().clone() for _, p in named]
    es.begin_step(7)
    es.apply_perturbation(0, sign=+1)
    moved = any(not torch.equal(p, b) for (_, p), b in zip(named, before))
    es.restore_perturbation()
    restored = all(torch.equal(p, b) for (_, p), b in zip(named, before))
    check("apply_perturbation moves params", moved)
    check("restore_perturbation is bitwise-exact", restored)

    # 4. fitness finite across every ablation combination
    gen = torch.Generator(device="cpu")
    all_finite = True
    for metric in ("token_acc", "exact_acc", "neg_loss"):
        for k, T in ((1, 0.05), (4, 1.0)):
            f = pass_at_k_fitness(model, batch, k=k, temperature=T, metric=metric,
                                  generator=gen, step_seed=42)
            fin = (f == f) and abs(f) < 1e9  # not NaN/inf
            all_finite &= fin
            if not fin:
                print(f"    non-finite fitness: metric={metric} k={k} -> {f}")
    check("pass_at_k_fitness finite for all metric x k", all_finite)

    # common-random-numbers: same step_seed => identical fitness for identical weights
    f1 = pass_at_k_fitness(model, batch, k=4, temperature=1.0, metric="token_acc", generator=gen, step_seed=99)
    f2 = pass_at_k_fitness(model, batch, k=4, temperature=1.0, metric="token_acc", generator=gen, step_seed=99)
    check("common random numbers: same seed => same fitness", abs(f1 - f2) < 1e-9, f"{f1:.6f} vs {f2:.6f}")

    # 3. a full es_optimize_step across every {antithetic} x {transform} moves weights & stays finite
    for antithetic in (False, True):
        for transform in ("raw", "mean_centered", "zscore", "centered_rank"):
            m = build_model(); m.eval()
            nm = es_named(m)
            e = EggrollES(nm, sigma=0.02, alpha=0.1, rank_r=1, base_seed=0,
                          antithetic=antithetic, transform=transform, population=8)
            w0 = [p.detach().clone() for _, p in nm]
            g = torch.Generator(device="cpu")
            def fit(_m=m, _g=g):
                return pass_at_k_fitness(_m, batch, k=2, temperature=1.0, metric="token_acc",
                                         generator=_g, step_seed=7)
            res = es_optimize_step(e, fit, population=8, fitness_transform=transform,
                                   global_step=0, alpha=0.1)
            delta = sum(float((p - w).abs().sum()) for (_, p), w in zip(nm, w0))
            ok = (res.mean_fitness == res.mean_fitness) and delta > 0.0
            check(f"es_optimize_step moves weights (antithetic={antithetic}, {transform})", ok,
                  f"|Δθ|={delta:.4g} step_norm={res.step_norm:.4g} fit={res.mean_fitness:.4f}")

    print(f"\n{'='*60}\nSMOKE RESULT: {len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("FAILED:", ", ".join(FAIL))
        sys.exit(1)
    print("ALL EGGROLL SMOKE CHECKS PASSED")


if __name__ == "__main__":
    main()
