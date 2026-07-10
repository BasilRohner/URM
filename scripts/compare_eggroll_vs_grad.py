"""
CPU comparison: EGGROLL evolution strategies vs. gradient backprop on the SAME
tiny URM model, SAME initialization, and SAME fixed learnable task. Both are
evaluated with an identical metric and the learning curves are plotted vs.
training step and vs. wall-clock (the fair axis: one ES step costs
population x rollouts forward passes, one gradient step costs one forward+backward).

This is an illustrative CPU demo on a tiny model + synthetic task, NOT the ARC
result — it shows the *dynamics* (sample-efficiency per update vs. compute cost),
not final ARC pass@k.

Run:  bash scripts/compare_eggroll.sh
Writes: eggroll_vs_grad.png
"""

import os
import sys
import copy
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
# tiny tensors -> multi-threaded BLAS is pure overhead; single-thread is far faster here
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "1")))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models.urm.urm import URM
from models.losses import ACTLossHead, IGNORE_LABEL_ID
from models.eggroll import EggrollES, es_optimize_step, pass_at_k_fitness, act_rollout_logits


def env_i(k, d): return int(os.environ.get(k, d))
def env_f(k, d): return float(os.environ.get(k, d))

# ---- tiny model + fixed learnable task (no puzzle_emb -> weights-only compare) ----
B, S, H, V = 32, 12, 64, 12
MODEL_CFG = dict(
    batch_size=B, seq_len=S, puzzle_emb_ndim=0, num_puzzle_identifiers=1, vocab_size=V,
    num_layers=2, hidden_size=H, expansion=2.0, num_heads=4, pos_encodings="rope",
    loops=2, L_cycles=2, H_cycles=1, forward_dtype="float32",
)

_g = torch.Generator().manual_seed(0)
_subst = torch.randperm(V, generator=_g)                 # fixed token->token permutation
_inputs = torch.randint(0, V, (B, S), generator=_g)
_labels = _subst[_inputs]                                # learnable elementwise lookup
BATCH = {"inputs": _inputs, "labels": _labels, "puzzle_identifiers": torch.zeros(B, dtype=torch.long)}


def build(seed=0):
    torch.manual_seed(seed)
    m = URM(MODEL_CFG)
    m = ACTLossHead(m, loss_type="stablemax_cross_entropy")
    return m


@torch.inference_mode()
def evaluate(model):
    """Identical metric for both methods: token accuracy + exact-sequence accuracy."""
    model.eval()
    logits, labels = act_rollout_logits(model, BATCH)
    preds = logits.argmax(dim=-1)
    mask = labels != IGNORE_LABEL_ID
    tok = float(((preds == labels) & mask).sum()) / float(mask.sum())
    seq_ok = ((preds == labels) | ~mask).all(dim=1).float().mean().item()
    return tok, seq_ok


def train_gradient(steps, eval_every, lr):
    m = build(seed=0)
    m.load_state_dict(INIT_SD)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    hist = []
    t0 = time.time()
    for step in range(steps + 1):
        if step % eval_every == 0:
            tok, seq = evaluate(m)
            hist.append((step, time.time() - t0, tok, seq))
            print(f"  [grad] step {step}/{steps}  tok={tok:.3f} seq={seq:.3f}  ({time.time()-t0:.0f}s)", flush=True)
        m.train()
        carry = m.initial_carry(BATCH)
        carry, loss, *_ = m(return_keys=[], carry=carry, batch=BATCH, compute_target_q=(step % 4 == 0))
        opt.zero_grad()
        (loss / B).backward()
        opt.step()
    return hist


def train_eggroll(steps, eval_every, pop, sigma, alpha, antithetic, transform, metric, anneal=True):
    m = build(seed=0)
    m.load_state_dict(INIT_SD)
    m.eval()
    named = [(n, p) for n, p in m.named_parameters() if p.requires_grad and "q_head" not in n]
    es = EggrollES(named, sigma=sigma, alpha=alpha, rank_r=1, base_seed=0,
                   antithetic=antithetic, transform=transform, population=pop)
    es.assert_bound(named)
    gen = torch.Generator(device="cpu")

    def fitness():
        return pass_at_k_fitness(m, BATCH, k=1, temperature=1.0, metric=metric,
                                 generator=gen, step_seed=1234)

    hist = []
    t0 = time.time()
    for step in range(steps + 1):
        if step % eval_every == 0:
            tok, seq = evaluate(m)
            hist.append((step, time.time() - t0, tok, seq))
            print(f"  [es]   step {step}/{steps}  tok={tok:.3f} seq={seq:.3f}  "
                  f"sigma={es.sigma:.4f}  ({time.time()-t0:.0f}s)", flush=True)
        # anneal sigma + alpha to 20% by the end so the perturbation noise floor
        # doesn't stall ES short of the optimum (standard ES practice).
        if anneal:
            frac = step / max(1, steps)
            es.sigma = sigma * (1.0 - 0.8 * frac)
            cur_alpha = alpha * (1.0 - 0.8 * frac)
        else:
            cur_alpha = alpha
        es_optimize_step(es, fitness, population=pop, fitness_transform=transform,
                         global_step=step, alpha=cur_alpha)
    return hist


INIT_SD = copy.deepcopy(build(seed=0).state_dict())


def main():
    G_STEPS = env_i("GRAD_STEPS", 300); G_EVAL = env_i("GRAD_EVAL", 15); G_LR = env_f("GRAD_LR", 3e-3)
    E_STEPS = env_i("ES_STEPS", 120);   E_EVAL = env_i("ES_EVAL", 8)
    POP = env_i("ES_POP", 16); SIGMA = env_f("ES_SIGMA", 0.02); ALPHA = env_f("ES_ALPHA", 0.05)
    ANTI = os.environ.get("ES_ANTITHETIC", "True") == "True"
    TRANSFORM = os.environ.get("ES_TRANSFORM", "centered_rank")
    METRIC = os.environ.get("ES_METRIC", "neg_loss")
    ANNEAL = os.environ.get("ES_ANNEAL", "True") == "True"

    print(f"gradient: {G_STEPS} steps (Adam lr={G_LR})")
    print(f"eggroll : {E_STEPS} steps (pop={POP} sigma={SIGMA} alpha={ALPHA} antithetic={ANTI} "
          f"transform={TRANSFORM} fitness={METRIC})")

    t = time.time(); grad = train_gradient(G_STEPS, G_EVAL, G_LR)
    print(f"  gradient done in {time.time()-t:.1f}s  final token_acc={grad[-1][2]:.3f} exact={grad[-1][3]:.3f}")
    t = time.time(); es = train_eggroll(E_STEPS, E_EVAL, POP, SIGMA, ALPHA, ANTI, TRANSFORM, METRIC, anneal=ANNEAL)
    print(f"  eggroll  done in {time.time()-t:.1f}s  final token_acc={es[-1][2]:.3f} exact={es[-1][3]:.3f}")

    # unpack
    gs, gt, gtok, gseq = zip(*grad)
    es_s, es_t, es_tok, es_seq = zip(*es)

    plt.rcParams.update({"figure.dpi": 140, "font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
    GC, EC = "#1f77b4", "#d62728"

    def panel(a, gx, ex, gy, ey, xlabel, ylabel):
        a.plot(gx, gy, "-o", ms=3, color=GC, label="gradient (Adam)")
        a.plot(ex, ey, "-s", ms=3, color=EC, label="EGGROLL ES")
        a.set_xlabel(xlabel); a.set_ylabel(ylabel); a.set_ylim(-0.02, 1.02); a.legend(loc="lower right")

    panel(ax[0, 0], gs, es_s, gtok, es_tok, "training step", "token accuracy")
    panel(ax[0, 1], gt, es_t, gtok, es_tok, "wall-clock (s)", "token accuracy")
    panel(ax[1, 0], gs, es_s, gseq, es_seq, "training step", "exact-sequence accuracy")
    panel(ax[1, 1], gt, es_t, gseq, es_seq, "wall-clock (s)", "exact-sequence accuracy")

    fig.suptitle("EGGROLL ES vs. gradient backprop on URM (tiny CPU demo, same init & task)",
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eggroll_vs_grad.png")
    fig.savefig(out)
    print(f"\nsaved plot -> {out}")


if __name__ == "__main__":
    main()
