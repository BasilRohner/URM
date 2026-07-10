"""
models/eggroll.py

EGGROLL Evolution Strategies (arXiv 2511.16652, "Evolution Strategies at the
Hyperscale", Eq. 6 / Algorithm 1) optimizer for URM.

Faithful implementation of the low-rank perturbation and the mean update:

    For a weight MATRIX M in R^{m x n}:
        sample A_i in R^{m x r}, B_i in R^{n x r}, iid ~ N(0, 1)
        E_i = (1 / sqrt(r)) * A_i @ B_i^T          (shape m x n, Var(E_ij) == 1)
        f_i = f(M + sigma * E_i)                    (ES MAXIMIZES fitness)
    Update:
        M <- M + (alpha / N) * sum_i  w_i * E_i     (w_i = shaped fitness)
    (the 1/sigma constant of the Gaussian score function S_hat(E) = -E is
     absorbed into alpha.)

Non-matrix params (1D biases / norms) use a full Gaussian perturbation vector
~ N(0, 1) (the degenerate ES case). Tensors with ndim >= 2 (incl. conv
[inter, 1, k]) are reshaped to 2D (dim0, -1) for the low-rank perturbation.

Memory-light: each E_i is derived DETERMINISTICALLY from a per-(step, member,
param) seed, so perturbations are never stored.

EXACT restore (no drift). This is the one real numerical nuance and it is
handled uniformly for ALL params:
  * We do NOT rely on fp32 add-then-subtract inverting exactly. It does NOT:
    fp32 (x + e) - e != x for a non-trivial fraction of elements because the
    add rounds and the subtract does not recover the lost low bits. Over a
    long run each element would perform an unbounded random walk of rounding
    residuals, silently contaminating the "clean mean" M that every E_i is
    defined relative to.
  * Therefore, for EVERY param (fp32 and bf16 alike) we SNAPSHOT the tensor
    (detach().clone()) before perturbing and copy_ it back to restore. copy_
    of an identical tensor is bitwise exact for any dtype, so the mean weights
    never drift.

Perturbations are generated in fp32 then cast to the param dtype for the
forward (numerically cleaner for the bf16 conv weight/bias than sampling
directly in bf16). The fp32 UPDATE ACCUMULATOR uses the pre-cast fp32 E (via
make_perturbation(..., return_fp32=True)), so the aggregate update keeps full
perturbation precision even for bf16 params, while the forward still sees the
exact (bf16-rounded) E that was added.

Distributed: seeds depend ONLY on (global_step, member_index, param_index) and
NEVER on rank, so every rank reconstructs identical perturbations and applies
the identical update; weights stay in sync with no parameter broadcast. This
assumes HOMOGENEOUS GPUs (bit-identical CUDA randn across ranks). If you must
run heterogeneous GPUs, switch the generators below to CPU generators and .to()
the device to guarantee bit-identical noise across ranks.
"""

from typing import List, Optional, Sequence, Tuple
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from models.losses import IGNORE_LABEL_ID  # source-of-truth label-ignore constant


# Allowed values for fail-fast validation.
_ALLOWED_TRANSFORMS = {"raw", "mean_centered", "zscore", "centered_rank"}


# ----------------------------------------------------------------------------
# Fitness-shaping transforms (ES ablation axis)
# ----------------------------------------------------------------------------

def _centered_rank_utilities(fitness: torch.Tensor) -> torch.Tensor:
    """Salimans et al. centered-rank utilities in [-0.5, 0.5].

    rank 0 (worst) -> -0.5, rank N-1 (best) -> +0.5.

    NOTE: for n <= 1 this returns zeros. With es_population == 1 that makes
    centered_rank (and mean_centered / zscore) produce an all-zero update, i.e.
    a silent no-op on the main weights. Population N == 1 is only meaningful
    with transform="raw". The config validator / EggrollES.__init__ warn about
    this; the ablation script never uses N < 8.
    """
    n = fitness.numel()
    if n <= 1:
        return torch.zeros_like(fitness)
    # argsort of argsort gives the rank of each element (ascending: worst=0)
    order = torch.argsort(fitness)
    ranks = torch.empty_like(order)
    ranks[order] = torch.arange(n, device=fitness.device, dtype=order.dtype)
    utilities = ranks.to(fitness.dtype) / (n - 1)  # in [0, 1]
    return utilities - 0.5                          # in [-0.5, 0.5]


def shape_fitness(fitness: torch.Tensor, transform: str) -> torch.Tensor:
    """Transform a 1D tensor of per-member fitnesses. Higher = better throughout.

    transform in {"raw", "mean_centered", "zscore", "centered_rank"}.
    """
    fitness = fitness.to(torch.float32)
    if transform == "raw":
        return fitness
    if transform == "mean_centered":
        return fitness - fitness.mean()
    if transform == "zscore":
        std = fitness.std(unbiased=False)
        return (fitness - fitness.mean()) / (std + 1e-8)
    if transform == "centered_rank":
        return _centered_rank_utilities(fitness)
    raise ValueError(f"Unknown fitness transform: {transform!r}")


# ----------------------------------------------------------------------------
# Perturbation engine
# ----------------------------------------------------------------------------

@dataclass
class ESParamSpec:
    """Book-keeping for one ES-trained parameter tensor.

    `param` is the LIVE .data tensor of the model parameter. It is captured by
    reference, so if the model's parameter tensors are ever replaced (e.g. a
    load_state_dict(..., assign=True) on resume), EggrollES.rebind() MUST be
    called to refresh these references before the next ES step.
    """
    index: int                  # stable per-parameter index (for seeding)
    param: torch.Tensor         # the live .data tensor (fp32 or bf16)
    is_matrix: bool             # True -> low-rank A@B^T; False -> full Gaussian
    mat_shape: Tuple[int, int]  # (m, n) view used for the low-rank case


def build_es_param_specs(named_params: Sequence[Tuple[str, nn.Parameter]]) -> List[ESParamSpec]:
    """Assign each trainable parameter a STABLE index for deterministic seeding.

    Iteration order of named_parameters() is deterministic and identical across
    ranks (same module tree), so a simple enumerate() gives a rank-invariant
    index. ndim>=2 tensors are treated as matrices reshaped to (dim0, -1);
    1D tensors get a full Gaussian.

    Restore is ALWAYS snapshot-based (see module docstring), so there is no
    per-param "exact add/sub" flag: fp32 add-then-subtract is not bitwise exact
    and we never rely on it.

    For the current URM param set every 2D weight is [out, in] with out, in >> 1,
    and the conv is [inter, 1, k] reshaped to [inter, k]; hence
    min(m, n) >= 1 always and Nr > min(m, n) makes the aggregate update full
    rank. If a future param were [1, N] or [N, 1] the low-rank factorization
    would degenerate to a single effective direction regardless of r; assert
    guards below flag the degenerate min-dim case.
    """
    specs: List[ESParamSpec] = []
    for idx, (_, p) in enumerate(named_params):
        if p.ndim >= 2:
            m = int(p.shape[0])
            n = int(p.numel() // m)
            assert min(m, n) >= 1, "degenerate matrix param for low-rank ES"
            specs.append(ESParamSpec(index=idx, param=p.data, is_matrix=True, mat_shape=(m, n)))
        else:
            n = int(p.numel())
            specs.append(ESParamSpec(index=idx, param=p.data, is_matrix=False, mat_shape=(n, 1)))
    return specs


def _member_seed(base_seed: int, global_step: int, member: int, param_index: int) -> int:
    """Deterministic 63-bit seed as a function of (step, member, param).

    NOTE: rank is intentionally absent so all ranks agree.
    """
    # Simple, well-mixed integer hash. Values kept < 2**63 for torch.Generator.
    h = (base_seed & 0x7FFFFFFF)
    h = (h * 1000003 + global_step) & 0x7FFFFFFFFFFFFFFF
    h = (h * 1000003 + member) & 0x7FFFFFFFFFFFFFFF
    h = (h * 1000003 + param_index) & 0x7FFFFFFFFFFFFFFF
    # avoid the (rare) all-zero seed
    return h if h != 0 else (0x9E3779B97F4A7C15 & 0x7FFFFFFFFFFFFFFF)


def make_perturbation(
    spec: ESParamSpec,
    base_seed: int,
    global_step: int,
    member: int,
    rank_r: int,
    return_fp32: bool = False,
) -> torch.Tensor:
    """Deterministically build E for one param, one member.

    Matrix:  E = (1/sqrt(r)) A @ B^T,  A ~ N(0,1)^{m x r}, B ~ N(0,1)^{n x r}.
    1D:      E ~ N(0,1)^{n}.

    Var(E_ij) == 1 for all r (matrix case) and == 1 (vector case), matching the
    EGGROLL normalization. E is generated in fp32.

    return_fp32:
      * False (default): return E cast to the PARAM dtype. This is what the
        forward must add so the fitness sees exactly the perturbation that will
        be reproduced on restore/accumulate.
      * True: return the pre-cast fp32 E. Used by the fp32 update accumulator so
        the aggregate ES direction keeps full precision even for bf16 params.
    Because both are regenerated from the SAME seed, they are bit-reproducible.
    """
    device = spec.param.device
    dtype = spec.param.dtype
    seed = _member_seed(base_seed, global_step, member, spec.index)

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    if spec.is_matrix:
        m, n = spec.mat_shape
        r = max(1, int(rank_r))
        # Generate in fp32 for numerical stability, then optionally cast.
        A = torch.randn((m, r), generator=gen, device=device, dtype=torch.float32)
        B = torch.randn((n, r), generator=gen, device=device, dtype=torch.float32)
        E = (A @ B.transpose(0, 1)) * (1.0 / (r ** 0.5))  # (m, n), Var == 1
        E = E.reshape(spec.param.shape)
    else:
        E = torch.randn(spec.param.shape, generator=gen, device=device, dtype=torch.float32)

    if return_fp32:
        return E
    return E.to(dtype)


# ----------------------------------------------------------------------------
# EGGROLL ES optimizer
# ----------------------------------------------------------------------------

class EggrollES:
    """EGGROLL ES over a fixed list of nn.Parameters (the MAIN network weights).

    Usage per training step (see es_optimize_step for the full driver):
        es.begin_step(global_step)
        for member in range(N):
            es.apply_perturbation(member, sign=+1)          # M += sigma*E_i (snapshot first)
            f_plus = fitness_fn()
            es.restore_perturbation(member)                 # exact copy_ restore
            # (antithetic) optionally repeat with sign=-1 for f_minus
        es.zero_accum(); es.accumulate_member(member, w); es.apply_update(...)

    The perturbation add/subtract and the update accumulation are done under
    torch.no_grad; they mutate param.data in place, which does NOT trigger
    torch.compile recompilation (no shape change).

    INFERENCE-TENSOR NOTE: es_optimize_step is called inside torch.inference_mode
    in the trainer, so the perturbation tensors, the _accum buffers, and the
    _snapshots created here are "inference tensors". They are ONLY ever used in
    forward-only / no-grad contexts and MUST NEVER enter an autograd graph
    (PyTorch raises "Inference tensors cannot be used in autograd" otherwise).
    Keep any diagnostics that consume these buffers forward-only.
    """

    def __init__(
        self,
        params: Sequence[Tuple[str, nn.Parameter]],
        sigma: float,
        alpha: float,
        rank_r: int = 1,
        base_seed: int = 0,
        antithetic: bool = False,
        transform: str = "centered_rank",
        accumulate_fp32: bool = True,
        population: int = 32,
    ):
        # --- fail-fast validation: raise loudly at construction rather than
        #     deep inside a hot loop, so a large typo'd sweep dies immediately.
        if int(population) < 1:
            raise ValueError(f"es_population must be >= 1, got {population}")
        if int(rank_r) < 1:
            raise ValueError(f"es_rank must be >= 1, got {rank_r}")
        if float(sigma) <= 0.0:
            raise ValueError(f"es_sigma must be > 0, got {sigma}")
        if transform not in _ALLOWED_TRANSFORMS:
            raise ValueError(
                f"es_fitness_transform must be one of {sorted(_ALLOWED_TRANSFORMS)}, got {transform!r}"
            )
        if int(population) == 1 and transform in ("centered_rank", "mean_centered", "zscore"):
            print(
                f"[EggrollES] WARNING: es_population == 1 with transform={transform!r} yields an "
                f"all-zero update every step (main weights will NOT train). Use transform='raw' "
                f"for N == 1, or increase es_population."
            )

        # Keep names so we can rebind to the LIVE params after a checkpoint load
        # that replaces parameter tensors (load_state_dict(assign=True)).
        self._named_params: List[Tuple[str, nn.Parameter]] = list(params)
        self.specs = build_es_param_specs(self._named_params)
        self.sigma = float(sigma)
        self.alpha = float(alpha)
        self.rank_r = int(rank_r)
        self.base_seed = int(base_seed)
        self.antithetic = bool(antithetic)
        self.transform = str(transform)
        self.accumulate_fp32 = bool(accumulate_fp32)
        self.population = int(population)

        self._global_step = 0
        # fp32 accumulators for the update, one per param (lazily created)
        self._accum: Optional[List[torch.Tensor]] = None
        # transient per-member snapshots (for exact restore)
        self._snapshots: Optional[dict] = None

    # -- (re)binding to live params -----------------------------------------

    def rebind(self, named_params: Sequence[Tuple[str, nn.Parameter]]) -> None:
        """Re-point every spec at the CURRENT live parameter tensors.

        MUST be called after any load_state_dict(..., assign=True) (resume path)
        because assign=True replaces the underlying parameter tensor objects; the
        specs captured at construction would otherwise reference orphaned,
        pre-load tensors and ES would silently mutate dead storage.

        Preserves the stable per-param seeding index (same iteration order) and
        clears the accumulators so they are re-allocated against the new shapes.
        """
        new_named = list(named_params)
        assert len(new_named) == len(self._named_params), (
            f"rebind param count mismatch: {len(new_named)} vs {len(self._named_params)}"
        )
        self._named_params = new_named
        self.specs = build_es_param_specs(self._named_params)
        self._accum = None
        self._snapshots = None

    def assert_bound(self, named_params: Sequence[Tuple[str, nn.Parameter]]) -> None:
        """Assert every spec.param IS the model's live parameter storage."""
        live = list(named_params)
        assert len(live) == len(self.specs), "spec/param count mismatch"
        for spec, (_, p) in zip(self.specs, live):
            assert spec.param.data_ptr() == p.data.data_ptr(), (
                "EggrollES spec is not bound to the live model parameter; call es.rebind() "
                "after any load_state_dict(assign=True)."
            )

    # -- step lifecycle ------------------------------------------------------

    def begin_step(self, global_step: int) -> None:
        self._global_step = int(global_step)

    @torch.no_grad()
    def apply_perturbation(self, member: int, sign: int = 1) -> None:
        """Snapshot every param, then add sign*sigma*E_i in place.

        Restore is via copy_ of the snapshot (bitwise exact for any dtype), so
        the mean weights never drift regardless of storage dtype.
        """
        scale = float(sign) * self.sigma
        self._snapshots = {}
        for spec in self.specs:
            # Snapshot the clean tensor before mutating (exact restore for all).
            self._snapshots[spec.index] = spec.param.detach().clone()
            E = make_perturbation(spec, self.base_seed, self._global_step, member, self.rank_r)
            spec.param.add_(E, alpha=scale)

    @torch.no_grad()
    def restore_perturbation(self, member: int = -1, sign: int = 1) -> None:
        """Exactly restore the params perturbed by apply_perturbation.

        copy_ back the pre-perturbation snapshot (bitwise exact for fp32 & bf16).
        The `member`/`sign` args are kept for call-site symmetry but are unused.
        """
        assert self._snapshots is not None, "restore_perturbation() without a snapshot"
        for spec in self.specs:
            snap = self._snapshots.get(spec.index)
            assert snap is not None, "missing snapshot for exact restore"
            spec.param.copy_(snap)
        self._snapshots = None

    @torch.no_grad()
    def zero_accum(self) -> None:
        # NOTE: these accumulators are inference tensors (created under
        # inference_mode by the trainer). Forward-only use only; never feed
        # them into an autograd computation.
        if self._accum is None:
            acc_dtype = torch.float32 if self.accumulate_fp32 else None
            self._accum = [
                torch.zeros(
                    spec.param.shape,
                    dtype=acc_dtype if acc_dtype is not None else spec.param.dtype,
                    device=spec.param.device,
                )
                for spec in self.specs
            ]
        else:
            for a in self._accum:
                a.zero_()

    @torch.no_grad()
    def accumulate_member(self, member: int, weight: float) -> None:
        """Re-derive E_i from the seed and add weight * E_i to the accumulator.

        Uses the FULL-PRECISION fp32 E (return_fp32=True) so the aggregate ES
        direction does not lose precision for bf16 params. `weight` already
        contains the shaped-fitness contribution (for antithetic it is the
        difference f+ - f-, otherwise the shaped fitness of the +sigma sample).
        """
        assert self._accum is not None, "call zero_accum() before accumulate_member()"
        for spec, acc in zip(self.specs, self._accum):
            want_fp32 = (acc.dtype == torch.float32)
            E = make_perturbation(
                spec, self.base_seed, self._global_step, member, self.rank_r,
                return_fp32=want_fp32,
            )
            acc.add_(E.to(acc.dtype), alpha=float(weight))

    @torch.no_grad()
    def apply_update(self, alpha: Optional[float] = None, norm: float = 1.0) -> float:
        """M <- M + (alpha / norm) * accum, where accum = sum_i w_i E_i.

        norm is typically N (population) for the (alpha/N) prefactor, or 2N for
        antithetic. Returns the L2 norm of the applied step (diagnostic).
        """
        assert self._accum is not None
        a = self.alpha if alpha is None else float(alpha)
        prefactor = a / max(norm, 1e-12)
        total_sq = 0.0
        for spec, acc in zip(self.specs, self._accum):
            step = acc.mul(prefactor)  # out-of-place so acc stays reusable
            spec.param.add_(step.to(spec.param.dtype))
            total_sq += float(step.float().pow(2).sum().item())
        return total_sq ** 0.5

    # -- diagnostics ---------------------------------------------------------

    def num_es_params(self) -> int:
        return sum(int(s.param.numel()) for s in self.specs)

    # -- lightweight state_dict for provenance only --------------------------
    # This is exposed for logging / provenance only. It is intentionally NOT
    # appended to the checkpoint's optimizer_states list (see
    # pretrain_eggroll._save_es_state), so the length-1 puzzle-emb-only
    # checkpoint contract and the load_optimizer_state=False safe-resume path
    # are preserved.
    def state_dict(self) -> dict:
        return {
            "population": self.population,
            "sigma": self.sigma,
            "alpha": self.alpha,
            "antithetic": self.antithetic,
            "transform": self.transform,
            "base_seed": self.base_seed,
            "rank": self.rank_r,
        }

    def load_state_dict(self, state: dict) -> None:
        self.population = int(state.get("population", self.population))
        self.sigma = float(state.get("sigma", self.sigma))
        self.alpha = float(state.get("alpha", self.alpha))
        self.antithetic = bool(state.get("antithetic", self.antithetic))
        self.transform = str(state.get("transform", self.transform))
        self.base_seed = int(state.get("base_seed", self.base_seed))
        self.rank_r = int(state.get("rank", self.rank_r))


# ----------------------------------------------------------------------------
# High-level ES step driver
# ----------------------------------------------------------------------------

@dataclass
class ESStepResult:
    mean_fitness: float
    best_fitness: float
    std_fitness: float
    step_norm: float


@torch.no_grad()
def es_optimize_step(
    es: EggrollES,
    fitness_fn,                 # callable() -> float python scalar, forward-only
    population: int,
    fitness_transform: str,
    global_step: int,
    alpha: Optional[float] = None,
    all_reduce_mean_fn=None,    # callable(tensor)->tensor to average across ranks, or None
) -> ESStepResult:
    """One full EGGROLL ES step. fitness_fn evaluates the (perturbed) model.

    Two passes:
      pass 1: for each member, apply +sigma*E_i, evaluate f+, restore; if
              antithetic also apply -sigma*E_i, evaluate f-, restore.
      pass 2: shape fitnesses, then re-derive E_i and accumulate the update.

    Distributed: raw per-member fitnesses are all_reduce-MEAN'd BEFORE shaping,
    so every rank shapes identical numbers and applies an identical update.

    ANTITHETIC + centered_rank parity (documented choice): for the antithetic
    path we shape the +sigma and -sigma streams SEPARATELY, each over N members,
    then take (w_plus - w_minus). This matches the N-sample normalization used
    by the non-antithetic path, so the effective step scale is comparable across
    the antithetic on/off ablation axis at a fixed alpha (a joint 2N ranking
    would compress centered-rank utilities and confound that comparison). For
    the linear transforms (raw/mean_centered/zscore) separate-vs-joint only
    differs by a shared additive/scale constant, so this is consistent too.
    """
    es.begin_step(global_step)
    device = es.specs[0].param.device if es.specs else torch.device("cuda")

    f_plus = torch.zeros(population, dtype=torch.float32, device=device)
    f_minus = torch.zeros(population, dtype=torch.float32, device=device)

    # ---- pass 1: evaluate fitnesses -------------------------------------
    for member in range(population):
        es.apply_perturbation(member, sign=+1)
        f_plus[member] = float(fitness_fn())
        es.restore_perturbation()  # exact copy_ restore

        if es.antithetic:
            es.apply_perturbation(member, sign=-1)
            f_minus[member] = float(fitness_fn())
            es.restore_perturbation()  # exact copy_ restore

    # ---- cross-rank averaging of RAW fitnesses --------------------------
    if all_reduce_mean_fn is not None:
        f_plus = all_reduce_mean_fn(f_plus)
        if es.antithetic:
            f_minus = all_reduce_mean_fn(f_minus)

    # ---- fitness shaping -------------------------------------------------
    if es.antithetic:
        # Shape each stream separately over N (parity with non-antithetic norm),
        # then take the antithetic difference.
        w_plus = shape_fitness(f_plus, fitness_transform)
        w_minus = shape_fitness(f_minus, fitness_transform)
        member_weights = (w_plus - w_minus)      # contribution (f+ - f-)
        norm = 2.0 * population
    else:
        member_weights = shape_fitness(f_plus, fitness_transform)
        norm = float(population)

    # ---- pass 2: accumulate & apply update ------------------------------
    es.zero_accum()
    for member in range(population):
        w = float(member_weights[member].item())
        if w != 0.0:
            es.accumulate_member(member, w)
    step_norm = es.apply_update(alpha=alpha, norm=norm)

    # diagnostics computed from the +sigma stream (post-average)
    return ESStepResult(
        mean_fitness=float(f_plus.mean().item()),
        best_fitness=float(f_plus.max().item()),
        std_fitness=float(f_plus.std(unbiased=False).item()),
        step_norm=float(step_norm),
    )


# ----------------------------------------------------------------------------
# Pass@k TRAINING fitness (temperature-sampled best-of-k)
#
# Lives here (not in pretrain_eggroll.py) so it is importable without the hydra/
# wandb/adam_atan2 training stack -- keeps the ES engine + its fitness together
# and unit-testable. Device is INFERRED from the batch (no cuda hardcoding), so
# it runs unchanged on GPU or CPU.
# ----------------------------------------------------------------------------

@torch.inference_mode()
def act_rollout_logits(model, batch):
    """Run the ACT loop like evaluate(): initial_carry then loop until all_finish.

    Returns (logits [B, L, V], labels [B, L]). logits come from the loss head via
    return_raw_outputs=True; labels from the final carry.current_data["labels"].

    HALTING NOTE: invoked under model.eval(), where URM's q-halt early-stop branch
    is disabled (gated on self.training), so every fitness forward runs the full
    config.loops micro-steps and gives zero signal on q_head.
    """
    dev = batch["inputs"].device
    with torch.device(dev):
        carry = model.initial_carry(batch)  # type: ignore
    logits = None
    labels = None
    while True:
        carry, _loss, _metrics, returned, all_finish = model(
            carry=carry, batch=batch, return_keys=[], return_raw_outputs=True,
        )
        raw = returned["raw_outputs"]
        logits = raw["logits"]
        labels = carry.current_data["labels"]
        if all_finish:
            break
    return logits, labels


@torch.inference_mode()
def pass_at_k_fitness(
    model,
    batch,
    k: int,
    temperature: float,
    metric: str = "token_acc",
    generator: "torch.Generator | None" = None,
    step_seed: "int | None" = None,
) -> float:
    """Best-of-k temperature-sampled fitness averaged over the VALID batch rows.

    metric: "token_acc" (dense per-token accuracy), "exact_acc" (full-sequence
    match), or "neg_loss" (negative mean CE of the gold tokens; k-independent).
    Higher is better throughout. The generator is re-seeded to step_seed at entry
    so every member / antithetic leg draws identical sampling noise (common random
    numbers), making fitness differences reflect the weight perturbation only.
    """
    if generator is not None and step_seed is not None:
        generator.manual_seed(int(step_seed) & 0x7FFFFFFFFFFFFFFF)

    logits, labels = act_rollout_logits(model, batch)  # [B, L, V], [B, L]
    B, L, V = logits.shape

    logits_f = logits.to(torch.float32)
    logits_f = torch.nan_to_num(logits_f, nan=0.0, neginf=-1e4, posinf=1e4)  # finite guard

    mask = labels != IGNORE_LABEL_ID
    loss_counts = mask.sum(dim=-1)
    valid = loss_counts > 0
    counts = loss_counts.clamp_min(1)
    safe_labels = torch.where(mask, labels, torch.zeros_like(labels)).to(torch.long)

    if metric in ("token_acc", "exact_acc"):
        # deterministic argmax when a single low-variance sample is wanted
        if k <= 1 and float(temperature) <= 0.05:
            samples = logits_f.argmax(dim=-1, keepdim=True)
        else:
            T = max(float(temperature), 1e-6)
            probs = F.softmax(logits_f / T, dim=-1)
            probs = probs.clamp_min(0)
            row_sum = probs.sum(dim=-1, keepdim=True)
            probs = torch.where(row_sum > 0, probs, torch.full_like(probs, 1.0 / V))
            kk = max(1, int(k))
            drawn = torch.multinomial(
                probs.reshape(B * L, V), num_samples=kk, replacement=True, generator=generator
            )
            samples = drawn.reshape(B, L, kk)

        correct = (samples == safe_labels.unsqueeze(-1)) & mask.unsqueeze(-1)
        if metric == "token_acc":
            per_sample = correct.sum(dim=1).to(torch.float32) / counts.unsqueeze(-1)
        else:  # exact_acc
            n_correct = correct.sum(dim=1)
            per_sample = (n_correct == loss_counts.unsqueeze(-1)).to(torch.float32)
        scores = per_sample.max(dim=-1).values  # best-of-k per puzzle

    elif metric == "neg_loss":
        # no sampling: dense, k-independent negative CE of the gold tokens
        logprobs = F.log_softmax(logits_f, dim=-1)
        gold_lp = torch.gather(logprobs, dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
        per_token = torch.where(mask, gold_lp, torch.zeros_like(gold_lp))
        scores = per_token.sum(dim=-1) / counts
    else:
        raise ValueError(f"Unknown es_fitness_metric: {metric!r}")

    scores = torch.where(valid, scores, torch.zeros_like(scores))
    denom = valid.sum().clamp_min(1)
    return float((scores.sum() / denom).item())
