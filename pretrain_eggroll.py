"""
pretrain_eggroll.py

Standalone EGGROLL evolution-strategies (ES) training entrypoint for URM.
Structurally parallel to pretrain.py: same hydra entry, same config object
(extended with flat es_* fields on a PretrainConfig subclass), same eval /
checkpoint cadence, same wandb logging.

MAIN network weights are trained with EGGROLL ES (models/eggroll.py). The puzzle
embedding is, by default, still trained with ONE truncated backward per step +
the existing CastedSparseEmbeddingSignSGD_Distributed optimizer
(puzzle_emb_mode=gradient). That requires one autograd-enabled forward+backward
per step; the main-weight gradients produced by that backward are discarded.

Nothing in pretrain.py is modified; several helpers are imported from it.

torch.compile note (honest cost accounting): in-place .data perturbation
preserves storage so it does NOT force a recompile. HOWEVER, puzzle_emb_mode ==
gradient runs the compiled model twice per step in DIFFERENT modes — a
train()+grad forward for the puzzle-emb micro-step and an eval()+inference_mode
forward for fitness. torch.compile guards on both self.training and the
grad/inference state, so gradient mode maintains TWO compiled specializations
and re-checks guards twice per step (steady-state guard churn, no recompile
after warmup). puzzle_emb_mode in {es, freeze} keeps the model in eval() the
whole step and has a single stable fitness graph.
"""

from typing import Optional, Any, List, Tuple
from dataclasses import dataclass
import os
import copy

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

import tqdm
import wandb
import hydra
import pydantic
from omegaconf import DictConfig, OmegaConf

# Reuse everything possible from the backprop entrypoint (imported, never edited).
from pretrain import (
    EMAHelper,
    PretrainConfig as BasePretrainConfig,
    TrainState,
    create_dataloader,
    cosine_schedule_with_warmup_lr_lambda,
    create_evaluators,
    evaluate,
    load_checkpoint,
    save_code_and_config,
    _get_loop_config,
)
from utils import load_model_class
from models.sparse_embedding import CastedSparseEmbeddingSignSGD_Distributed
from models.losses import IGNORE_LABEL_ID  # source-of-truth constant
from models.eggroll import EggrollES, es_optimize_step, pass_at_k_fitness
from puzzle_dataset import PuzzleDatasetMetadata


_ALLOWED_TRANSFORMS = {"raw", "mean_centered", "zscore", "centered_rank"}
_ALLOWED_METRICS = {"token_acc", "exact_acc", "neg_loss"}
_ALLOWED_PE_MODES = {"gradient", "es", "freeze"}


# ---------------------------------------------------------------------------
# Config: extend PretrainConfig with flat es_* fields (minimal-diff, easy CLI
# override, matches the ablation script's override keys).
# ---------------------------------------------------------------------------

class EggrollPretrainConfig(BasePretrainConfig):
    # --- EGGROLL ES ---
    es_population: int = 32           # N members per step
    es_sigma: float = 0.02            # perturbation scale
    es_alpha: float = 0.05            # ES learning rate (absorbs 1/sigma)
    es_rank: int = 1                  # low-rank r for A@B^T / sqrt(r)
    es_antithetic: bool = False       # mirrored sampling +/-sigma (ablation)
    es_fitness_transform: str = "centered_rank"  # raw|mean_centered|zscore|centered_rank
    es_alpha_schedule: bool = True    # cosine-schedule alpha like lr (parity)
    es_accumulate_fp32: bool = True

    # --- Pass@k TRAINING fitness ---
    es_pass_k: int = 1                # k samples per puzzle (best-of-k)
    es_temperature: float = 0.05      # sampling temperature T (low -> argmax baseline)
    es_fitness_metric: str = "token_acc"  # token_acc|exact_acc|neg_loss

    # --- puzzle embedding handling ---
    puzzle_emb_mode: str = "gradient"  # gradient|es|freeze

    @pydantic.model_validator(mode="after")
    def _validate_es(self):
        # fail fast at config load on a typo'd sweep.
        if self.es_population < 1:
            raise ValueError(f"es_population must be >= 1, got {self.es_population}")
        if self.es_rank < 1:
            raise ValueError(f"es_rank must be >= 1, got {self.es_rank}")
        if self.es_sigma <= 0.0:
            raise ValueError(f"es_sigma must be > 0, got {self.es_sigma}")
        if self.es_fitness_transform not in _ALLOWED_TRANSFORMS:
            raise ValueError(
                f"es_fitness_transform must be one of {sorted(_ALLOWED_TRANSFORMS)}, "
                f"got {self.es_fitness_transform!r}"
            )
        if self.es_fitness_metric not in _ALLOWED_METRICS:
            raise ValueError(
                f"es_fitness_metric must be one of {sorted(_ALLOWED_METRICS)}, "
                f"got {self.es_fitness_metric!r}"
            )
        if self.puzzle_emb_mode not in _ALLOWED_PE_MODES:
            raise ValueError(
                f"puzzle_emb_mode must be one of {sorted(_ALLOWED_PE_MODES)}, "
                f"got {self.puzzle_emb_mode!r}"
            )
        # (#16) neg_loss is unbounded-scale; raw/mean_centered mis-scale alpha.
        if self.es_fitness_metric == "neg_loss" and self.es_fitness_transform in ("raw", "mean_centered"):
            print(
                "[EggrollPretrainConfig] WARNING: es_fitness_metric=neg_loss with "
                f"es_fitness_transform={self.es_fitness_transform!r} uses an unbounded, badly-scaled "
                "fitness (alpha tuned for token_acc will be mis-scaled). Prefer centered_rank or zscore."
            )
        # (#25) centered_rank/mean_centered/zscore zero out with N == 1.
        if self.es_population == 1 and self.es_fitness_transform in ("centered_rank", "mean_centered", "zscore"):
            print(
                f"[EggrollPretrainConfig] WARNING: es_population == 1 with "
                f"es_fitness_transform={self.es_fitness_transform!r} produces an all-zero ES update "
                "(main weights will not train). Use es_fitness_transform=raw for N == 1."
            )
        return self


# ---------------------------------------------------------------------------
# Train state.
# ---------------------------------------------------------------------------

@dataclass
class EggrollTrainState:
    model: nn.Module
    puzzle_emb_optimizer: Optional[CastedSparseEmbeddingSignSGD_Distributed]
    es: EggrollES
    es_named_params: List[Tuple[str, nn.Parameter]]
    carry: Any
    step: int
    total_steps: int


# ---------------------------------------------------------------------------
# Minimal eval shim: evaluate() only reads .model and .step, so a tiny
# dataclass is a sufficient, self-documenting stand-in for a full TrainState.
# ---------------------------------------------------------------------------

@dataclass
class _EvalState:
    model: nn.Module
    step: int
    carry: Any = None


# ---------------------------------------------------------------------------
# ES param name filtering.
# ---------------------------------------------------------------------------

def _select_es_named_params(model: nn.Module, config: EggrollPretrainConfig) -> List[Tuple[str, nn.Parameter]]:
    """Collect the ES-trained parameters (every trainable nn.Parameter).

    EXCLUDES the puzzle_emb (an nn.Buffer, not a Parameter) and init_hidden
    (a Buffer) automatically.

    (#26) The q_head is EXCLUDED from ES: the fitness forward runs in eval()
    mode where URM halting ignores q_halt_logits (the q_halt>0 branch is gated
    on self.training), so ES gets ZERO fitness signal for q_head and it would
    otherwise perform an unconstrained perturbation-noise random walk that
    degrades eval-time pass@k voting (which votes by halt-confidence q). Under
    puzzle_emb_mode=gradient, q_head is still trained by the puzzle-emb backward
    micro-step's q_halt_loss (q_head grads are populated there and its params
    are NOT zeroed in that path). Under es/freeze, q_head is simply left at init.
    """
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    named = [(n, p) for n, p in named if "q_head" not in n]
    return named


# ---------------------------------------------------------------------------
# Model creation: like create_model, but split puzzle-emb optimizer from the
# main weights and expose the loss head + the list of ES-trained parameters.
# NOTE: EggrollES itself is built LATER (after any checkpoint load) in
# init_es_train_state, to avoid capturing pre-load orphaned tensors when
# load_state_dict(assign=True) replaces the parameter storage on resume.
# ---------------------------------------------------------------------------

def create_es_model(
    config: EggrollPretrainConfig,
    train_metadata: PuzzleDatasetMetadata,
    rank: int,
    world_size: int,
):
    """Instantiate model + loss head (compiled), broadcast from rank 0, and build
    the puzzle-emb SignSGD optimizer. Returns (model, puzzle_emb_optimizer)."""
    model_cfg = dict(
        **config.arch.__pydantic_extra__,  # type: ignore
        batch_size=config.global_batch_size // world_size,
        vocab_size=train_metadata.vocab_size,
        seq_len=train_metadata.seq_len,
        num_puzzle_identifiers=train_metadata.num_puzzle_identifiers,
        causal=False,
    )

    model_cls = load_model_class(config.arch.name)
    loss_head_cls = load_model_class(config.arch.loss.name)

    with torch.device("cuda"):
        model: nn.Module = model_cls(model_cfg)
        model = loss_head_cls(model, **config.arch.loss.__pydantic_extra__)  # type: ignore
        model_config = getattr(getattr(model, "model", None), "config", None)
        should_compile = (
            "DISABLE_COMPILE" not in os.environ
            and (model_config is None or not getattr(model_config, "profile", False))
        )
        if should_compile:
            model = torch.compile(model, dynamic=False)  # type: ignore

        # Broadcast parameters + buffers from rank 0 so all ranks start identical.
        if world_size > 1:
            with torch.no_grad():
                for param in list(model.parameters()) + list(model.buffers()):
                    dist.broadcast(param, src=0)

    # Puzzle-embedding optimizer, with explicit mode branch: an unknown mode
    # must fail loudly, never silently fall through to a no-op.
    puzzle_emb_optimizer = None
    if config.puzzle_emb_mode == "gradient":
        puzzle_emb_optimizer = CastedSparseEmbeddingSignSGD_Distributed(
            model.model.puzzle_emb.buffers(),  # type: ignore
            lr=0,  # set by scheduler
            weight_decay=config.puzzle_emb_weight_decay,
            world_size=world_size,
        )
    elif config.puzzle_emb_mode in ("es", "freeze"):
        # es/freeze: the puzzle-emb buffer is not an nn.Parameter, so ES already
        # never touches it; we simply skip the gradient step (es is reserved for
        # a future ES-over-embedding variant and currently behaves like freeze).
        puzzle_emb_optimizer = None
    else:
        raise ValueError(
            f"Unknown puzzle_emb_mode {config.puzzle_emb_mode!r}. "
            f"Expected one of {sorted(_ALLOWED_PE_MODES)}."
        )

    return model, puzzle_emb_optimizer


# ---------------------------------------------------------------------------
# Pass@k TRAINING fitness lives in models/eggroll.py (pass_at_k_fitness), imported
# above, so it is reusable/testable without this training stack. It infers device
# from the batch, so the same function serves GPU training and CPU smoke tests.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# LR / alpha schedules (reuse the cosine helper from pretrain.py).
# ---------------------------------------------------------------------------

def _compute_scaled(base: float, config: EggrollPretrainConfig, step: int, total_steps: int) -> float:
    return cosine_schedule_with_warmup_lr_lambda(
        current_step=step,
        base_lr=base,
        num_warmup_steps=round(config.lr_warmup_steps),
        num_training_steps=total_steps,
        min_ratio=config.lr_min_ratio,
    )


# ---------------------------------------------------------------------------
# Cross-rank fitness averaging.
# ---------------------------------------------------------------------------

def _all_reduce_mean_factory(world_size: int):
    if world_size <= 1:
        return None

    def _fn(t: torch.Tensor) -> torch.Tensor:
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        t.div_(world_size)
        return t

    return _fn


# ---------------------------------------------------------------------------
# One ES training step.
# ---------------------------------------------------------------------------

def train_batch_es(
    config: EggrollPretrainConfig,
    ts: EggrollTrainState,
    batch: Any,
    rank: int,
    world_size: int,
):
    if ts.step >= ts.total_steps:
        return None

    batch = {k: v.cuda() for k, v in batch.items()}

    # ---- (1) puzzle-embedding GRADIENT update (default) -----------------
    # ONE truncated autograd forward+backward at the MEAN weights populates
    # puzzle_emb.local_weights.grad; step the SignSGD optimizer on the puzzle
    # embedding ONLY. Main-weight grads from this backward are discarded.
    # NOTE (compile churn): this train()+grad forward is a DISTINCT compiled
    # specialization from the eval()+inference fitness forward below; gradient
    # mode maintains two guarded graphs (steady state, no recompile after
    # warmup). es/freeze modes avoid this entirely.
    if config.puzzle_emb_mode == "gradient" and ts.puzzle_emb_optimizer is not None:
        ts.model.train()  # so CastedSparseEmbedding fills local_weights (requires_grad)
        with torch.device("cuda"):
            carry = ts.model.initial_carry(batch)  # type: ignore
        compute_target_q = (ts.step % config.target_q_update_every == 0)
        # Single ACT micro-step is enough to populate local_weights.grad
        # (mirrors train_batch's single forward+backward per optimizer step).
        # This backward is NOT inside inference_mode -> autograd is active.
        carry, loss, _metrics, _out, _fin = ts.model(
            carry=carry, batch=batch, return_keys=[], compute_target_q=compute_target_q
        )
        loss_scale = 1.0 / config.global_batch_size
        (loss_scale * loss).backward()

        # (#9) Guard: a silent no-op (grad None) means the emb was not used or
        # the model was not in train(). Fail loudly rather than silently stop.
        pe = ts.model.model.puzzle_emb  # type: ignore
        assert pe.local_weights.grad is not None, (
            "puzzle-emb grad not populated; model not in train() or embedding not used"
        )

        # Only the puzzle-emb optimizer steps; discard all other grads.
        pe_lr = _compute_scaled(config.puzzle_emb_lr, config, ts.step, ts.total_steps)
        for pg in ts.puzzle_emb_optimizer.param_groups:
            pg["lr"] = pe_lr
        ts.puzzle_emb_optimizer.step()
        ts.puzzle_emb_optimizer.zero_grad()

        # Zero ALL main-weight grads so nothing leaks into ES / the next step.
        # (q_head is NOT in es_named_params but is still a trainable param; zero
        # every requires_grad param to be safe.)
        for p in ts.model.parameters():
            if p.requires_grad:
                p.grad = None
    else:
        pe_lr = 0.0

    # ---- (2) EGGROLL ES on the MAIN weights -----------------------------
    ts.model.eval()  # deterministic ACT halting; forward-only fitness

    # Dedicated per-step sampling generator (common random numbers). Seeded
    # WITHOUT rank; re-seeded INSIDE pass_at_k_fitness so every member and both
    # antithetic legs share identical sampling noise.
    sample_gen = torch.Generator(device="cuda")
    step_seed = (int(config.seed) + 100003 * int(ts.step) + 1) & 0x7FFFFFFFFFFFFFFF
    sample_gen.manual_seed(step_seed)

    def _fitness():
        return pass_at_k_fitness(
            ts.model, batch,
            k=config.es_pass_k,
            temperature=config.es_temperature,
            metric=config.es_fitness_metric,
            generator=sample_gen,
            step_seed=step_seed,
        )

    alpha = config.es_alpha
    if config.es_alpha_schedule:
        alpha = _compute_scaled(config.es_alpha, config, ts.step, ts.total_steps)

    with torch.inference_mode():
        result = es_optimize_step(
            es=ts.es,
            fitness_fn=_fitness,
            population=config.es_population,
            fitness_transform=config.es_fitness_transform,
            global_step=ts.step,
            alpha=alpha,
            all_reduce_mean_fn=_all_reduce_mean_factory(world_size),
        )

    ts.step += 1

    if rank == 0:
        return {
            "train/es_mean_fitness": result.mean_fitness,
            "train/es_best_fitness": result.best_fitness,
            "train/es_std_fitness": result.std_fitness,
            "train/es_step_norm": result.step_norm,
            "train/es_alpha": alpha,
            "train/puzzle_emb_lr": pe_lr,
        }
    return None


# ---------------------------------------------------------------------------
# Init / checkpoint plumbing (adapt pretrain.load_checkpoint to our state).
# ---------------------------------------------------------------------------

def init_es_train_state(config: EggrollPretrainConfig, train_metadata, rank, world_size):
    effective_gbs = config.global_batch_size * max(1, config.grad_accum_steps)
    total_steps = int(
        config.epochs * train_metadata.total_groups * train_metadata.mean_puzzle_examples / effective_gbs
    )

    # 1) build model + puzzle-emb optimizer (NO EggrollES yet).
    model, pe_opt = create_es_model(config, train_metadata, rank, world_size)

    # 2) load checkpoint BEFORE building the ES optimizer, so ES binds to the
    #    LIVE (possibly assign=True-replaced) parameter tensors. A's checkpoint
    #    contract: optimizer_states has length 1 (puzzle-emb only). We resume
    #    with load_optimizer_state=False so the shim's optimizer count never has
    #    to match, keeping resume safe regardless of what is saved.
    resumed_step = 0
    if config.load_checkpoint is not None:
        shim = TrainState(
            model=model,
            optimizers=[pe_opt] if pe_opt is not None else [],
            optimizer_lrs=[config.puzzle_emb_lr] if pe_opt is not None else [],
            carry=None,
            step=0,
            total_steps=total_steps,
        )
        cfg_for_load = copy.copy(config)
        cfg_for_load.load_optimizer_state = False
        load_checkpoint(shim, cfg_for_load, rank)  # may load_state_dict(assign=True)
        resumed_step = shim.step

    # 3) NOW collect the ES params from the live (post-load) model and build ES.
    es_named = _select_es_named_params(model, config)
    es = EggrollES(
        params=es_named,
        sigma=config.es_sigma,
        alpha=config.es_alpha,
        rank_r=config.es_rank,
        base_seed=config.seed,  # NOTE: no rank term -> identical across ranks
        antithetic=config.es_antithetic,
        transform=config.es_fitness_transform,
        accumulate_fp32=config.es_accumulate_fp32,
        population=config.es_population,
    )
    # Assert the specs are bound to the model's LIVE parameter storage.
    es.assert_bound(es_named)

    ts = EggrollTrainState(
        model=model,
        puzzle_emb_optimizer=pe_opt,
        es=es,
        es_named_params=es_named,
        carry=None,
        step=resumed_step,
        total_steps=total_steps,
    )
    return ts


def _save_es_state(config: EggrollPretrainConfig, ts: EggrollTrainState):
    if config.checkpoint_path is None:
        return
    os.makedirs(config.checkpoint_path, exist_ok=True)
    # Keep A's length-1 optimizer_states (puzzle-emb only). Record the ES
    # optimizer's lightweight config under a SEPARATE "es_state" key for
    # provenance only, so the checkpoint contract and load_optimizer_state=False
    # safe-resume path are preserved (do NOT append es.state_dict() to the
    # optimizer_states list; that would break pretrain.load_checkpoint's count
    # check on any future load).
    state = {
        "step": ts.step,
        "model_state_dict": ts.model.state_dict(),
        "optimizer_states": (
            [ts.puzzle_emb_optimizer.state_dict()] if ts.puzzle_emb_optimizer is not None else []
        ),
        "es_state": ts.es.state_dict(),  # provenance only; ignored by load
    }
    state["rng_state"] = torch.random.get_rng_state()
    if torch.cuda.is_available():
        try:
            state["cuda_rng_state"] = torch.cuda.get_rng_state_all()
        except RuntimeError:
            state["cuda_rng_state"] = torch.cuda.get_rng_state()
    torch.save(state, os.path.join(config.checkpoint_path, f"step_{ts.step}.pt"))


# ---------------------------------------------------------------------------
# Config sync. OmegaConf.to_container(resolve=True) so arch/urm.yaml's
# puzzle_emb_ndim: ${.hidden_size} interpolation resolves before pydantic
# parses it. Only default project_name when it is None (do not clobber a
# user-provided value).
# ---------------------------------------------------------------------------

def load_synced_es_config(hydra_config: DictConfig, rank: int, world_size: int) -> EggrollPretrainConfig:
    objects = [None]
    if rank == 0:
        as_dict = OmegaConf.to_container(hydra_config, resolve=True)
        config = EggrollPretrainConfig(**as_dict)  # type: ignore
        if config.project_name is None:
            config.project_name = "arcagi-eggroll"
        objects = [config]
    if world_size > 1:
        dist.broadcast_object_list(objects, src=0)
    return objects[0]  # type: ignore


# ---------------------------------------------------------------------------
# Entrypoint (parallel to pretrain.launch).
# ---------------------------------------------------------------------------

@hydra.main(config_path="config", config_name="cfg_pretrain_eggroll", version_base=None)
def launch(hydra_config: DictConfig):
    RANK = 0
    WORLD_SIZE = 1
    CPU_PROCESS_GROUP = None

    if "LOCAL_RANK" in os.environ:
        dist.init_process_group(backend="nccl")
        RANK = dist.get_rank()
        WORLD_SIZE = dist.get_world_size()
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        CPU_PROCESS_GROUP = dist.new_group(backend="gloo")
        assert (
            dist.get_rank(CPU_PROCESS_GROUP) == RANK and dist.get_world_size(CPU_PROCESS_GROUP) == WORLD_SIZE
        )

    config = load_synced_es_config(hydra_config, rank=RANK, world_size=WORLD_SIZE)
    # IMPORTANT: seed WITHOUT rank so the ES perturbation RNG is identical across
    # ranks. (Data sharding already differs by rank via the dataloader config.)
    torch.random.manual_seed(config.seed)

    train_epochs_per_iter = config.eval_interval
    total_iters = config.epochs // train_epochs_per_iter
    assert config.epochs % train_epochs_per_iter == 0, "Eval interval must divide total epochs."

    train_loader, train_metadata = create_dataloader(
        config, "train", test_set_mode=False, epochs_per_iter=train_epochs_per_iter,
        global_batch_size=config.global_batch_size, rank=RANK, world_size=WORLD_SIZE,
    )

    try:
        eval_loader, eval_metadata = create_dataloader(
            config, "test", test_set_mode=True, epochs_per_iter=1,
            global_batch_size=config.global_batch_size, rank=RANK, world_size=WORLD_SIZE,
        )
        evaluators = create_evaluators(config, eval_metadata)
    except FileNotFoundError:
        print("eval metadata FileNotFoundError")
        eval_loader = eval_metadata = None
        evaluators = []

    ts = init_es_train_state(config, train_metadata, rank=RANK, world_size=WORLD_SIZE)

    ema_helper = None
    if config.ema:
        if RANK == 0:
            print("Setup EMA")
        ema_helper = EMAHelper(mu=config.ema_rate)
        ema_helper.register(ts.model)

    progress_bar = None
    if RANK == 0:
        progress_bar = tqdm.tqdm(total=ts.total_steps)
        if ts.step > 0:
            progress_bar.update(ts.step)
        wandb.init(
            project=config.project_name,
            name=config.run_name,
            config=config.model_dump(),
            settings=wandb.Settings(_disable_stats=True),
        )
        wandb.log({"num_params": sum(x.numel() for x in ts.model.parameters()),
                   "es_num_params": ts.es.num_es_params()}, step=0)
        if config.checkpoint_path is not None:
            os.makedirs(config.checkpoint_path, exist_ok=True)
            # pretrain.save_code_and_config is DEFINED 2-arg but CALLED 1-arg in
            # pretrain.launch (a latent bug there). Call it with the correct
            # 2-arg signature; fall back to 1-arg only if a different build is
            # in play.
            try:
                save_code_and_config(config, config.checkpoint_path)
            except TypeError:
                try:
                    save_code_and_config(config)  # type: ignore[call-arg]
                except Exception:
                    pass

    for _iter_id in range(total_iters):
        if RANK == 0:
            print(f"_iter_id={_iter_id} / {total_iters}  step={ts.step}")

        # -------- Train iter --------
        for _set_name, batch, _gbs in train_loader:
            metrics = train_batch_es(config, ts, batch, rank=RANK, world_size=WORLD_SIZE)

            if config.ema and ema_helper is not None:
                ema_helper.update(ts.model)

            if RANK == 0 and metrics is not None:
                wandb.log(metrics, step=ts.step)
                progress_bar.update(ts.step - progress_bar.n)

        # -------- Evaluation (reuse pretrain.evaluate via _EvalState shim) --------
        if eval_loader is not None and eval_metadata is not None:
            if config.ema and ema_helper is not None:
                eval_model = ema_helper.ema_copy(ts.model)
            else:
                eval_model = ts.model
            eval_model.eval()

            eval_state = _EvalState(model=eval_model, step=ts.step)
            loop_config = _get_loop_config(eval_model)
            original_loops = loop_config.loops if loop_config is not None else None
            deltas = config.loop_deltas if len(config.loop_deltas) else [0, 8]
            for delta in deltas:
                if loop_config is not None:
                    loop_config.loops = original_loops + int(delta)  # loop_deltas entries may be str
                metrics = evaluate(
                    config, eval_state, eval_loader, eval_metadata, evaluators,
                    rank=RANK, world_size=WORLD_SIZE, cpu_group=CPU_PROCESS_GROUP,
                )
                if RANK == 0 and metrics is not None:
                    wandb.log(metrics, step=ts.step)
            if loop_config is not None:
                loop_config.loops = original_loops
            if config.ema and ema_helper is not None and eval_model is not ts.model:
                del eval_model, eval_state

        # -------- Checkpoint --------
        if RANK == 0 and (config.checkpoint_every_eval or (_iter_id == total_iters - 1)):
            if config.ema and ema_helper is not None:
                saved = ema_helper.ema_copy(ts.model)
                orig = ts.model
                ts.model = saved
                _save_es_state(config, ts)
                ts.model = orig
                del saved
            else:
                _save_es_state(config, ts)

    if dist.is_initialized():
        dist.destroy_process_group()
    if RANK == 0:
        wandb.finish()


if __name__ == "__main__":
    launch()
