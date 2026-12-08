"""Tests for self-supervised next-token loss on prompt tokens during RL."""

import json
from pathlib import Path

import jax
import numpy as np
import pytest
from flax import nnx
from jax import numpy as jnp
from pydantic import ValidationError

from valm.buffer import UpdateBatch
from valm.config import (
    AdamWConfig,
    GRPOLossConfig,
    LLMConfig,
    LoraConfig,
    MseCriticConfig,
    OptimizerConfig,
    PolicyNetworkConfig,
    PPOLossConfig,
    ValueConfig,
    load_config,
)
from valm.engine import (
    TurnEndTokens,
    append_prompt_tokens,
    convert_to_np,
    create_generation_state,
    generate,
    update_gen_state,
)
from valm.model.params import PolicyParam
from valm.model.qwen3 import Qwen3
from valm.model.value_network import ValueParam
from valm.update_step.grpo import (
    loss_fn as grpo_loss_fn,
    multi_grpo_update_bucketed,
)
from valm.update_step.ppo import (
    loss_fn as ppo_loss_fn,
    multi_update_step_bucket,
)
from valm.update_step.util import prompt_ssl_loss
from valm.utils.optimizer import make_optimizer

VOCAB = 32
BATCH = 4
SEQ = 32
BASE_PARAMS = nnx.All(nnx.Param, nnx.Not(nnx.Any(PolicyParam, ValueParam)))
CONFIGS_DIR = Path(__file__).resolve().parents[1] / "configs"


def _llm_config(num_layers: int = 2) -> LLMConfig:
    return LLMConfig(
        embed=8,
        q_heads=2,
        kv_heads=1,
        num_layers=num_layers,
        head_dim=8,
        vocab_size=VOCAB,
        mlp_ffw_size=16,
    )


def _value_config() -> ValueConfig:
    return ValueConfig(
        latent_encoder_rank=4,
        backbone=LLMConfig(
            embed=8, q_heads=2, kv_heads=1, num_layers=1, head_dim=8, mlp_ffw_size=16
        ),
        head=MseCriticConfig(),
    )


def _make_model(*, with_value_net: bool, policy_kind: str = "lora") -> Qwen3:
    model = Qwen3(_llm_config(), rngs=nnx.Rngs(0))
    if with_value_net:
        model.initialize_value_net(_value_config(), rngs=nnx.Rngs(1))
    if policy_kind == "lora":
        model.initialize_policy(
            lora=LoraConfig(attn=True, mlp=True, rank=2),
            rngs=nnx.Rngs(2),
        )
    elif policy_kind == "policy_net":
        model.initialize_policy(
            policy=PolicyNetworkConfig(
                backbone=_llm_config(num_layers=1), latent_encoder_rank=4
            ),
            rngs=nnx.Rngs(2),
        )
    else:
        raise ValueError(f"Unknown policy_kind: {policy_kind}")
    return model


def _ppo_loss_config(
    prompt_ssl_coef: float = 0.0, entropy_coef: float | None = None
) -> PPOLossConfig:
    return PPOLossConfig(
        gae_lambda=0.95,
        gae_discount=0.99,
        turn_lambda=1.0,
        turn_discount=1.0,
        pg_clip_high=0.2,
        pg_clip_low=0.2,
        entropy_coef=entropy_coef,
        prompt_ssl_coef=prompt_ssl_coef,
    )


def _grpo_loss_config(
    prompt_ssl_coef: float = 0.0, entropy_coef: float | None = None
) -> GRPOLossConfig:
    return GRPOLossConfig(
        pg_clip_high=0.2,
        pg_clip_low=0.2,
        entropy_coef=entropy_coef,
        prompt_ssl_coef=prompt_ssl_coef,
    )


def _rollout_batch(model: Qwen3, *, zero_rewards: bool = False) -> UpdateBatch:
    """Build a multi-turn rollout batch with both prompt and policy spans."""
    rng = np.random.default_rng(0)
    context = rng.integers(0, VOCAB, size=(BATCH, SEQ)).astype(np.int32)
    context_length = np.array([24, 32, 20, 28], dtype=np.int32)

    positions = np.arange(SEQ, dtype=np.int32)
    in_bounds = positions[None, :] < context_length[:, None]
    # Two turns: prompt [0..5], assistant [6..11], prompt [12..15], assistant [16..L-2], stop [L-1]
    is_assistant = ((positions >= 6) & (positions < 12)) | (positions >= 16)
    policy_mask = (
        is_assistant[None, :]
        & (positions[None, :] < (context_length - 1)[:, None])
        & in_bounds
    )

    rewards = np.zeros((BATCH, SEQ), dtype=np.float32)
    if not zero_rewards:
        rewards[np.arange(BATCH), context_length - 1] = [0.0, 1.0, 1.0, 0.0]

    logits, _, _, _ = model(
        jnp.asarray(context),
        jnp.repeat(jnp.arange(SEQ, dtype=jnp.int32)[None, :], BATCH, 0),
        rewards=jnp.asarray(rewards, dtype=jnp.bfloat16),
        rng_key=jax.random.key(0),
    )
    log_probs = jax.nn.log_softmax(logits[:, :-1], axis=-1)
    log_probs = jnp.take_along_axis(
        log_probs, jnp.asarray(context[:, 1:, None]), axis=-1
    )[..., 0]

    return UpdateBatch(
        context_length=context_length,
        context=context,
        log_probs=np.asarray(log_probs, dtype=np.float32),
        rewards=rewards,
        policy_mask=policy_mask,
        turn_counts=np.full(BATCH, 2, dtype=np.int32),
        turn_start_positions=np.zeros((BATCH, 2), dtype=np.int32),
        group_id=np.array([0, 0, 1, 1], dtype=np.uint64),
        turn_metrics={"score": rng.uniform(size=(BATCH, 2)).astype(np.float32)},
    )


def _snapshot(model: Qwen3, filter_) -> list[np.ndarray]:
    return [
        np.array(leaf)
        for leaf in jax.tree.leaves(jax.device_get(nnx.state(model, filter_)))
    ]


def _any_changed(before: list[np.ndarray], after: list[np.ndarray]) -> bool:
    return any(not np.array_equal(b, a) for b, a in zip(before, after, strict=True))


def _optimizer(model: Qwen3, wrt, lr: float = 1e-2):
    return make_optimizer(model, OptimizerConfig(opt=AdamWConfig(lr=lr)), 20, None, wrt)


# ---------------------------------------------------------------------------
# Config tests
# ---------------------------------------------------------------------------


def test_loss_configs_default_prompt_ssl_coef_to_zero():
    assert _ppo_loss_config().prompt_ssl_coef == 0.0
    assert _grpo_loss_config().prompt_ssl_coef == 0.0


@pytest.mark.parametrize(
    "path", sorted(CONFIGS_DIR.glob("*.json")), ids=lambda p: p.name
)
def test_shipped_configs_default_prompt_ssl_coef_to_zero(path: Path):
    config = load_config(path.read_text())
    assert config.loss.prompt_ssl_coef == 0.0


@pytest.mark.parametrize("config_name", ["vt.json", "grpo.json"])
@pytest.mark.parametrize("raw_coef,expected", [(0, 0.0), (0.0, 0.0), (0.25, 0.25)])
def test_json_config_accepts_non_negative_prompt_ssl_coef(
    config_name: str, raw_coef: float | int, expected: float
):
    raw = json.loads((CONFIGS_DIR / config_name).read_text())
    raw["loss"]["prompt_ssl_coef"] = raw_coef
    config = load_config(json.dumps(raw))
    assert config.loss.prompt_ssl_coef == expected


@pytest.mark.parametrize("config_name", ["vt.json", "grpo.json"])
def test_json_config_rejects_negative_prompt_ssl_coef(config_name: str):
    raw = json.loads((CONFIGS_DIR / config_name).read_text())
    raw["loss"]["prompt_ssl_coef"] = -0.1
    with pytest.raises(ValidationError):
        load_config(json.dumps(raw))


# ---------------------------------------------------------------------------
# Unit tests for prompt_ssl_loss
# ---------------------------------------------------------------------------


def test_prompt_ssl_loss_matches_hand_computed_multi_turn_nll():
    # Batch 0 (len 7): prompt [0,1], policy [2,3], prompt [4], policy [5], trailing [6]
    #   Valid transitions t -> t+1 with t+1 < 7: t in {0,1,2,3,4,5}
    #   Prompt transitions (policy_mask[t] == False): t in {0, 1, 4}
    # Batch 1 (len 5): prompt [0,1,2], policy [3], trailing [4], pad [5,6,7]
    #   Valid transitions t -> t+1 with t+1 < 5: t in {0,1,2,3}
    #   Prompt transitions (policy_mask[t] == False): t in {0, 1, 2}
    #   Note: t=4 has policy_mask[4]==False and bounds_mask[4]==True, BUT target
    #   context[5] is out of bounds (bounds_mask[5]==False), so t=4 MUST be excluded.
    seq_len = 8
    context_length = jnp.array([7, 5], dtype=jnp.int32)
    bounds_mask = jnp.arange(seq_len)[None, :] < context_length[:, None]
    policy_mask = jnp.array(
        [
            [False, False, True, True, False, True, False, False],
            [False, False, False, True, False, False, False, False],
        ],
        dtype=jnp.bool_,
    )
    log_prob = jnp.array(
        [
            [-1.0, -2.0, -99.0, -99.0, -3.0, -99.0, -999.0],
            [-4.0, -5.0, -6.0, -99.0, -999.0, -999.0, -999.0],
        ],
        dtype=jnp.float32,
    )

    mean_loss, per_token, mask = prompt_ssl_loss(log_prob, policy_mask, bounds_mask)

    expected_mask = np.array(
        [
            [True, True, False, False, True, False, False],
            [True, True, True, False, False, False, False],
        ],
        dtype=np.bool_,
    )
    np.testing.assert_array_equal(np.asarray(mask), expected_mask)
    np.testing.assert_allclose(float(mean_loss), (1 + 2 + 3 + 4 + 5 + 6) / 6, rtol=1e-6)
    np.testing.assert_allclose(
        np.asarray(per_token),
        np.where(expected_mask, -np.asarray(log_prob), 0.0),
        rtol=1e-6,
    )

    # Gradients flow ONLY to masked prompt transitions, zero elsewhere.
    grad = jax.grad(lambda lp: prompt_ssl_loss(lp, policy_mask, bounds_mask)[0])(
        log_prob
    )
    expected_grad = np.where(expected_mask, -1.0 / 6.0, 0.0)
    np.testing.assert_allclose(np.asarray(grad), expected_grad, rtol=1e-6)


def test_prompt_ssl_loss_handles_empty_prompt_mask_without_nan():
    seq_len = 6
    bounds_mask = jnp.ones((2, seq_len), dtype=jnp.bool_)
    all_policy = jnp.ones((2, seq_len), dtype=jnp.bool_)
    log_prob = jnp.full((2, seq_len - 1), -2.5, dtype=jnp.float32)

    mean_loss, per_token, mask = prompt_ssl_loss(log_prob, all_policy, bounds_mask)
    grad = jax.grad(lambda lp: prompt_ssl_loss(lp, all_policy, bounds_mask)[0])(
        log_prob
    )

    assert not np.any(np.asarray(mask))
    assert float(mean_loss) == 0.0
    np.testing.assert_array_equal(np.asarray(per_token), 0.0)
    assert np.all(np.isfinite(np.asarray(grad)))
    np.testing.assert_array_equal(np.asarray(grad), 0.0)


def test_prompt_mask_aligns_with_engine_generate_multi_turn():
    """Verify prompt_mask covers exact prompt transitions on real 2-turn engine output."""
    cfg = _llm_config().model_copy(update={"tie_word_embeddings": False})
    model = Qwen3(cfg, rngs=nnx.Rngs(0))
    stop_tok, sep_tok = 30, 31
    # Force the model to emit stop_tok deterministically so both turns complete cleanly.
    lm_head = jnp.zeros_like(model.lm_head[...]).at[:, stop_tok].set(50.0)
    model.lm_head[...] = lm_head
    model_def, model_state = nnx.split(model)

    seq_len = 24
    turn_end = TurnEndTokens(stop=stop_tok, separator=sep_tok)
    kv_cache = model.initialize_carry(1, seq_len)
    gen = create_generation_state(kv_cache, 1, seq_len, jax.random.key(0))
    np_gen = convert_to_np(gen)

    # Turn 1: prompt [1, 2, 3, 4] at indices 0..3 -> assistant response + stop_tok + sep_tok
    append_prompt_tokens(
        np_gen, np.array([0], dtype=np.int32), [np.array([1, 2, 3, 4], dtype=np.int32)]
    )
    gen = update_gen_state(gen, np_gen)
    gen = generate(model_def, model_state, "simple", turn_end, gen, wait_for=1)
    np_gen = convert_to_np(gen)
    turn1_end = int(np_gen.kv_cache_length[0])
    assert turn1_end >= 5
    assert int(np_gen.context[0, turn1_end - 1]) == stop_tok
    assert int(np_gen.context[0, turn1_end]) == sep_tok

    # Turn 2: prompt [10, 11, 12] starting at turn1_end + 1 -> assistant response + stop_tok + sep_tok
    append_prompt_tokens(
        np_gen, np.array([0], dtype=np.int32), [np.array([10, 11, 12], dtype=np.int32)]
    )
    gen = update_gen_state(gen, np_gen)
    gen = generate(model_def, model_state, "simple", turn_end, gen, wait_for=1)
    np_gen = convert_to_np(gen)
    turn2_end = int(np_gen.kv_cache_length[0])
    assert turn2_end > turn1_end + 4
    assert int(np_gen.context[0, turn2_end - 1]) == stop_tok
    assert int(np_gen.context[0, turn2_end]) == sep_tok

    bounds_mask = jnp.arange(seq_len)[None, :] < jnp.array([turn2_end])[:, None]
    dummy_lp = jnp.zeros((1, seq_len - 1), dtype=jnp.float32)
    _, _, prompt_mask = prompt_ssl_loss(dummy_lp, np_gen.policy_mask, bounds_mask)
    prompt_mask_np = np.asarray(prompt_mask[0])
    policy_mask_np = np_gen.policy_mask[0, :-1] & np.asarray(bounds_mask[0, :-1])

    # Expected transitions (t -> t+1) strictly inside context[:turn2_end]:
    #   [0 .. 2]                      -> turn 1 prompt tokens [2, 3, 4]
    #   [3 .. turn1_end - 2]          -> turn 1 assistant tokens (including stop_tok)
    #   [turn1_end - 1]               -> turn 1 separator token
    #   [turn1_end .. turn1_end + 2]  -> turn 2 prompt tokens [10, 11, 12]
    #   [turn1_end + 3 .. turn2_end - 2] -> turn 2 assistant tokens (including stop_tok)
    #   [turn2_end - 1 ..]            -> trailing separator after episode end / out of bounds
    expected_prompt = np.zeros(seq_len - 1, dtype=np.bool_)
    expected_prompt[:3] = True
    expected_prompt[turn1_end - 1 : turn1_end + 3] = True

    expected_policy = np.zeros(seq_len - 1, dtype=np.bool_)
    expected_policy[3 : turn1_end - 1] = True
    expected_policy[turn1_end + 3 : turn2_end - 1] = True

    np.testing.assert_array_equal(prompt_mask_np, expected_prompt)
    np.testing.assert_array_equal(policy_mask_np, expected_policy)
    assert not np.any(prompt_mask_np & policy_mask_np)


# ---------------------------------------------------------------------------
# PPO integration tests
# ---------------------------------------------------------------------------


def test_ppo_loss_adds_exact_scaled_prompt_ssl_term():
    model = _make_model(with_value_net=True, policy_kind="lora")
    batch = _rollout_batch(model)
    seq_range = jnp.arange(SEQ, dtype=jnp.int32)
    bounds_mask = seq_range[None, :] < jnp.asarray(batch.context_length)[:, None]
    td_discount = jnp.full((BATCH, SEQ - 1), 0.99, dtype=jnp.float32)
    td_lambda = jnp.full((BATCH, SEQ - 1), 0.95, dtype=jnp.float32)

    loss_off, (summary_off, token_off, _) = ppo_loss_fn(
        model,
        batch,
        td_discount,
        td_lambda,
        _ppo_loss_config(prompt_ssl_coef=0.0),
        bounds_mask,
        False,
        jax.random.key(0),
    )
    coef = 0.35
    loss_on, (summary_on, token_on, _) = ppo_loss_fn(
        model,
        batch,
        td_discount,
        td_lambda,
        _ppo_loss_config(prompt_ssl_coef=coef),
        bounds_mask,
        False,
        jax.random.key(0),
    )

    assert "prompt_ssl_loss" in summary_off
    assert "prompt_ssl_loss" not in token_off
    assert "prompt_ssl_loss" in summary_on
    assert "prompt_ssl_loss" in token_on
    np.testing.assert_allclose(
        float(summary_off["prompt_ssl_loss"]),
        float(summary_on["prompt_ssl_loss"]),
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        float(loss_on - loss_off),
        coef * float(summary_on["prompt_ssl_loss"]),
        rtol=1e-5,
        atol=1e-5,
    )


def test_ppo_prompt_ssl_does_not_affect_value_gradients():
    model = _make_model(with_value_net=True, policy_kind="lora")
    batch = _rollout_batch(model)
    seq_range = jnp.arange(SEQ, dtype=jnp.int32)
    bounds_mask = seq_range[None, :] < jnp.asarray(batch.context_length)[:, None]
    td_discount = jnp.full((BATCH, SEQ - 1), 0.99, dtype=jnp.float32)
    td_lambda = jnp.full((BATCH, SEQ - 1), 0.95, dtype=jnp.float32)

    diff = nnx.DiffState(0, nnx.Any(PolicyParam, ValueParam))
    grad_off, _ = nnx.grad(ppo_loss_fn, argnums=diff, has_aux=True)(
        model,
        batch,
        td_discount,
        td_lambda,
        _ppo_loss_config(prompt_ssl_coef=0.0),
        bounds_mask,
        False,
        jax.random.key(0),
    )
    grad_on, _ = nnx.grad(ppo_loss_fn, argnums=diff, has_aux=True)(
        model,
        batch,
        td_discount,
        td_lambda,
        _ppo_loss_config(prompt_ssl_coef=0.5),
        bounds_mask,
        False,
        jax.random.key(0),
    )

    # ValueParam gradients are strictly unaffected by prompt_ssl_coef.
    for g_off, g_on in zip(
        jax.tree.leaves(grad_off["value_net"]),
        jax.tree.leaves(grad_on["value_net"]),
        strict=True,
    ):
        np.testing.assert_array_equal(np.asarray(g_off), np.asarray(g_on))

    # PolicyParam gradients change because prompt SSL backpropagates into the policy.
    policy_off = [np.asarray(x) for x in jax.tree.leaves(grad_off["layers"])]
    policy_on = [np.asarray(x) for x in jax.tree.leaves(grad_on["layers"])]
    assert _any_changed(policy_off, policy_on)


@pytest.mark.parametrize("policy_kind", ["lora", "policy_net"])
def test_ppo_prompt_ssl_update_trains_policy_and_reduces_ssl_loss(policy_kind: str):
    model = _make_model(with_value_net=True, policy_kind=policy_kind)
    batch = _rollout_batch(model, zero_rewards=True)
    base_before = _snapshot(model, BASE_PARAMS)
    policy_before = _snapshot(model, PolicyParam)

    policy_opt = _optimizer(model, PolicyParam, lr=5e-2)
    value_opt = _optimizer(model, ValueParam, lr=1e-3)
    policy_opt_def, policy_opt_state = nnx.split(policy_opt)
    value_opt_def, value_opt_state = nnx.split(value_opt)
    model_def, model_state = nnx.split(model)
    config = _ppo_loss_config(prompt_ssl_coef=1.0)

    losses = []
    rng_key = jax.random.key(1)
    token_metrics = {}
    for _ in range(4):
        (
            policy_opt_state,
            value_opt_state,
            model_state,
            summary,
            token_metrics,
            rng_key,
        ) = multi_update_step_bucket(
            policy_opt_def,
            policy_opt_state,
            value_opt_def,
            value_opt_state,
            model_def,
            model_state,
            rng_key,
            batch,
            config,
            steps=2,
            value_only=False,
        )
        losses.append(float(summary["prompt_ssl_loss"]))

    updated = nnx.merge(model_def, model_state)
    assert _any_changed(policy_before, _snapshot(updated, PolicyParam))
    assert not _any_changed(base_before, _snapshot(updated, BASE_PARAMS))
    assert losses[-1] < losses[0], f"expected SSL loss to decrease, got {losses}"
    assert token_metrics["prompt_ssl_loss"].shape == (BATCH, SEQ + 1)
    # Policy positions and out-of-bounds positions must be zero in token metrics.
    np.testing.assert_array_equal(
        token_metrics["prompt_ssl_loss"][:, : SEQ - 1][batch.policy_mask[:, :-1]],
        0.0,
    )


def test_ppo_value_only_ignores_prompt_ssl_coef():
    model = _make_model(with_value_net=True, policy_kind="lora")
    batch = _rollout_batch(model)
    policy_before = _snapshot(model, PolicyParam)
    value_before = _snapshot(model, ValueParam)

    value_opt = _optimizer(model, ValueParam)
    value_opt_def, value_opt_state = nnx.split(value_opt)
    model_def, model_state = nnx.split(model)

    (
        policy_opt_state,
        value_opt_state,
        model_state,
        summary,
        token_metrics,
        _,
    ) = multi_update_step_bucket(
        None,
        None,
        value_opt_def,
        value_opt_state,
        model_def,
        model_state,
        jax.random.key(1),
        batch,
        _ppo_loss_config(prompt_ssl_coef=1.0),
        steps=1,
        value_only=True,
    )

    assert policy_opt_state is None
    updated = nnx.merge(model_def, model_state)
    assert not _any_changed(policy_before, _snapshot(updated, PolicyParam))
    assert _any_changed(value_before, _snapshot(updated, ValueParam))
    assert "prompt_ssl_loss" not in summary
    assert "prompt_ssl_loss" not in token_metrics


# ---------------------------------------------------------------------------
# GRPO integration tests
# ---------------------------------------------------------------------------


def test_grpo_loss_adds_exact_scaled_prompt_ssl_term():
    model = _make_model(with_value_net=False, policy_kind="lora")
    batch = _rollout_batch(model)
    seq_range = jnp.arange(SEQ, dtype=jnp.int32)
    bounds_mask = seq_range[None, :] < jnp.asarray(batch.context_length)[:, None]
    advantages = jnp.array([-1.0, 1.0, 1.0, -1.0], dtype=jnp.float32)

    loss_off, (summary_off, token_off, _) = grpo_loss_fn(
        model,
        batch,
        advantages,
        _grpo_loss_config(prompt_ssl_coef=0.0),
        bounds_mask,
        jax.random.key(0),
    )
    coef = 0.25
    loss_on, (summary_on, token_on, _) = grpo_loss_fn(
        model,
        batch,
        advantages,
        _grpo_loss_config(prompt_ssl_coef=coef),
        bounds_mask,
        jax.random.key(0),
    )

    assert "prompt_ssl_loss" in summary_off
    assert "prompt_ssl_loss" not in token_off
    assert "prompt_ssl_loss" in summary_on
    assert "prompt_ssl_loss" in token_on
    np.testing.assert_allclose(
        float(loss_on - loss_off),
        coef * float(summary_on["prompt_ssl_loss"]),
        rtol=1e-5,
        atol=1e-5,
    )


@pytest.mark.parametrize("policy_kind", ["lora", "policy_net"])
def test_grpo_zero_advantage_batch_only_trains_when_prompt_ssl_enabled(
    policy_kind: str,
):
    """With zero group advantages and no entropy bonus, policy gradients are zero
    when prompt_ssl_coef == 0.0 and non-zero (decreasing prompt NLL) when > 0.0."""
    model = _make_model(with_value_net=False, policy_kind=policy_kind)
    batch = _rollout_batch(model, zero_rewards=True)
    seq_range = jnp.arange(SEQ, dtype=jnp.int32)
    bounds_mask = seq_range[None, :] < jnp.asarray(batch.context_length)[:, None]
    zero_adv = jnp.zeros((BATCH,), dtype=jnp.float32)

    diff = nnx.DiffState(0, PolicyParam)
    grad_off, _ = nnx.grad(grpo_loss_fn, argnums=diff, has_aux=True)(
        model,
        batch,
        zero_adv,
        _grpo_loss_config(prompt_ssl_coef=0.0),
        bounds_mask,
        jax.random.key(0),
    )
    assert all(np.all(np.asarray(x) == 0) for x in jax.tree.leaves(grad_off))

    # Now run real bucketed updates with prompt_ssl_coef > 0.0.
    base_before = _snapshot(model, BASE_PARAMS)
    policy_before = _snapshot(model, PolicyParam)
    policy_opt = _optimizer(model, PolicyParam, lr=5e-2)
    policy_opt_def, policy_opt_state = nnx.split(policy_opt)
    model_def, model_state = nnx.split(model)
    config = _grpo_loss_config(prompt_ssl_coef=1.0)

    losses = []
    rng_key = jax.random.key(1)
    token_metrics = {}
    for _ in range(4):
        (
            policy_opt_state,
            model_state,
            summary,
            token_metrics,
            rng_key,
        ) = multi_grpo_update_bucketed(
            policy_opt_def,
            policy_opt_state,
            model_def,
            model_state,
            rng_key,
            batch,
            config,
            steps=2,
            group_size=2,
        )
        losses.append(float(summary["prompt_ssl_loss"]))

    updated = nnx.merge(model_def, model_state)
    assert _any_changed(policy_before, _snapshot(updated, PolicyParam))
    assert not _any_changed(base_before, _snapshot(updated, BASE_PARAMS))
    assert losses[-1] < losses[0], f"expected SSL loss to decrease, got {losses}"
    assert token_metrics["prompt_ssl_loss"].shape == (BATCH, SEQ + 1)
    np.testing.assert_array_equal(
        token_metrics["prompt_ssl_loss"][:, : SEQ - 1][batch.policy_mask[:, :-1]],
        0.0,
    )
