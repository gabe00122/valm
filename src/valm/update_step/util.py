import jax
from jax import numpy as jnp


def summery_stats(
    values: jax.Array, where: jax.Array | None = None
) -> dict[str, jax.Array]:
    return {
        "mean": jnp.mean(values, where=where),
        "std": jnp.std(values, where=where),
        "min": jnp.min(values, initial=1000, where=where),
        "max": jnp.max(values, initial=-1000, where=where),
    }


def prompt_ssl_loss(
    log_prob: jax.Array,
    rollout_policy_mask: jax.Array,
    bounds_mask: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Next-token NLL over in-bounds prompt (non-policy) tokens.

    ``log_prob[:, t]`` scores ``context[:, t + 1]``, so a prompt transition is
    valid when ``rollout_policy_mask[:, t]`` is False and ``t + 1 < context_length``
    (``bounds_mask[:, 1:]``).
    """
    prompt_mask = ~jnp.asarray(rollout_policy_mask)[:, :-1] & bounds_mask[:, 1:]
    per_token_loss = jnp.where(prompt_mask, -log_prob, 0.0)
    prompt_count = jnp.sum(prompt_mask)
    mean_loss = jnp.where(
        prompt_count > 0,
        jnp.sum(per_token_loss) / jnp.maximum(prompt_count, 1),
        0.0,
    )
    return mean_loss, per_token_loss, prompt_mask
