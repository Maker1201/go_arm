"""Wrapper around rsl_rl MLPModel that accepts legacy custom fields."""

from rsl_rl.models import MLPModel

# Fields accepted by MLPModel.__init__ (rsl-rl >= 4.0.0)
_MLP_MODEL_PARAMS = {
    "obs",
    "obs_groups",
    "obs_set",
    "output_dim",
    "hidden_dims",
    "activation",
    "obs_normalization",
    "distribution_cfg",
}


class Go2ArmMLPModel(MLPModel):
    """MLPModel wrapper that silently discards legacy custom fields.

    The old local_rsl_rl ActorCritic accepted extra kwargs such as
    ``activation_out``, ``leg_control_head_hidden_dims``,
    ``priv_encoder_dims``, and others.  This wrapper strips them so the
    stock rsl_rl MLPModel can be used without config changes.
    """

    def __init__(self, *args, **kwargs):
        for key in list(kwargs.keys()):
            if key not in _MLP_MODEL_PARAMS:
                kwargs.pop(key)
        super().__init__(*args, **kwargs)
