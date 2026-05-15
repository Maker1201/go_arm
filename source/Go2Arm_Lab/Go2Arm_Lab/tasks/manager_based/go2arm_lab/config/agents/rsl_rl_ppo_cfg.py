from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from isaaclab_rl.rsl_rl.rl_cfg import RslRlMLPModelCfg

from dataclasses import MISSING
from typing import Literal
from isaaclab.utils import configclass


@configclass
class Go2ArmExtraCfg:
    """Extra algorithm configuration for Go2Arm (not passed to stock PPO)."""

    dagger_update_freq: int = MISSING
    """The frequency of dagger update."""

    priv_reg_coef_schedual: list = MISSING
    """The schedule of the privileged regularization coefficient."""

    mixing_schedule: list = MISSING
    """The schedule of the mixing coefficient."""

    eps: float = MISSING
    """The epsilon value for numerical stability."""


@configclass
class Go2ArmRslRlPpoActorCriticCfg(RslRlMLPModelCfg):
    """Configuration for the Go2Arm actor/critic models.

    Inherits from RslRlMLPModelCfg (rsl-rl >= 4.0.0).  Legacy custom fields
    below are stripped by Go2ArmMLPModel before reaching MLPModel.__init__.
    """

    activation_out: str = MISSING
    """The activation function for the output layer (legacy, stripped by wrapper)."""

    leg_control_head_hidden_dims: list[int] = MISSING
    """Hidden dimensions of the leg control head network (legacy)."""

    arm_control_head_hidden_dims: list[int] = MISSING
    """Hidden dimensions of the arm control head network (legacy)."""

    critic_leg_control_head_hidden_dims: list[int] = MISSING
    """Hidden dimensions of the critic leg control head network (legacy)."""

    critic_arm_control_head_hidden_dims: list[int] = MISSING
    """Hidden dimensions of the critic arm control head network (legacy)."""

    priv_encoder_dims: list[int] = MISSING
    """Dimensions of the privileged encoder network (legacy)."""

    num_leg_actions: int = MISSING
    """Number of leg actions (legacy)."""

    num_arm_actions: int = MISSING
    """Number of arm actions (legacy)."""

    init_noise_std: float = MISSING
    """Initial noise standard deviation (migrated to distribution_cfg by deprecation handler)."""

    stochastic: bool = True
    """Whether the model output is stochastic (migrated to distribution_cfg by deprecation handler)."""

    noise_std_type: Literal["scalar", "log"] = "scalar"
    """Type of noise standard deviation (migrated to distribution_cfg by deprecation handler)."""

    state_dependent_std: bool = False
    """Whether to use state-dependent standard deviation (migrated to distribution_cfg by deprecation handler)."""


@configclass
class Go2ArmRslRlPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
    """Go2Arm PPO algorithm config (uses standard RslRlPpoAlgorithmCfg fields only)."""


@configclass
class Go2ArmRslRlOnPolicyRunnerCfg(RslRlOnPolicyRunnerCfg):
    actor: Go2ArmRslRlPpoActorCriticCfg = MISSING
    """The actor configuration."""

    critic: Go2ArmRslRlPpoActorCriticCfg = MISSING
    """The critic configuration."""

    algorithm: Go2ArmRslRlPpoAlgorithmCfg = MISSING
    """The algorithm configuration."""

    extra_cfg: Go2ArmExtraCfg = Go2ArmExtraCfg()
    """Extra Go2Arm-specific parameters stored at runner level (not passed to PPO)."""


@configclass
class Go2ArmFlatPPORunnerCfg(Go2ArmRslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 15000
    save_interval = 1000
    experiment_name = "unitree_Go2arm_flat"
    empirical_normalization = False
    actor = Go2ArmRslRlPpoActorCriticCfg(
        class_name="Go2Arm_Lab.models.Go2ArmMLPModel",
        hidden_dims=[256],
        activation="elu",
        init_noise_std=1.0,
        activation_out="elu",
        leg_control_head_hidden_dims=[256, 128],
        arm_control_head_hidden_dims=[256, 128],
        critic_leg_control_head_hidden_dims=[256, 128, 64],
        critic_arm_control_head_hidden_dims=[256, 128, 64],
        priv_encoder_dims=[32, 18],
        num_leg_actions=12,
        num_arm_actions=6,
    )
    critic = Go2ArmRslRlPpoActorCriticCfg(
        class_name="Go2Arm_Lab.models.Go2ArmMLPModel",
        hidden_dims=[256],
        activation="elu",
        init_noise_std=1.0,
        activation_out="elu",
        leg_control_head_hidden_dims=[256, 128, 64],
        arm_control_head_hidden_dims=[256, 128, 64],
        critic_leg_control_head_hidden_dims=[256, 128, 64],
        critic_arm_control_head_hidden_dims=[256, 128, 64],
        priv_encoder_dims=[32, 18],
        num_leg_actions=12,
        num_arm_actions=6,
    )

    algorithm = Go2ArmRslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )

    extra_cfg = Go2ArmExtraCfg(
        dagger_update_freq=20,
        priv_reg_coef_schedual=[0, 0.1, 1500, 5000],
        mixing_schedule=[1.0, 0, 4000],
        eps=1e-5,
    )


@configclass
class Go2ArmRoughPPORunnerCfg(Go2ArmRslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 10000
    save_interval = 500
    experiment_name = "unitree_Go2arm_rough"
    empirical_normalization = False
    actor = Go2ArmRslRlPpoActorCriticCfg(
        class_name="Go2Arm_Lab.models.Go2ArmMLPModel",
        hidden_dims=[256],
        activation="elu",
        init_noise_std=1.0,
        activation_out="elu",
        leg_control_head_hidden_dims=[256, 128],
        arm_control_head_hidden_dims=[256, 128],
        critic_leg_control_head_hidden_dims=[256, 128, 64],
        critic_arm_control_head_hidden_dims=[256, 128, 64],
        priv_encoder_dims=[32, 18],
        num_leg_actions=12,
        num_arm_actions=6,
    )
    critic = Go2ArmRslRlPpoActorCriticCfg(
        class_name="Go2Arm_Lab.models.Go2ArmMLPModel",
        hidden_dims=[256],
        activation="elu",
        init_noise_std=1.0,
        activation_out="elu",
        leg_control_head_hidden_dims=[256, 128, 64],
        arm_control_head_hidden_dims=[256, 128, 64],
        critic_leg_control_head_hidden_dims=[256, 128, 64],
        critic_arm_control_head_hidden_dims=[256, 128, 64],
        priv_encoder_dims=[32, 18],
        num_leg_actions=12,
        num_arm_actions=6,
    )

    algorithm = Go2ArmRslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )

    extra_cfg = Go2ArmExtraCfg(
        dagger_update_freq=20,
        priv_reg_coef_schedual=[0, 0.1, 1500, 4000],
        mixing_schedule=[1.0, 0, 3000],
        eps=1e-5,
    )
