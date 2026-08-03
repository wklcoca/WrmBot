"""Optional offline learning helpers.

The dependency-free rule package never imports this module.  Install the
project's optional ML dependencies before importing it.
"""

from .bc import (
    BCBatch,
    BCLoss,
    CandidateBCModel,
    TensorizationError,
    collate_examples,
    load_checkpoint,
    save_checkpoint,
    select_plan,
    strict_train_step,
    strict_train_loop,
    train_step,
    tensorize_record,
    tensorize_rule_input,
    rule_input_record,
)
from .data import EpochPlan, SampleKey, TrainingSampler
from .bcv0 import (
    BCV0_MODEL_CONFIG_VERSION,
    LOSS_WEIGHTS,
    BCV0Model,
    BCV0StepResult,
    bcv0_loss,
    bcv0_train_step,
)
from .policy import BCPolicy

__all__ = [
    "BCBatch", "BCLoss", "CandidateBCModel", "TensorizationError",
    "BCV0_MODEL_CONFIG_VERSION", "LOSS_WEIGHTS", "BCV0Model", "BCV0StepResult", "EpochPlan", "SampleKey", "TrainingSampler", "bcv0_loss", "bcv0_train_step", "collate_examples", "load_checkpoint", "save_checkpoint", "select_plan", "strict_train_step", "strict_train_loop", "train_step",
    "tensorize_record", "tensorize_rule_input", "rule_input_record", "BCPolicy",
]
