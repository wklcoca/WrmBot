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
from .bcv1 import (
    BCV1_MODEL_CONFIG_VERSION,
    BELIEF_CHANNELS,
    PREVIOUS_ACTION_FEATURES,
    TBPTT_STEPS,
    BCV1Model,
    BCV1Sequence,
    BCV1SequenceBatch,
    BCV1StepResult,
    bcv1_forward,
    bcv1_forward_chunked,
    bcv1_loss,
    bcv1_parameter_sha256,
    bcv1_train_step,
    build_bcv1_sequence,
    collate_bcv1_sequences,
    encode_previous_action,
    initial_belief_grid,
    load_bcv1_checkpoint,
    save_bcv1_checkpoint,
    tensorize_observation_record,
    update_belief_grid,
)
from .policy_v1 import BCV1Policy
from .generation import (
    GenerationError,
    LoadedGeneration,
    LoadedPlanGeneration,
    commit_plan_generation,
    initialize_run,
    load_generation,
    load_plan_generation,
    resume_generation,
    resume_plan_generation,
    stage_plan_generation,
    write_generation,
)
from .sequence import (
    BCV1_SEQUENCE_SAMPLING_V2,
    ExcludedSequencePerspective,
    SequenceSamplingProtocol,
    SequencePerspective,
    SequencePlan,
    SequenceSample,
    SequenceTrainingSampler,
    SequenceValidationReader,
    canonical_json_bytes,
)

__all__ = [
    "BCBatch", "BCLoss", "CandidateBCModel", "TensorizationError",
    "BCV0_MODEL_CONFIG_VERSION", "LOSS_WEIGHTS", "BCV0Model", "BCV0StepResult", "EpochPlan", "SampleKey", "TrainingSampler", "bcv0_loss", "bcv0_train_step", "collate_examples", "load_checkpoint", "save_checkpoint", "select_plan", "strict_train_step", "strict_train_loop", "train_step",
    "tensorize_record", "tensorize_rule_input", "rule_input_record", "BCPolicy",
    "BCV1_MODEL_CONFIG_VERSION", "BELIEF_CHANNELS", "PREVIOUS_ACTION_FEATURES",
    "TBPTT_STEPS", "BCV1Model", "BCV1Sequence", "BCV1SequenceBatch",
    "BCV1StepResult", "bcv1_forward", "bcv1_forward_chunked", "bcv1_loss",
    "bcv1_parameter_sha256", "bcv1_train_step", "build_bcv1_sequence",
    "collate_bcv1_sequences", "encode_previous_action", "initial_belief_grid",
    "load_bcv1_checkpoint", "save_bcv1_checkpoint",
    "tensorize_observation_record", "update_belief_grid", "BCV1Policy",
    "GenerationError", "LoadedGeneration", "LoadedPlanGeneration",
    "commit_plan_generation", "initialize_run", "load_generation",
    "load_plan_generation", "resume_generation", "resume_plan_generation",
    "stage_plan_generation", "write_generation",
    "ExcludedSequencePerspective", "SequencePerspective", "SequencePlan",
    "SequenceSample", "SequenceSamplingProtocol", "BCV1_SEQUENCE_SAMPLING_V2",
    "SequenceTrainingSampler", "SequenceValidationReader",
    "canonical_json_bytes",
]
