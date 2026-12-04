"""DCPA v6 Brain-Native Architecture — Loop Hybrid + Shared EpisodicSlotBank + Unified Surprise."""

from dcpa.interfaces import (
    DCPAV6Config,
    DCPAV6StreamState,
    DeltaNetState,
    EpisodicBankState,
    PatcherStreamState,
    PluginExpertPack,
    SlidingWindowState,
    StaticGridBatch,
)
from dcpa.model_v6 import (
    DCPAModelV6,
    DCPAV6ForwardOutput,
    sample_aux_exit_for_step,
    sample_loop_steps_for_step,
)
from dcpa.sleep_v6 import (
    AwakeEpisode,
    SleepConsolidationReport,
    SleepReplayRing,
    load_plugin_pack_safetensors,
    save_plugin_pack_safetensors,
    train_v6_sleep_plugin,
)

__all__ = [
    "DCPAV6Config",
    "DCPAV6StreamState",
    "DeltaNetState",
    "EpisodicBankState",
    "PatcherStreamState",
    "PluginExpertPack",
    "SlidingWindowState",
    "StaticGridBatch",
    "DCPAModelV6",
    "DCPAV6ForwardOutput",
    "sample_loop_steps_for_step",
    "sample_aux_exit_for_step",
    "AwakeEpisode",
    "SleepConsolidationReport",
    "SleepReplayRing",
    "train_v6_sleep_plugin",
    "save_plugin_pack_safetensors",
    "load_plugin_pack_safetensors",
]
