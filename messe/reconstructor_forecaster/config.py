"""The settings of one RF run, read from a YAML file (``MESSE_RF_CONFIG``). Every key is
required and unknown keys are errors, so a file states a whole run and a typo stops it at
startup. Model times are in seconds; the trainer turns them into sample steps."""

from dataclasses import dataclass, fields

import yaml

POSITION_NAMES = ["cos_lat_cos_lon", "cos_lat_sin_lon", "sin_lat"]  # forcings.cell_position
ORIENTATION_NAMES = ["frame_north", "frame_east"]  # direction from the backbone cell's centre to its corner A
STATIC_COLUMNS = {"orography": ["orography"], "position": POSITION_NAMES, "orientation": ORIENTATION_NAMES}
ATTENTION_SCOPES = ("global", "local")


@dataclass(frozen=True)
class RunConfig:
    icon_var: str
    sample_seconds: float
    dry_run_seconds: float
    save_interval_seconds: float
    log_seconds: float


@dataclass(frozen=True)
class GridConfig:
    dir: str
    levels: list[int]
    latent_level: int
    ghost_rings: int

    def __post_init__(self):
        if self.ghost_rings not in (0, 1):
            raise ValueError(f"ghost_rings must be 0 or 1, not {self.ghost_rings}")


@dataclass(frozen=True)
class ForcingsConfig:
    icon_fields: list[str]
    insolation: bool
    statics: list[str]
    reconstructor: list[str]

    def __post_init__(self):
        if unknown := sorted(set(self.statics) - set(STATIC_COLUMNS)):
            raise ValueError(f"statics: not among {list(STATIC_COLUMNS)}: {unknown}")
        if unknown := sorted(set(self.reconstructor) - set(self.names)):
            raise ValueError(f"reconstructor: not among {self.names}: {unknown}")

    @property
    def names(self) -> list[str]:
        """Every forcing column, in order; the forecaster gets all of them."""
        static_columns = [column for static in self.statics for column in STATIC_COLUMNS[static]]
        return self.icon_fields + ["insolation"] * self.insolation + static_columns

    @property
    def reconstructor_columns(self) -> list[int]:
        return [self.names.index(name) for name in self.reconstructor]


@dataclass(frozen=True)
class BlocksConfig:
    att_dim: int
    n_head_channels: int
    hidden_dim: int
    embed_dim: int


@dataclass(frozen=True)
class TrainingConfig:
    grad_clip: float


@dataclass(frozen=True)
class ReconstructorConfig:
    n_blocks: int
    latent_channels: int
    inner_channels: int | None
    time_input: bool
    token_overlap_space: bool
    attention: str
    ema_decay: float
    lr: float
    lr_warmup_seconds: float

    def __post_init__(self):
        if self.attention not in ATTENTION_SCOPES:
            raise ValueError(f"attention must be one of {ATTENTION_SCOPES}, not {self.attention}")


@dataclass(frozen=True)
class ForecasterConfig:
    n_blocks: int
    n_context: int
    token_len_time: int
    token_overlap_space: bool
    attention: str
    lr: float
    lr_warmup_seconds: float  # linear ramp from the first update
    replay_seconds: float  # latents kept, as model time back to back; 0 = off
    replay_skip_seconds: float
    replay_batch: int
    replay_span_seconds: float  # span the kept chunks are spread over in the end
    replay_span_start_seconds: float  # after the dry run, the span starts to grow from replay_seconds
    replay_span_warmup_seconds: float  # linear growth to replay_span_seconds
    memory_seconds: float  # 0 = no key/value memory
    memory_skip_seconds: float
    memory_topk: int
    memory_gate_lr: float
    memory_gate_lr_warmup_seconds: float  # linear ramp from the first update that reads the memory
    memory_initial_seconds: float  # span read by the first update that reads the memory
    memory_span_warmup_seconds: float  # linear ramp of the span from there to memory_seconds

    def __post_init__(self):
        if self.attention not in ATTENTION_SCOPES:
            raise ValueError(f"attention must be one of {ATTENTION_SCOPES}, not {self.attention}")
        if self.replay_span_seconds < self.replay_seconds:
            raise ValueError(f"replay_span_seconds must be >= replay_seconds = {self.replay_seconds:g}, not {self.replay_span_seconds:g}")
        initial, full = self.memory_initial_seconds, self.memory_seconds
        if not (0 < initial <= full or initial == full == 0):
            raise ValueError(f"memory_initial_seconds must be in (0, memory_seconds = {full:g}], not {initial:g}")
        if initial < full and not self.memory_span_warmup_seconds:
            raise ValueError("memory_span_warmup_seconds must be > 0 when memory_initial_seconds < memory_seconds")


@dataclass(frozen=True)
class Config:
    run: RunConfig
    grid: GridConfig
    forcings: ForcingsConfig
    blocks: BlocksConfig
    training: TrainingConfig
    reconstructor: ReconstructorConfig
    forecaster: ForecasterConfig


def _section(cls, values: dict, name: str):
    """``cls`` from a mapping with exactly its keys. YAML reads ``1e-3`` as a string."""
    types = {field.name: field.type for field in fields(cls)}
    unknown, missing = sorted(set(values) - set(types)), sorted(set(types) - set(values))
    if unknown or missing:
        raise ValueError(f"{name}: unknown keys {unknown}, missing keys {missing}")
    try:
        return cls(**{key: float(value) if types[key] is float else value for key, value in values.items()})
    except ValueError as error:
        raise ValueError(f"{name}.{error}") from None


def load_config(path: str) -> Config:
    with open(path) as file:
        raw = yaml.safe_load(file)
    sections = {field.name: field.type for field in fields(Config)}
    unknown, missing = sorted(set(raw) - set(sections)), sorted(set(sections) - set(raw))
    if unknown or missing:
        raise ValueError(f"{path}: unknown sections {unknown}, missing sections {missing}")
    return Config(**{name: _section(cls, raw[name], name) for name, cls in sections.items()})
