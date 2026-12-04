"""The settings of an RF run, read from a YAML file (``MESSE_RF_CONFIG``). Every key is required and unknown
keys are errors, so a typo stops the run at startup. Model times are in seconds; `sample_steps` turns them
into sample steps once ICON's time step has fixed the sample interval."""

from dataclasses import dataclass, fields

import yaml

STATIC_FORCINGS = ["orography", "cos_lat_cos_lon", "cos_lat_sin_lon", "sin_lat", "frame_north", "frame_east"]


def sample_steps(seconds: float, sample_seconds: float) -> int:
    """Whole sample steps in ``seconds``."""
    return int(seconds // sample_seconds)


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


@dataclass(frozen=True)
class ForcingsConfig:
    icon_fields: list[str]

    @property
    def names(self) -> list[str]:
        """Every forcing column, in order: ICON's fields, the TOA insolation, the statics."""
        return [*self.icon_fields, "insolation", *STATIC_FORCINGS]

    @property
    def reconstructor_columns(self) -> list[int]:
        """Every column but the insolation: a clock made the reconstructor's r8 fail at some hours (job 28418236)."""
        return [column for column, name in enumerate(self.names) if name != "insolation"]


@dataclass(frozen=True)
class BlocksConfig:
    att_dim: int
    n_head_channels: int  # channels per attention head
    hidden_dim: int
    embed_dim: int

    @property
    def heads(self) -> int:
        return self.att_dim // self.n_head_channels


@dataclass(frozen=True)
class TrainingConfig:
    grad_clip: float


@dataclass(frozen=True)
class ReconstructorConfig:
    n_blocks: int
    latent_channels: int
    inner_channels: int
    ema_decay: float
    lr: float
    lr_warmup_seconds: float


@dataclass(frozen=True)
class ForecasterConfig:
    n_blocks: int
    n_context: int
    lr: float
    lr_warmup_seconds: float


@dataclass(frozen=True)
class ReplayConfig:
    seconds: float
    skip_seconds: float
    batch: int
    span_seconds: float
    span_start_seconds: float
    span_warmup_seconds: float

    def __post_init__(self):
        if self.span_seconds < self.seconds:
            raise ValueError(f"span_seconds must be >= seconds = {self.seconds:g}, not {self.span_seconds:g}")


@dataclass(frozen=True)
class MemoryConfig:
    seconds: float
    skip_seconds: float
    topk: int
    gate_lr: float
    gate_lr_warmup_seconds: float
    initial_seconds: float
    span_warmup_seconds: float

    def __post_init__(self):
        if not 0 < self.initial_seconds <= self.seconds:
            raise ValueError(f"initial_seconds must be in (0, seconds = {self.seconds:g}], not {self.initial_seconds:g}")


@dataclass(frozen=True)
class Config:
    run: RunConfig
    grid: GridConfig
    forcings: ForcingsConfig
    blocks: BlocksConfig
    training: TrainingConfig
    reconstructor: ReconstructorConfig
    forecaster: ForecasterConfig
    replay: ReplayConfig
    memory: MemoryConfig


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
