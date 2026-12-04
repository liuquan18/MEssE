"""The forcings of a patch, one column each, per cell: ICON's fields of the sample step, the TOA insolation
of a model time, and the statics (`config.STATIC_FORCINGS`). Each column is normalized by one mean/std
over the globe, fixed at the first training step."""

import datetime

import numpy as np
import torch
from fieldspacenn.src.data.normalizer import MeanStdNormalizer

from messe.reconstructor_forecaster.config import ForcingsConfig
from messe.reconstructor_forecaster.icon_tokenizer import ForcingLevels, IconTokenizer


def toa_insolation(unix_seconds: float, lon: torch.Tensor, lat: torch.Tensor, tsi: float = 1361.0) -> torch.Tensor:
    """TOA incoming shortwave [W/m2] at cell centres ``lon``/``lat`` [radian]: ICON AES's
    ``rsdt0 * cosmu0``, with declination, equation of time and Earth-Sun distance from
    Spencer (1971), accurate to a few W/m2."""
    time = datetime.datetime.fromtimestamp(unix_seconds, tz=datetime.UTC)
    start = datetime.datetime(time.year, 1, 1, tzinfo=time.tzinfo)
    year_days = (datetime.datetime(time.year + 1, 1, 1, tzinfo=time.tzinfo) - start).days
    day = (time - start).total_seconds() / 86400.0
    g = 2 * np.pi * day / year_days
    declination = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
                   + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    equation_of_time_minutes = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                                         - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    distance_factor = (1.000110 + 0.034221 * np.cos(g) + 0.001280 * np.sin(g)
                       + 0.000719 * np.cos(2 * g) + 0.000077 * np.sin(2 * g))  # (r0/r)^2
    utc_minutes = (day % 1.0) * 1440.0
    hour_angle = (utc_minutes + equation_of_time_minutes) / 1440.0 * 2 * np.pi + lon - np.pi
    cos_zenith = torch.sin(lat) * np.sin(declination) + torch.cos(lat) * np.cos(declination) * torch.cos(hour_angle)
    return tsi * distance_factor * cos_zenith.clamp(min=0)


def cell_position(lon: torch.Tensor, lat: torch.Tensor) -> torch.Tensor:
    """(n, 3) unit vectors on the sphere: position without a dateline or pole singularity."""
    return torch.stack([torch.cos(lat) * torch.cos(lon), torch.cos(lat) * torch.sin(lon), torch.sin(lat)], dim=1)


def static_forcings(tokenizer: IconTokenizer, surface_height: torch.Tensor) -> torch.Tensor:
    """Collective: (n_cells, 6) of the patch: ICON's surface height, the position, and the direction from
    the backbone cell's centre to its corner A. ``surface_height``: (n_owned, 1) of the owned ICON cells,
    the lowest level of ``domain.cells.hhl``."""
    device = surface_height.device
    lon, lat = tokenizer.mgrids[-1]["coords"].to(device).T
    orientation = tokenizer.per_cell(tokenizer.mgrids[0]["frame_direction"].to(device))
    return torch.cat([tokenizer.gather(surface_height), cell_position(lon, lat).float(), orientation], dim=1)


def global_mean_std(comm, rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Collective: the mean and std of every column over the ``rows`` of all ranks."""
    rows = rows.double()
    sums = torch.stack([rows.sum(dim=0), rows.square().sum(dim=0)]).cpu().numpy()
    total = np.empty_like(sums)
    comm.Allreduce(sums, total)
    mean, mean_square = torch.from_numpy(total).to(rows.device) / comm.allreduce(len(rows))
    return mean.float(), (mean_square - mean**2).clamp(min=1e-12).sqrt().float()


class Forcings:
    """The forcing columns of ``tokenizer``'s patch (``config.names``) and their normalization."""

    def __init__(self, config: ForcingsConfig, comm, tokenizer: IconTokenizer, surface_height: torch.Tensor):
        """Collective. ``surface_height``: as for `static_forcings`."""
        self.names, self.comm, self.tokenizer = config.names, comm, tokenizer
        self.lon, self.lat = tokenizer.mgrids[-1]["coords"].to(surface_height.device).T
        self.static = static_forcings(tokenizer, surface_height)
        self.mean = self.std = None  # per column, fixed by `fit`

    @property
    def fitted(self) -> bool:
        return self.mean is not None

    def columns(self, seconds: float, icon_fields: torch.Tensor) -> torch.Tensor:
        """(n_cells, n_forcings) at ``seconds``. ``icon_fields``, ICON's own (n_cells, k), are only known now."""
        insolation = toa_insolation(seconds, self.lon, self.lat)[:, None]
        return torch.cat([icon_fields, insolation, self.static], dim=1)

    def fit(self, columns: torch.Tensor) -> None:
        """Collective: one mean/std per column over the globe, from the patches' own cells."""
        self.mean, self.std = global_mean_std(self.comm, columns[: self.tokenizer.n_owned_cells])
        if flat := [name for name, m, s in zip(self.names, self.mean.tolist(), self.std.tolist()) if s <= 1e-6 * (1 + abs(m))]:
            raise RuntimeError(f"forcings without spread over the globe, read wrongly? {flat}; {self.summary()}")

    def levels(self, seconds: float, icon_fields: torch.Tensor) -> ForcingLevels:
        """The normalized columns at ``seconds``, as means over each zoom's cells."""
        normalizer = MeanStdNormalizer({"mean": self.mean, "std": self.std}, {})
        return self.tokenizer.means(normalizer.normalize(self.columns(seconds, icon_fields)))

    def summary(self) -> str:
        columns = zip(self.names, self.mean.tolist(), self.std.tolist(), strict=True)
        return "forcings (mean±std over all cells): " + " ".join(f"{n}={m:.4g}±{s:.4g}" for n, m, s in columns)

    def state_dict(self) -> dict:
        """The names and normalization of the columns; mean and std are None before `fit`."""
        return {"forcings": self.names, "forcing_mean": self.mean, "forcing_std": self.std}

    def load_state_dict(self, state: dict) -> None:
        if state["forcings"] != self.names:
            raise RuntimeError(f"the state has the forcings {state['forcings']}, the config {self.names}")
        self.mean, self.std = state["forcing_mean"], state["forcing_std"]
