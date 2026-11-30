"""Forcings that are not read from ICON's memory every sample step: the TOA insolation,
computed from the model time, and the static forcings, built once."""

import datetime

import numpy as np
import torch

from messe.common_utils.icon_data import OwnedCells
from messe.reconstructor_forecaster.icon_tokenizer import IconTokenizer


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


def static_forcings(
    names: list[str], tokenizer: IconTokenizer, icon_cells: OwnedCells, surface_height
) -> torch.Tensor:
    """Collective: (n_cells, columns) of the patch, the statics ``names`` in order (columns:
    `config.STATIC_COLUMNS`). ``surface_height``: ComIn array, e.g. the lowest level of
    ``domain.cells.hhl``."""
    device = icon_cells.idx.device
    lon, lat = tokenizer.mgrids[-1]["coords"].to(device).T
    build = {
        "orography": lambda: tokenizer.gather(icon_cells.read(surface_height)),
        "position": lambda: cell_position(lon, lat).float(),
        "orientation": lambda: tokenizer.per_cell(tokenizer.mgrids[0]["frame_direction"].to(device)),
    }
    return torch.cat([torch.empty(tokenizer.n_cells, 0, device=device), *(build[name]() for name in names)], dim=1)
