"""Read DWD's native ICON-EU forecast fields onto a regular forecast grid."""

from dataclasses import dataclass
from datetime import datetime, timedelta
from urllib.parse import quote

import eccodes
import numpy as np
import requests
from scipy.spatial import cKDTree
import xarray as xr


BASE_URL = "https://opendata.dwd.de/weather/nwp/v1/m/icon-eu"
# The native cells are about 6.5 km apart. Limit nearest-neighbour sampling
# to the vicinity of the mesh so ICON never fills the global GFS grid.
MAX_DISTANCE_KM = 8
MAX_CHORD = 2 * np.sin(MAX_DISTANCE_KM / (2 * 6371.0))


@dataclass
class Field:
    values: np.ndarray
    grid_id: str
    units: str
    start: int
    end: int


def field_url(parameter, cycle, hour):
    run = quote(cycle.strftime("%Y-%m-%dT%H:00"), safe="")
    return f"{BASE_URL}/p/{parameter}/r/{run}/s/PT{hour:03d}H00M.grib2"


def download_field(parameter, cycle, hour):
    url = field_url(parameter, cycle, hour)
    response = requests.get(url, timeout=(10, 30))
    if response.status_code == 404:
        return None
    response.raise_for_status()
    message = eccodes.codes_new_from_message(response.content)
    try:
        grid_id = eccodes.codes_get_string(message, "uuidOfHGrid")
        if not grid_id or not grid_id.strip("0-"):
            raise ValueError("missing ICON grid UUID")
        valid_time = cycle + timedelta(hours=hour)
        if (eccodes.codes_get_long(message, "validityDate"),
                eccodes.codes_get_long(message, "validityTime")) != (
                    int(valid_time.strftime("%Y%m%d")), valid_time.hour * 100):
            raise ValueError("ICON valid time does not match the requested forecast")
        values = eccodes.codes_get_values(message)
        if eccodes.codes_get_long(message, "bitmapPresent"):
            missing = eccodes.codes_get_double(message, "missingValue")
            values[values == missing] = np.nan
        return Field(
            values, grid_id, eccodes.codes_get_string(message, "units"),
            eccodes.codes_get_long(message, "startStep"),
            eccodes.codes_get_long(message, "endStep"),
        )
    finally:
        eccodes.codes_release(message)


def _cartesian(lat, lon):
    cos_lat = np.cos(lat)
    return np.column_stack((cos_lat * np.cos(lon), cos_lat * np.sin(lon), np.sin(lat)))


def _coordinate_radians(field, degree_unit):
    units = field.units.strip().lower()
    if units == degree_unit:
        return np.deg2rad(field.values)
    if units in ("rad", "radian", "radians"):
        return field.values
    raise ValueError(f"unexpected ICON coordinate units: {field.units}")


class IconGrid:
    """Cache one native grid mapping across hours and all fields."""
    def __init__(self):
        self.key = None

    def prepare(self, field, cycle, target):
        lat, lon = target.latitude.values, target.longitude.values
        key = (field.grid_id, field.values.size, tuple(lat), tuple(lon))
        if self.key == key:
            return
        clat = download_field("CLAT", cycle, 0)
        clon = download_field("CLON", cycle, 0)
        for coordinate in (clat, clon):
            if coordinate is None or coordinate.grid_id != field.grid_id or (
                    coordinate.values.shape != field.values.shape):
                raise ValueError("ICON mesh coordinates do not match forecast field")
        # Validate units from GRIB before projecting coordinates to the unit sphere.
        native_lat = _coordinate_radians(clat, "degree n")
        native_lon = _coordinate_radians(clon, "degree e")
        if (not np.all(np.isfinite(native_lat)) or not np.all(np.isfinite(native_lon))
                or np.max(np.abs(native_lat)) > np.pi / 2
                or np.max(np.abs(native_lon)) > 2 * np.pi):
            raise ValueError("invalid ICON mesh coordinates")
        lon_grid, lat_grid = np.meshgrid(np.deg2rad(lon), np.deg2rad(lat))
        tree = cKDTree(_cartesian(native_lat, native_lon))
        distance, index = tree.query(
            _cartesian(lat_grid.ravel(), lon_grid.ravel()),
            distance_upper_bound=MAX_CHORD,
        )
        self.coverage = np.isfinite(distance)
        self.index = index[self.coverage]
        self.key = key

    def align(self, field, target):
        if (field.grid_id, field.values.size) != self.key[:2]:
            raise ValueError("ICON field grid changed within a forecast hour")
        lat, lon = target.latitude, target.longitude
        values = np.full(lat.size * lon.size, np.nan, dtype=np.float32)
        values[self.coverage] = field.values[self.index]
        return xr.DataArray(
            values.reshape(lat.size, lon.size), coords={"latitude": lat, "longitude": lon},
            dims=("latitude", "longitude"), attrs={"units": field.units},
        ).transpose(*target.dims)


class IconForecast:
    """Use a single source cycle per valid time, including for accumulation."""
    def __init__(self):
        self.grid = IconGrid()
        self.previous = {}

    def fetch(self, cycle, hour, target, interval_hours=3):
        for offset in range(0, 25, 6):
            source_cycle = cycle - timedelta(hours=offset)
            source_hour = hour + offset
            if source_hour > 120:
                continue
            try:
                temperature = download_field("T_2M", source_cycle, source_hour)
                if temperature is None:
                    continue
                self.grid.prepare(temperature, source_cycle, target)
                fields = {"temperature": self.grid.align(temperature, target)}
                if not np.isfinite(fields["temperature"].values).any():
                    raise ValueError("ICON temperature has no data on the target grid")
            except (requests.RequestException, eccodes.GribInternalError, ValueError) as error:
                print(f"      ICON-EU temperature failed for {source_cycle} +{source_hour}h: {error}")
                continue

            for name, parameter in (
                ("cloud_cover", "CLCT"), ("precipitation", "TOT_PREC"),
                ("snowfall", "SNOW_GSP"), ("weather_code", "WW"),
            ):
                try:
                    # These fields describe an interval, not an instantaneous
                    # value at the reference time.
                    if hour == 0 and name in ("precipitation", "snowfall"):
                        continue
                    field = download_field(parameter, source_cycle, source_hour)
                    if field is None:
                        continue
                    result = self.grid.align(field, target)
                    if name in ("precipitation", "snowfall"):
                        result = self._interval(parameter, field, result, source_cycle,
                                                source_hour, interval_hours, target)
                    if result is not None:
                        fields[name] = result
                except (requests.RequestException, eccodes.GribInternalError, ValueError) as error:
                    print(f"      ICON-EU {parameter} failed for {source_cycle} +{source_hour}h: {error}")
            return fields
        print(f"      No DWD ICON-EU temperature for {cycle} +{hour}h")
        return {}

    def _interval(self, parameter, field, aligned, cycle, hour, interval_hours, target):
        key_now = (cycle, parameter, hour, field.grid_id)
        previous = self.previous.get(parameter)
        self.previous[parameter] = (key_now, field.start, aligned)
        start = hour - interval_hours
        if field.end != hour or field.start > start:
            return None  # Cannot report an incomplete interval as a full interval.
        if field.start == start:
            return aligned
        key = (cycle, parameter, start, field.grid_id)
        if previous is not None and previous[:2] == (key, field.start):
            before = previous[2]
        else:
            prior = download_field(parameter, cycle, start)
            if prior is None or prior.start != field.start or prior.end != start:
                return None
            before = self.grid.align(prior, target)
        result = (aligned - before).clip(min=0)
        result.attrs.update(aligned.attrs)
        return result
