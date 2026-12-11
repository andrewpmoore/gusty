from datetime import datetime, timedelta
import unittest
from unittest.mock import patch

import numpy as np
import xarray as xr

import dwd_icon
import fetch_weather_data as weather


CYCLE = datetime(2026, 12, 11, 6)


def field(values, units, start=0, end=0, grid="grid"):
    return dwd_icon.Field(np.asarray(values, dtype=float), grid, units, start, end)


def target_grid():
    return xr.DataArray(
        np.full((2, 2), 280.0),
        dims=("latitude", "longitude"),
        coords={"latitude": [53.75, 0.0], "longitude": [-1.5, 150.0]},
    )


class IconForecastTest(unittest.TestCase):
    def test_url_and_missing_http_step(self):
        with patch("dwd_icon.requests.get") as get:
            get.return_value.status_code = 404
            self.assertIsNone(dwd_icon.download_field("T_2M", CYCLE, 3))
            self.assertTrue(get.call_args.args[0].endswith(
                "/p/T_2M/r/2026-12-11T06%3A00/s/PT003H00M.grib2"
            ))

    def test_fallback_keeps_valid_time_and_supplements_on_same_cycle(self):
        older = CYCLE - timedelta(hours=6)

        def download(parameter, cycle, hour):
            if cycle == CYCLE:
                self.assertEqual((parameter, hour), ("T_2M", 3))
                return None
            self.assertEqual(cycle, older)
            if parameter == "CLAT":
                self.assertEqual(hour, 0)
                return field([53.75], "Degree N")
            if parameter == "CLON":
                self.assertEqual(hour, 0)
                return field([-1.5], "Degree E")
            if parameter == "TOT_PREC":
                return field([4 if hour == 9 else 1], "kg m**-2", end=hour)
            self.assertEqual(hour, 9)
            return {"T_2M": field([275], "K"), "WW": field([61], "Numeric")}.get(parameter)

        with patch("dwd_icon.download_field", side_effect=download):
            result = dwd_icon.IconForecast().fetch(CYCLE, 3, target_grid())
        self.assertEqual(float(result["temperature"][0, 0]), 275)
        self.assertTrue(np.isnan(result["temperature"][1, 1]))
        self.assertEqual(float(result["weather_code"][0, 0]), 61)
        self.assertEqual(float(result["precipitation"][0, 0]), 3)
        self.assertNotIn("cloud_cover", result)

    def test_missing_prior_accumulation_is_not_reported_as_three_hours(self):
        def download(parameter, cycle, hour):
            return {
                "CLAT": field([53.75], "Degree N"),
                "CLON": field([-1.5], "Degree E"),
                "T_2M": field([275], "K"),
                "TOT_PREC": field([5], "kg m**-2", end=6) if hour == 6 else None,
            }.get(parameter)
        with patch("dwd_icon.download_field", side_effect=download):
            result = dwd_icon.IconForecast().fetch(CYCLE, 6, target_grid())
        self.assertIn("temperature", result)
        self.assertNotIn("precipitation", result)

    def test_wrong_grid_omits_only_the_affected_supplement(self):
        values = {
            "CLAT": field([53.75], "Degree N"),
            "CLON": field([-1.5], "Degree E"),
            "T_2M": field([275], "K"),
            "WW": field([61], "Numeric", grid="other"),
        }
        with patch("dwd_icon.download_field", side_effect=lambda p, *_: values.get(p)):
            result = dwd_icon.IconForecast().fetch(CYCLE, 0, target_grid())
        self.assertIn("temperature", result)
        self.assertNotIn("weather_code", result)

    def test_missing_icon_keeps_gfs_fallback_and_writes_no_icon_tile(self):
        dataset = target_grid().to_dataset(name="t2m")
        with (
            patch.object(weather, "ACTIVE_MODEL_PROVIDER", "icon"),
            patch.object(weather.cfgrib, "open_datasets", return_value=[dataset]),
            patch.object(weather.ICON_FORECAST, "fetch", return_value={}),
            patch.object(weather, "write_model_provider_hour") as write,
        ):
            low, high, models, providers = weather.process_multi_model_variance(
                "20261211", "06", 3, "gfs.grib2"
            )
        self.assertEqual(set(models), {"gfs"})
        self.assertEqual(providers, {})
        xr.testing.assert_identical(low, high)
        write.assert_not_called()


if __name__ == "__main__":
    unittest.main()
