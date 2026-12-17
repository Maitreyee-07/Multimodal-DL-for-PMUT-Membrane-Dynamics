import unittest

import numpy as np

from run_experiment_4 import forecast_statistics


class ForecastStatisticsTest(unittest.TestCase):
    def test_future_samples_cannot_change_forecast_features(self):
        time = np.arange(-60.0, 0.0)
        amplitude = 10.0 + 0.1 * (time + 60.0)
        original = forecast_statistics(time, amplitude)
        later_time = time.copy()
        later_time[30:] += 0.2
        later_amplitude = amplitude.copy()
        later_amplitude[30:] += 10.0
        revised = forecast_statistics(later_time, later_amplitude)

        for key in ("First_Half_Mean", "First_Half_Std", "First_Half_Drift_Slope", "Forecast_Cutoff_s"):
            self.assertEqual(original[key], revised[key])
        self.assertAlmostEqual(original["First_Half_Drift_Slope"], 0.1)
        self.assertNotEqual(original["Second_Half_Mean"], revised["Second_Half_Mean"])


if __name__ == "__main__":
    unittest.main()
