import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from forecasting_tools import BinaryQuestion, MultipleChoiceQuestion

from bot import GodParticleBot
from calibration import pooled_probability
from fit_calibration import fit
from pipeline import normalize_options, validate_cdf


def record(i):
    return dict(question_id=i, type="binary", status="resolved", prediction=.7,
                forecasted_at="2025-01-01T00:00:00Z", resolved_at="2025-02-01T00:00:00Z",
                outcome=i % 2)


class CalibrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_even_sample_pooling_through_bot(self):
        bot = GodParticleBot()
        samples = [.1, .5]
        # Median log odds is log(1/3), hence p = 1/4.
        with patch.dict("os.environ", {}, clear=True):
            binary = await bot._aggregate_predictions(samples, BinaryQuestion(question_text="Test"))
            self.assertAlmostEqual(binary, .25)
            options = ["yes", "no"]
            q = MultipleChoiceQuestion(question_text="Test", options=options)
            votes = [normalize_options({"yes": p, "no": 1-p}, options) for p in samples]
            mc = await bot._aggregate_predictions(votes, q)
            self.assertAlmostEqual(mc.predicted_options[0].probability, .25)
            with patch.dict("os.environ", {"MC_CALIBRATION_SLOPE": "0"}):
                mc = await bot._aggregate_predictions(votes, q)
                self.assertAlmostEqual(mc.predicted_options[0].probability, .5)

    def test_bad_coefficients(self):
        for kwargs in [dict(intercept=math.nan), dict(slope=math.inf)]:
            with self.assertRaises(ValueError):
                pooled_probability([.2], **kwargs)

    def test_offline_fit(self):
        rows = [record(i) for i in range(20)]
        result = fit(rows, kind="binary")
        self.assertTrue(.5 < pooled_probability([.7], **result) < .7)
        for row in rows:
            row.update(type="multiple_choice", prediction={"A": .7, "B": .3},
                       outcome="A" if row["outcome"] else "B")
        self.assertTrue(all(map(math.isfinite, fit(rows, kind="multiple_choice").values())))

    def test_rejects_open_closed_and_leaked_records(self):
        for changes in [dict(status="open"), dict(status="closed"), dict(resolved_at="2050-01-01T00:00:00Z"),
                        dict(forecasted_at="2025-03-01T00:00:00Z"), dict(outcome="annulled")]:
            with self.assertRaises(ValueError):
                fit([record(1), record(2) | changes], kind="binary")

    def test_grid_scaled_cdf_and_tail_boundaries(self):
        for n in (50, 200):
            q = SimpleNamespace(cdf_size=n+1, lower_bound=0, upper_bound=n,
                                open_lower_bound=True, open_upper_bound=True)
            low, high = .01/n, 40/n
            for first, step, last, valid in [
                (.001, low, .999, True), (.001, high, .999, True),
                (.001, low-1e-8, .999, False), (.001, high+1e-8, .999, False),
                (.000999, low, .999, False), (.001, low, .999001, False),
            ]:
                second = round(first+step, 12)
                ps = [first, second] + [second+(last-second)*i/(n-1) for i in range(1,n)]
                ps[-1] = last
                dist = Mock()
                dist.get_cdf.return_value = [SimpleNamespace(value=i, percentile=p) for i,p in enumerate(ps)]
                if valid:
                    validate_cdf(dist, q)
                else:
                    with self.assertRaises(ValueError):
                        validate_cdf(dist, q)
