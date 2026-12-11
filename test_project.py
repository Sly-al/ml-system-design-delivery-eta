import asyncio
import csv
import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

import numpy as np
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

from generate import DAY, HOUR, WarehouseHistory, features_at, generate, load_config, select_period, start_time
from replay import Rollout, cohort_quality
from service import create_app, export_compact, load_bundle
from train import calibration_radius, day_bootstrap, predict_hours, prediction_interval


class DataTests(unittest.TestCase):
    def test_historical_features_exclude_late_and_future_events(self):
        order = {"warehouse_id": "w1", "ingested_at": 1000, "distance_km": 100, "weather": "dry"}
        first = {
            "event_id": 1, "warehouse_id": "w1", "event_time": 700,
            "ingested_at": 800, "warehouse_load": 0.5,
        }
        late = dict(first, event_id=2, event_time=900, ingested_at=1100, warehouse_load=0.9)
        future = dict(first, event_id=3, event_time=1200, ingested_at=950, warehouse_load=0.7)
        other = dict(first, event_id=4, warehouse_id="w2", event_time=980, ingested_at=990)
        before = WarehouseHistory([first], max_age_hours=3)
        after = WarehouseHistory([future, other, late, first], max_age_hours=3)

        self.assertEqual(features_at(order, before), features_at(order, after))
        self.assertEqual(after.load_at("w1", 1000), 0.5)
        self.assertEqual(after.load_at("w1", 1100), 0.9)
        self.assertEqual(after.load_at("w1", 1200), 0.7)

        training = [dict(features_at(order, before), warehouse_load=load) for load in (0.0, 1.0)]
        model = make_pipeline(DictVectorizer(sparse=False), LinearRegression()).fit(training, [20, 40])
        historical = predict_hours(model, [features_at(order, before)], (1, 168))
        with_late_update = predict_hours(model, [features_at(order, after)], (1, 168))
        np.testing.assert_array_equal(historical, with_late_update)

    def test_warehouse_snapshot_at_age_limit(self):
        event = {"event_id": 1, "warehouse_id": "w1", "event_time": 0,
                 "ingested_at": 5, "warehouse_load": 0.0}
        history = WarehouseHistory([event], max_age_hours=3)

        self.assertIsNone(history.load_at("w1", 4))
        self.assertEqual(history.load_at("w1", 5), 0.0)
        self.assertEqual(history.load_at("w1", 3 * HOUR), 0.0)
        self.assertIsNone(history.load_at("w1", 3 * HOUR + 1))
        self.assertIsNone(history.load_at("unknown", 100))

    def test_period_boundaries_and_label_snapshot(self):
        config = load_config()
        start = start_time(config)
        end = start + 28 * DAY
        data = {
            "orders": [
                {"order_id": 0, "ingested_at": start - 1},
                {"order_id": 1, "ingested_at": start},
                {"order_id": 2, "ingested_at": end - 2},
                {"order_id": 3, "ingested_at": end - 1},
                {"order_id": 4, "ingested_at": end},
            ],
            "labels": [
                {"order_id": 1, "label_ready_at": end},
                {"order_id": 2, "label_ready_at": end + 1},
                {"order_id": 4, "label_ready_at": end + 2},
            ],
        }

        selected, stats = select_period(data, config, "train")
        validation, _ = select_period(data, config, "validation")

        self.assertEqual([row["order_id"] for row in selected], [1])
        self.assertEqual([row["order_id"] for row in validation], [4])
        self.assertEqual(stats["orders"], 3)
        self.assertEqual(stats["excluded_immature"], 2)

    def test_control_generation_is_reproducible(self):
        config = load_config()
        config["orders_per_day"] = 5
        with TemporaryDirectory() as directory:
            root = Path(directory)
            data = generate(config, root / "first", root / "first.json")
            generate(config, root / "second", root / "second.json")

            self.assertEqual((root / "first.json").read_bytes(), (root / "second.json").read_bytes())
            report = json.loads((root / "first.json").read_text(encoding="utf-8"))
            for name, entry in report["files"].items():
                path = root / "first" / name
                self.assertEqual(entry["sha256"], sha256(path.read_bytes()).hexdigest())
                with path.open(newline="", encoding="utf-8") as file:
                    self.assertEqual(entry["rows"], sum(1 for _ in csv.DictReader(file)))

        orders = data["orders"]
        self.assertEqual(len({row["order_id"] for row in orders}), len(orders))
        for order, label in zip(orders, data["labels"], strict=True):
            self.assertEqual(order["order_id"], label["order_id"])
            self.assertLessEqual(order["event_time"], order["ingested_at"])
            self.assertLess(order["ingested_at"], label["delivered_at"])
            self.assertLessEqual(label["delivered_at"], label["label_ready_at"])
            self.assertLessEqual(label["label_ready_at"] - label["delivered_at"], HOUR)
            self.assertTrue(1 <= label["delivery_hours"] <= 168)


class EvaluationTests(unittest.TestCase):
    def test_prediction_interval_uses_calibration_rank_and_clips_limits(self):
        radius = calibration_radius(np.arange(1, 10), np.zeros(9), 0.9)
        lower, upper = prediction_interval(np.array([2, 167]), radius, (1, 168))

        self.assertEqual(radius, 9)
        np.testing.assert_array_equal(lower, [1, 158])
        np.testing.assert_array_equal(upper, [11, 168])

    def test_paired_bootstrap_uses_days_and_weights_orders(self):
        orders = [{"ingested_at": timestamp} for timestamp in (10, DAY + 10, DAY + 20, DAY + 30)]
        actual = np.zeros(4)
        baseline = np.array([1, 3, 3, 3])
        delta, interval, days = day_bootstrap(orders, actual, baseline, actual, 1000, 2026)

        self.assertEqual(days, 2)
        self.assertEqual(delta, -2.5)
        np.testing.assert_array_equal(interval, [-3, -1])


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.order = {"order_id": 1, "user_id": 2, "warehouse_id": "w1", "event_time": 990,
                      "ingested_at": 1000, "distance_km": 100, "weather": "dry"}
        event = {"event_id": 1, "warehouse_id": "w1", "event_time": 900,
                 "ingested_at": 930, "warehouse_load": 0.5}
        self.history = WarehouseHistory([event], max_age_hours=3)
        self.settings = load_config()["service"]
        features = [
            {"distance_km": distance, "warehouse_load": load, "weather": weather}
            for distance in (0, 1000) for load in (0, 1) for weather in ("dry", "rain")
        ]
        actual = [12 + 0.04 * row["distance_km"] + 18 * row["warehouse_load"]
                  + 6 * (row["weather"] == "rain") for row in features]
        model = make_pipeline(DictVectorizer(sparse=False), LinearRegression()).fit(features, actual)
        self.bundle = {
            "model": model,
            "limits": (1, 168),
            "fallback_hours": 40.0,
            "manifest": {"model": "linear", "model_version": "test-model", "data_version": "test-data",
                         "feature_version": "test-features", "interval_radius_hours": 5.0,
                         "fallback_radius_hours": 20.0},
        }

    def test_same_forecast_for_offline_online_and_compact(self):
        row = features_at(self.order, self.history)
        expected = predict_hours(self.bundle["model"], [row], self.bundle["limits"])[0]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "compact.json"
            export_compact(self.bundle, path)
            compact = load_bundle(path)

        for bundle in (self.bundle, compact):
            with TestClient(create_app(bundle, self.history, self.settings)) as client:
                first = client.post("/predict", json=self.order)
                reversed_order = dict(reversed(list(self.order.items())))
                second = client.post("/predict", json=reversed_order)
                health = client.get("/health").json()

            self.assertEqual(first.status_code, 200)
            self.assertEqual(first.json(), second.json())
            self.assertEqual(first.json()["model_version"], "test-model")
            self.assertEqual(health["feature_version"], "test-features")
            self.assertEqual(first.json()["source"], "model")
            self.assertAlmostEqual(first.json()["prediction_hours"], expected)
            np.testing.assert_allclose(first.json()["interval_hours"], [expected - 5, expected + 5])
            self.assertIn("model;dur=", first.headers["Server-Timing"])

    def test_invalid_requests_are_rejected(self):
        missing_distance = dict(self.order)
        del missing_distance["distance_km"]
        with TestClient(create_app(self.bundle, self.history, self.settings)) as client:
            for payload in (missing_distance, dict(self.order, weather="snow"),
                            dict(self.order, distance_km=1001), dict(self.order, event_time=1001)):
                self.assertEqual(client.post("/predict", json=payload).status_code, 422)

    def test_warehouse_timeout_cancels_fetch_and_returns_fallback(self):
        finished = Event()

        async def slow_fetch(_order):
            try:
                await asyncio.sleep(10)
            finally:
                finished.set()

        with TestClient(create_app(self.bundle, self.history, self.settings, slow_fetch)) as client:
            response = client.post("/predict", json=self.order)

        self.assertEqual(response.status_code, 200)
        self.assertTrue(finished.is_set())
        self.assertEqual(response.json()["source"], "fallback")
        self.assertEqual(response.json()["reason"], "warehouse_timeout")
        self.assertEqual(response.json()["prediction_hours"], 40.0)
        self.assertEqual(response.json()["interval_hours"], [20.0, 60.0])

    def test_missing_or_unavailable_warehouse_uses_fallback(self):
        async def unavailable(_order):
            raise ConnectionError("test outage")

        cases = ((None, "warehouse_missing"), (unavailable, "warehouse_unavailable"))
        for fetch, reason in cases:
            with TestClient(create_app(self.bundle, self.history, self.settings, fetch)) as client:
                response = client.post("/predict", json=dict(self.order, warehouse_id="w2"))
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["reason"], reason)
            self.assertEqual(response.json()["source"], "fallback")

    def test_overload_is_rejected_until_an_in_flight_slot_opens(self):
        async def check():
            entered = asyncio.Event()
            release = asyncio.Event()

            async def wait_for_release(order):
                entered.set()
                await release.wait()
                return features_at(order, self.history)

            settings = dict(self.settings, max_in_flight=1, feature_timeout_ms=1000)
            app = create_app(self.bundle, self.history, settings, wait_for_release)
            async with AsyncClient(transport=ASGITransport(app), base_url="http://test") as client:
                first = asyncio.create_task(client.post("/predict", json=self.order))
                try:
                    await asyncio.wait_for(entered.wait(), timeout=1)
                    overloaded = await client.post("/predict", json=self.order)
                    self.assertEqual(overloaded.status_code, 503)
                finally:
                    release.set()
                    self.assertEqual((await first).status_code, 200)
                self.assertEqual((await client.post("/predict", json=self.order)).status_code, 200)

        asyncio.run(check())


class ReleaseTests(unittest.TestCase):
    def test_latency_guard_rolls_back_even_without_http_errors(self):
        config = load_config()
        rollout = Rollout(config["release"], config["service"]["latency_budget_ms"])
        healthy = {"requests": 80, "error_rate": 0.0, "p95_ms": 4}
        slow = dict(healthy, p95_ms=101)
        short = dict(healthy, requests=1)

        self.assertEqual(rollout.observe(healthy, short), ("wait", ["insufficient_requests"]))
        self.assertEqual(rollout.observe(healthy, healthy), ("hold", []))
        self.assertEqual(rollout.observe(healthy, healthy), ("canary", []))
        canary_user = next(user_id for user_id in range(1, 100) if rollout.variant(user_id) == "candidate")
        self.assertEqual(rollout.observe(healthy, slow), ("hold", ["latency_p95"]))
        self.assertEqual(rollout.variant(canary_user), "candidate")
        self.assertEqual(rollout.observe(healthy, slow), ("rollback", ["latency_p95"]))
        self.assertEqual(rollout.variant(canary_user), "stable")

    def test_cohort_quality_waits_for_window_and_labels(self):
        closes = 8 * DAY + HOUR
        order = {"order_id": 1}
        prediction = {"hours": 25.0, "interval": [20, 30]}
        labels = {1: {"label_ready_at": DAY, "delivery_hours": 26.0}}
        rows = [(order, prediction)]

        preview = cohort_quality(rows, labels, closes - 1, closes)
        self.assertEqual(preview["ready_share"], 1.0)
        self.assertIsNone(preview["quality"])
        self.assertIsNone(cohort_quality(rows, {}, closes, closes)["quality"])
        closed = cohort_quality(rows, labels, closes, closes)
        self.assertTrue(closed["closed"])
        self.assertEqual(closed["quality"]["mae_hours"], 1.0)


if __name__ == "__main__":
    unittest.main()
