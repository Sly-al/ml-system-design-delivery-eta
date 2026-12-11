import argparse
import asyncio
import json
import math
from collections import Counter, defaultdict
from hashlib import sha256
from random import Random
from time import perf_counter

import numpy as np
from httpx import ASGITransport, AsyncClient
from threadpoolctl import threadpool_limits

from benchmark import load_test
from generate import DAY, HOUR, ROOT, WarehouseHistory, features_at, load_config, make_data, select_period, start_time, utc_time
from service import create_app, estimate_hours, export_compact, load_bundle
from train import calibration_radius, dataset, metrics, model_manifest, predict_hours, prediction_interval, train_models


class Rollout:
    def __init__(self, settings, latency_budget_ms):
        self.settings = settings
        self.latency_budget_ms = latency_budget_ms
        self.phase = "shadow"
        self.good_windows = 0
        self.bad_windows = {}

    def variant(self, user_id):
        bucket = int(sha256(str(user_id).encode()).hexdigest()[:8], 16) / 2**32
        if self.phase == "promoted" or (self.phase == "canary" and bucket < self.settings["canary_share"]):
            return "candidate"
        return "stable"

    def observe(self, stable, candidate):
        if self.phase in ("rolled_back", "promoted"):
            return "hold", []
        if min(stable["requests"], candidate["requests"]) < self.settings["min_requests"]:
            self.good_windows = 0
            self.bad_windows = {}
            return "wait", ["insufficient_requests"]

        bad = []
        for reason, value, limit in (
            ("error_rate", candidate["error_rate"], self.settings["max_error_rate"]),
            ("latency_p95", candidate["p95_ms"], self.latency_budget_ms),
        ):
            if value > limit:
                bad.append(reason)
        self.bad_windows = {reason: self.bad_windows.get(reason, 0) + 1 for reason in bad}
        if bad:
            self.good_windows = 0
            if max(self.bad_windows.values()) >= self.settings["bad_windows"]:
                self.phase = "rolled_back"
                return "rollback", bad
            return "hold", bad

        if (stable["error_rate"] > self.settings["max_error_rate"]
                or stable["p95_ms"] > self.latency_budget_ms):
            self.good_windows = 0
            return "hold", ["stable_degraded"]
        self.good_windows += 1
        if self.good_windows >= self.settings[f"{self.phase}_healthy_windows"]:
            self.phase = "canary" if self.phase == "shadow" else "promoted"
            self.good_windows = 0
            return self.phase, []
        return "hold", []


def observed(rows):
    errors = sum(row["status"] != 200 for row in rows)
    return {
        "requests": len(rows),
        "errors": errors,
        "missing_required": sum(row["missing_required"] for row in rows),
        "fallbacks": sum(row["source"] == "fallback" for row in rows),
        "fallback_reasons": dict(Counter(row["reason"] for row in rows if row["source"] == "fallback")),
        "error_rate": errors / len(rows) if rows else None,
        "p95_ms": float(np.quantile([row["latency_ms"] for row in rows], 0.95)) if rows else None,
    }


async def request(client, payload):
    started = perf_counter()
    response = await client.post("/predict", json=payload)
    latency = (perf_counter() - started) * 1000
    body = response.json() if response.headers.get("content-type", "").startswith("application/json") else {}
    missing = response.status_code == 422 and any(item["type"] == "missing" for item in body.get("detail", []))
    return {
        "latency_ms": latency,
        "status": response.status_code,
        "missing_required": missing,
        "source": body.get("source"),
        "reason": body.get("reason"),
        "model_version": body.get("model_version"),
        "hours": body.get("prediction_hours"),
        "interval": body.get("interval_hours"),
    }


def package_info(bundle, path, feed_hash):
    manifest = bundle["manifest"]
    if manifest["warehouse_events_sha256"] != feed_hash:
        raise ValueError(f"Warehouse events do not match {path.name}")
    info = {key: manifest[key] for key in ("model_version", "data_version", "feature_version", "warehouse_events_sha256")}
    return {**info, "artifact": path.name, "artifact_sha256": sha256(path.read_bytes()).hexdigest()}


def cohort_quality(rows, labels, as_of, closes_at):
    ready = [(order, result, labels[order["order_id"]]) for order, result in rows
             if order["order_id"] in labels and labels[order["order_id"]]["label_ready_at"] <= as_of]
    matched = [(result, label) for _, result, label in ready if result["hours"] is not None]
    complete = as_of >= closes_at and len(ready) == len(rows)
    quality = None
    if complete and matched:
        actual = np.array([label["delivery_hours"] for _, label in matched])
        predictions = np.array([result["hours"] for result, _ in matched])
        bounds = np.array([result["interval"] for result, _ in matched])
        quality = metrics(actual, predictions, (bounds[:, 0], bounds[:, 1]))
    return {"as_of": utc_time(as_of), "ready_labels": len(ready), "ready_share": len(ready) / len(rows),
            "closed": complete, "quality": quality}


async def replay(config, data, history, bundles, packages):
    settings = config["release"]
    monitor = config["monitoring"]
    service = config["service"]
    rollout = Rollout(settings, service["latency_budget_ms"])
    start = start_time(config)
    threshold = config["evaluation"]["long_route_km"]
    train_orders, _ = select_period(data, config, "train")
    reference_long = sum(order["distance_km"] >= threshold for order in train_orders)
    reference = reference_long / len(train_orders)
    orders, _ = select_period(data, config, "replay")
    days = defaultdict(list)
    for order in orders:
        days[(order["ingested_at"] - start) // DAY].append(order)

    journal, cohorts = [], defaultdict(list)
    broken_windows, drift_windows = 0, 0
    drift_alerted = False
    recovery = None
    stable_app = create_app(bundles["stable"], history, service)
    candidate_app = create_app(bundles["candidate"], history, service)
    async with (
        AsyncClient(transport=ASGITransport(stable_app, raise_app_exceptions=False), base_url="http://stable") as stable,
        AsyncClient(transport=ASGITransport(candidate_app, raise_app_exceptions=False), base_url="http://candidate") as candidate,
    ):
        clients = {"stable": stable, "candidate": candidate}
        for day, day_orders in days.items():
            phase = rollout.phase
            results = {"stable": [], "candidate": []}
            served = []
            for order in day_orders:
                variant = rollout.variant(order["user_id"])
                payload = order
                if (variant == "candidate" and settings["break_start_day"] <= day < settings["break_end_day"]
                        and order["order_id"] % settings["break_every_nth_order"] == 0):
                    payload = {key: value for key, value in order.items() if key != "distance_km"}
                response = await request(clients[variant], payload)
                results[variant].append(response)
                served.append((order, response))
                if phase == "shadow":
                    results["candidate"].append(await request(candidate, order))

            stable_stats, candidate_stats = (observed(results[name]) for name in ("stable", "candidate"))
            immediate = observed([result for _, result in served])
            valid = [order for order, result in served if result["source"] == "model"]
            long_routes = sum(order["distance_km"] >= threshold for order in valid)
            route_share = long_routes / len(valid) if valid else None
            signals = []
            if immediate["missing_required"]:
                broken_windows += 1
                if broken_windows == 1:
                    signals.append("contract_error")
            else:
                broken_windows = 0
            clean = not immediate["errors"] and not immediate["fallbacks"]
            enough = len(valid) >= monitor["min_drift_orders"]
            if clean and enough and abs(route_share - reference) >= monitor["drift_share_delta"]:
                drift_windows += 1
                if drift_windows >= monitor["drift_windows"] and not drift_alerted:
                    signals.append("distance_drift")
                    drift_alerted = True
            else:
                drift_windows = 0

            if phase == "rolled_back" and recovery is None:
                order, result = served[0]
                expected = estimate_hours(bundles["stable"], features_at(order, history))
                restored_health = (await stable.get("/health")).json()
                compatible = all(restored_health[key] == packages["stable"][key]
                                 for key in ("model_version", "data_version", "feature_version"))
                if (len(results["stable"]) != len(served) or immediate["errors"] or immediate["fallbacks"]
                        or not compatible or not math.isclose(result["hours"], expected, abs_tol=1e-9)):
                    raise RuntimeError("Stable package did not recover after rollback")
                recovery = {"day": day, "requests": len(served), "smoke_order_id": order["order_id"],
                            "expected_hours": expected, "observed_hours": result["hours"],
                            "restored_package": packages["stable"]}
                signals.append("recovered")

            decision, reasons = rollout.observe(stable_stats, candidate_stats)
            active_variants = {"shadow": ["stable"], "canary": ["stable", "candidate"],
                               "promoted": ["candidate"], "rolled_back": ["stable"]}
            journal.append({
                "day": day, "date_utc": utc_time(start + day * DAY)[:10], "phase": phase,
                "candidate_is_shadow": phase == "shadow", "stable": stable_stats, "candidate": candidate_stats,
                "served": immediate, "valid_predictions": len(valid), "long_routes": long_routes,
                "long_share": route_share, "drift_streak": drift_windows, "signals": signals,
                "decision": decision, "reasons": reasons, "phase_after": rollout.phase,
                "active_artifacts_after": [packages[name]["artifact_sha256"] for name in active_variants[rollout.phase]],
            })
            cohort_days = monitor["cohort_days"]
            first_day = config["periods"]["replay"]["start_day"]
            cohort_day = first_day + ((day - first_day) // cohort_days) * cohort_days
            cohorts[cohort_day].extend(served)

    if recovery is None or not drift_alerted:
        raise RuntimeError("Expected rollback recovery and drift alert were not observed")
    labels = {row["order_id"]: row for row in data["labels"]}
    quality = []
    for day, rows in cohorts.items():
        end = start + (day + cohort_days) * DAY
        closes = end + cohort_days * DAY + monitor["cohort_grace_hours"] * HOUR
        quality.append({"start_utc": utc_time(start + day * DAY), "end_utc": utc_time(end), "orders": len(rows),
                        "preview": cohort_quality(rows, labels, end, closes),
                        "mature": cohort_quality(rows, labels, closes, closes)})
    return {"packages": packages, "reference_orders": len(train_orders), "reference_long_routes": reference_long,
            "reference_long_share": reference, "windows": journal,
            "recovery": recovery, "cohorts": quality}


def retrain(config, data, data_report, history, active, feed_hash):
    _, inputs, target = dataset(data, config, "retrain_train", history)
    _, calibration, calibration_target = dataset(data, config, "retrain_calibration", history)
    limits = active["limits"]
    name = active["manifest"]["model"]
    coverage = config["evaluation"]["interval_coverage"]
    fallback = float(np.median(target))
    with threadpool_limits(limits=1):
        model = train_models(config, inputs, target, [name])[name]
        radius = calibration_radius(calibration_target, predict_hours(model, calibration, limits), coverage)
    fallback_radius = calibration_radius(calibration_target, np.full(len(calibration_target), fallback), coverage)
    manifest = model_manifest(config, data_report["files"], name, radius, fallback_radius,
                              training="retrain_train", calibration="retrain_calibration")
    candidate_path = ROOT / "artifacts" / "model-retrained.json"
    candidate = export_compact({
        "manifest": manifest, "model": model, "limits": limits, "fallback_hours": fallback,
        "warehouse_max_age_hours": active["warehouse_max_age_hours"],
    }, candidate_path)

    orders, test, actual = dataset(data, config, "retrain_test", history)
    comparison = {}
    for label, bundle in (("active", active), ("candidate", candidate)):
        predictions = np.array([estimate_hours(bundle, features) for features in test])
        interval = prediction_interval(predictions, bundle["manifest"]["interval_radius_hours"], limits)
        comparison[label] = metrics(actual, predictions, interval)

    bench_settings = config["benchmark"]
    count = bench_settings["warmup_requests"] + bench_settings["requests_per_repeat"]
    service_orders = Random(config["seed"]).sample(orders, count)
    samples, rss = load_test(candidate_path, service_orders, bench_settings)
    failed_requests = sum(row["status"] != 200 or row["source"] != "model" for row in samples)
    p95_http = float(np.quantile([row["round_trip_ms"] for row in samples], 0.95))
    serving = {"requests": len(samples), "failures": failed_requests, "p95_http_ms": p95_http,
               "peak_rss_bytes": rss, "samples": samples}
    before, after = comparison["active"], comparison["candidate"]
    rules = config["retraining"]
    checks = {
        "mae": after["mae_hours"] <= before["mae_hours"] + rules["max_mae_increase_hours"],
        "underestimation": after["underestimation_hours"] <= (
            before["underestimation_hours"] + rules["max_underestimation_increase_hours"]
        ),
        "coverage": after["coverage"] >= rules["min_coverage"],
        "interval_width": after["width_hours"] <= before["width_hours"] + rules["max_width_increase_hours"],
        "latency": p95_http <= config["service"]["latency_budget_ms"],
        "service_errors": failed_requests == 0,
    }
    return {"training_orders": len(target), "calibration_orders": len(calibration_target),
            "periods": {key: data_report["periods"][f"retrain_{key}"] for key in ("train", "calibration", "test")},
            "candidate_package": package_info(candidate, candidate_path, feed_hash),
            "active_model_version": active["manifest"]["model_version"],
            "comparison": comparison, "service": serving, "checks": checks,
            "decision": "ready_for_shadow" if all(checks.values()) else "keep_active"}


def write_report(path, result):
    lines = [
        "# Выпуск, мониторинг и обновление", "",
        f"Синтетический поток через ASGI. SHA-256 исходников прогона `{result['code_version']}`.", "",
        "## Выпуск и откат", "",
        "| День | Стадия | Запросы стабильной / кандидата | Ошибки кандидата | p95 кандидата, мс | Сигнал | Решение |",
        "| --- | --- | ---: | ---: | ---: | --- | --- |",
    ]
    for window in result["windows"]:
        if window["day"] > result["recovery"]["day"]:
            break
        stable, candidate = window["stable"], window["candidate"]
        latency = "—" if candidate["p95_ms"] is None else f"{candidate['p95_ms']:.3f}"
        signals = ", ".join([*window["signals"], *window["reasons"]]) or "—"
        lines.append(f"| {window['date_utc']} | {window['phase']} | {stable['requests']} / {candidate['requests']} | "
                     f"{candidate['errors']} | {latency} | {signals} | {window['decision']} |")
    recovery = result["recovery"]
    package = recovery["restored_package"]
    lines.extend([
        "", f"После отката стабильный пакет обработал {recovery['requests']} заказов за первые сутки. "
        f"Контрольный заказ {recovery['smoke_order_id']} получил ожидаемый прогноз "
        f"{recovery['observed_hours']:.3f} ч. Проверены версии модели, данных и признаков. "
        f"Восстановлен артефакт `{package['artifact']}`.", "",
        "## Сдвиг и качество", "",
        f"Доля дальних маршрутов в эталоне {result['reference_long_share']:.1%}.", "",
    ])
    for window in result["windows"]:
        if "distance_drift" in window["signals"]:
            lines.extend([f"Сдвиг подтверждён {window['date_utc']} после {window['drift_streak']} чистых окон. "
                          f"В последнем окне {window['long_routes']} дальних маршрутов из "
                          f"{window['valid_predictions']} ({window['long_share']:.1%}). "
                          "После проверки данных сформирован набор для переобучения.", ""])
    lines.extend([
        "| Когорта UTC | Заказы | Метки в конце недели | Метки при закрытии | Прогнозы с меткой | MAE, ч | Покрытие |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for cohort in result["cohorts"]:
        preview, mature = cohort["preview"], cohort["mature"]
        quality = mature["quality"]
        values = f"{quality['orders']} | {quality['mae_hours']:.3f} | {quality['coverage']:.1%}" if quality else "— | — | —"
        lines.append(f"| {cohort['start_utc'][:10]} | {cohort['orders']} | {preview['ready_share']:.1%} | "
                     f"{mature['ready_share']:.1%} | {values} |")
    update = result["retraining"]
    lines.extend([
        "", "## Переобучение", "",
        f"В обучении {update['training_orders']} заказов с доступными метками, "
        f"в калибровке {update['calibration_orders']} заказов. Тест начинается после снимка меток для обучения.", "",
        "| Модель | Заказы теста | MAE, ч | Средняя недооценка, ч | Покрытие | Ширина, ч |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name, row in update["comparison"].items():
        lines.append(f"| {name} | {row['orders']} | {row['mae_hours']:.3f} | {row['underestimation_hours']:.3f} | "
                     f"{row['coverage']:.1%} | {row['width_hours']:.3f} |")
    service = update["service"]
    checks = ", ".join(f"{key} {'OK' if passed else 'FAIL'}" for key, passed in update["checks"].items())
    lines.extend([
        "", f"HTTP p95 кандидата {service['p95_http_ms']:.3f} мс, сбоев {service['failures']} "
        f"на {service['requests']} запросов. Проверки допуска {checks}.", "",
        f"Решение `{update['decision']}`. Действующий пакет `{update['active_model_version']}`. "
        f"Кандидат `{update['candidate_package']['model_version']}`.", "",
        "[Журнал окон, меток, версий и замеров](replay.json).", "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--incident-only", action="store_true")
    args = parser.parse_args()
    config = load_config()
    data = make_data(config)
    reports = ROOT / "reports"
    artifacts = ROOT / "artifacts"
    data_report = json.loads((reports / "data.json").read_text(encoding="utf-8"))
    feed_hash = sha256((ROOT / "data" / "warehouse_events.csv").read_bytes()).hexdigest()
    base_path = artifacts / "model.pkl"
    compact_path = artifacts / "model-linear.json"
    active = load_bundle(base_path)
    candidate = export_compact(active, compact_path)
    bundles = {"stable": active, "candidate": candidate}
    packages = {"stable": package_info(active, base_path, feed_hash),
                "candidate": package_info(candidate, compact_path, feed_hash)}
    history = WarehouseHistory(data["warehouse_events"], active["warehouse_max_age_hours"])
    result = asyncio.run(replay(config, data, history, bundles, packages))
    if args.incident_only:
        incident = {"windows": [row for row in result["windows"] if row["signals"] or row["decision"] != "hold"],
                    "recovery": result["recovery"]}
        print(json.dumps(incident, indent=2, ensure_ascii=False))
        return
    source_files = ("generate.py", "train.py", "service.py", "benchmark.py", "replay.py")
    result["code_version"] = sha256(b"".join((ROOT / name).read_bytes() for name in source_files)).hexdigest()
    result["settings"] = {key: config[key] for key in ("release", "service", "monitoring", "replay_drift", "retraining", "benchmark")}
    result["retraining"] = retrain(config, data, data_report, history, active, feed_hash)
    (reports / "replay.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_report(reports / "operations.md", result)
    print("reports/operations.md")


if __name__ == "__main__":
    main()
