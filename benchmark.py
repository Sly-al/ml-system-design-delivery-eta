import csv
import json
import os
import platform
import socket
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.client import HTTPConnection, HTTPException
from random import Random
from time import perf_counter, sleep

import numpy as np

from generate import ROOT, WarehouseHistory, load_config, make_data
from service import estimate_hours, export_compact, load_bundle
from train import dataset, metrics, prediction_interval


def http_request(port, path, order=None):
    connection = HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        if order is None:
            connection.request("GET", path)
        else:
            connection.request("POST", path, json.dumps(order), {"Content-Type": "application/json"})
        response = connection.getresponse()
        body = response.read()
        payload = json.loads(body) if "application/json" in response.getheader("Content-Type", "") else {}
        return response.status, payload, response.getheader("Server-Timing", "")
    finally:
        connection.close()


def request_order(port, order, scheduled):
    started = perf_counter()
    try:
        status, payload, timings = http_request(port, "/predict", order)
    except (OSError, HTTPException):
        status, payload, timings = 0, {}, ""
    ended = perf_counter()
    durations = {}
    for item in timings.split(","):
        if ";dur=" in item:
            key, value = item.strip().split(";dur=")
            durations[key] = float(value)
    return {
        "order_id": order["order_id"],
        "status": status,
        "source": payload.get("source"),
        "round_trip_ms": (ended - started) * 1000,
        "dispatch_lag_ms": (started - scheduled) * 1000,
        "service_ms": durations.get("service"),
        "model_ms": durations.get("model"),
    }


def send_orders(port, orders, settings):
    with ThreadPoolExecutor(max_workers=settings["client_workers"]) as pool:
        start = perf_counter() + 0.02
        futures = []
        for index, order in enumerate(orders):
            due = start + index / settings["requests_per_second"]
            sleep(max(0, due - perf_counter()))
            futures.append(pool.submit(request_order, port, order, due))
        return [future.result() for future in futures]


def load_test(artifact, orders, settings):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = subprocess.Popen(
        [sys.executable, str(ROOT / "service.py"), "--artifact", str(artifact), "--port", str(port)],
        env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"},
    )
    try:
        deadline = perf_counter() + 15
        while perf_counter() < deadline and server.poll() is None:
            try:
                status, health, _ = http_request(port, "/health")
                if status == 200 and health.get("pid") == server.pid:
                    break
            except (OSError, HTTPException):
                pass
            sleep(0.05)
        else:
            raise RuntimeError(f"Service did not start for {artifact.name}")

        samples = []
        warmup = settings["warmup_requests"]
        for repeat in range(1, settings["repeats"] + 1):
            send_orders(port, orders[:warmup], settings)
            rows = send_orders(port, orders[warmup:], settings)
            samples.extend({"repeat": repeat, **row} for row in rows)
        _, health, _ = http_request(port, "/health")
        return samples, health["peak_rss_bytes"]
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()


def summary(samples, key):
    values = [row[key] for row in samples if row[key] is not None]
    if not values:
        return "—"
    median, p95 = np.quantile(values, [0.5, 0.95])
    return f"{median:.3f} / {p95:.3f}"


def benchmark():
    config = load_config()
    settings = config["benchmark"]
    base_path = ROOT / "artifacts" / "model.pkl"
    compact_path = ROOT / "artifacts" / "model-linear.json"
    baseline = load_bundle(base_path)
    compact = export_compact(baseline, compact_path)
    data = make_data(config)
    history = WarehouseHistory(data["warehouse_events"], baseline["warehouse_max_age_hours"])
    orders, features, actual = dataset(data, config, "test", history)
    stream_size = settings["warmup_requests"] + settings["requests_per_repeat"]
    requests = Random(config["seed"]).sample(orders, stream_size)
    expected = np.array([estimate_hours(baseline, row) for row in features])
    optimized = np.array([estimate_hours(compact, row) for row in features])
    max_delta = float(np.max(np.abs(expected - optimized)))
    results = {}
    samples = []
    for variant, path, predictions in (("scikit-learn", base_path, expected), ("compact", compact_path, optimized)):
        rows, peak_rss = load_test(path, requests, settings)
        samples.extend({"variant": variant, **row} for row in rows)
        interval = prediction_interval(predictions, baseline["manifest"]["interval_radius_hours"], baseline["limits"])
        results[variant] = {
            **metrics(actual, predictions, interval),
            "artifact_bytes": path.stat().st_size,
            "peak_rss_bytes": peak_rss,
            "requests": len(rows),
            "failures": sum(row["status"] != 200 or row["source"] != "model" for row in rows),
            "round_trip": summary(rows, "round_trip_ms"),
            "service": summary(rows, "service_ms"),
            "model": summary(rows, "model_ms"),
            "dispatch_lag": summary(rows, "dispatch_lag_ms"),
            "p95_http": float(np.quantile([row["round_trip_ms"] for row in rows], 0.95)),
        }

    reports = ROOT / "reports"
    with (reports / "latency.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=samples[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(samples)
    write_report(reports / "benchmark.md", settings, results, max_delta, baseline["manifest"], config["service"])


def write_report(path, settings, results, max_delta, manifest, service):
    code = sha256((ROOT / "service.py").read_bytes() + (ROOT / "benchmark.py").read_bytes()).hexdigest()
    lines = [
        "# Нагрузка и оптимизация", "",
        f"Стенд {platform.platform()}, {os.cpu_count()} логических CPU, Python {platform.python_version()}. "
        f"Версия модели `{manifest['model_version']}`. Числа относятся к машине замера.", "",
        f"SHA-256 исходников сервиса и скрипта замера `{code}`.", "",
        f"Один серверный процесс и один вычислительный поток. Клиент посылает "
        f"{settings['requests_per_second']} запросов/с по расписанию через HTTP на loopback. "
        f"Число повторов для каждой версии — {settings['repeats']}. В каждом повторе "
        f"{settings['warmup_requests']} запросов прогрева и {settings['requests_per_repeat']} измерений. "
        f"Один и тот же порядок заказов, {settings['client_workers']} клиентских потока, "
        "новое HTTP-соединение на каждый запрос.", "",
        "HTTP измеряется от начала отправки до чтения ответа целиком. Время сервиса измеряется "
        "после разбора и валидации запроса до окончания сериализации JSON. Прогноз включает "
        "преобразование признаков, инференс и ограничение результата. Задержка отправки показывает "
        "отставание клиента от расписания. Пиковая RSS измеряется за время работы процесса, включая запуск.", "",
        "| Вариант | Запросов | Сбоев | HTTP p50 / p95, мс | Сервис p50 / p95, мс | Прогноз p50 / p95, мс | Отставание p50 / p95, мс |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in results.items():
        lines.append(f"| {name} | {row['requests']} | {row['failures']} | {row['round_trip']} | "
                     f"{row['service']} | {row['model']} | {row['dispatch_lag']} |")
    lines.extend([
        "", "| Вариант | Заказы теста | MAE, ч | Покрытие | Ширина, ч | Артефакт, байт | Пиковая RSS, МиБ |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name, row in results.items():
        lines.append(f"| {name} | {row['orders']} | {row['mae_hours']:.3f} | {row['coverage']:.1%} | "
                     f"{row['width_hours']:.3f} | {row['artifact_bytes']} | {row['peak_rss_bytes'] / 1024**2:.1f} |")
    compact = results["compact"]
    passed = max_delta <= 1e-9 and compact["failures"] == 0 and compact["p95_http"] <= service["latency_budget_ms"]
    choice = "Компактная версия прошла проверки качества и задержки." if passed else "Для выпуска сохраняем исходную версию."
    lines.extend([
        "", f"Максимальное расхождение прогнозов {max_delta:.2e} ч. {choice}", "",
        "[Сырые измерения](latency.csv).", "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    benchmark()
    print("reports/benchmark.md")
