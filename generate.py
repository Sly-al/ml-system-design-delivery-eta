import csv
import json
import math
from bisect import bisect_right
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from random import Random


ROOT = Path(__file__).resolve().parent
HOUR = 3600
DAY = 24 * HOUR
FEATURES = ("distance_km", "warehouse_load", "weather")


def load_config():
    return json.loads((ROOT / "config.json").read_text(encoding="utf-8"))


def start_time(config):
    return int(datetime.fromisoformat(config["start_utc"]).timestamp())


def utc_time(timestamp):
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat()


class WarehouseHistory:
    def __init__(self, events, max_age_hours):
        self.max_age = max_age_hours * HOUR
        self.by_warehouse = {}
        for event in sorted(events, key=lambda row: (
            row["event_time"], row["ingested_at"], row["event_id"]
        )):
            times, rows = self.by_warehouse.setdefault(event["warehouse_id"], ([], []))
            times.append(event["event_time"])
            rows.append(event)

    def load_at(self, warehouse_id, predicted_at):
        times, rows = self.by_warehouse.get(warehouse_id, ([], []))
        last = bisect_right(times, predicted_at) - 1
        for index in range(last, -1, -1):
            if predicted_at - times[index] > self.max_age:
                break
            if rows[index]["ingested_at"] <= predicted_at:
                return rows[index]["warehouse_load"]
        return None


def features_at(order, history):
    return {
        "distance_km": order["distance_km"],
        "warehouse_load": history.load_at(order["warehouse_id"], order["ingested_at"]),
        "weather": order["weather"],
    }


def make_data(config):
    rng = Random(config["seed"])
    start = start_time(config)
    days = max(period["end_day"] for period in config["periods"].values())
    warehouse_ids = [f"w{index + 1}" for index in range(config["warehouse_count"])]
    step = config["warehouse_update_minutes"] * 60
    load = config["warehouse_load"]
    events = []
    for event_time in range(start - DAY, start + days * DAY, step):
        for warehouse_id in warehouse_ids:
            events.append({
                "event_id": len(events) + 1,
                "warehouse_id": warehouse_id,
                "event_time": event_time,
                "ingested_at": event_time + rng.randint(0, config["warehouse_ingest_max_seconds"]),
                "warehouse_load": rng.uniform(load["low"], load["high"]),
            })

    history = WarehouseHistory(events, config["warehouse_max_age_hours"])
    distance = config["distance_km"]
    drift = config["replay_drift"]
    formula = config["delivery_hours"]
    orders, labels = [], []
    for day in range(days):
        day_start = start + day * DAY
        distance_min = drift["distance_min_km"] if day >= drift["start_day"] else distance["low"]
        times = sorted(rng.randrange(DAY) for _ in range(config["orders_per_day"]))
        for offset in times:
            predicted_at = day_start + offset
            order = {
                "order_id": len(orders) + 1,
                "user_id": rng.randint(1, config["user_count"]),
                "warehouse_id": rng.choice(warehouse_ids),
                "event_time": predicted_at - rng.randint(0, config["order_ingest_max_seconds"]),
                "ingested_at": predicted_at,
                "distance_km": rng.uniform(distance_min, distance["high"]),
                "weather": "rain" if rng.random() < config["rain"]["probability"] else "dry",
            }
            features = features_at(order, history)
            hours = (
                formula["base"]
                + formula["distance_weight"] * features["distance_km"]
                + formula["load_weight"] * features["warehouse_load"]
                + formula["rain_weight"] * (features["weather"] == "rain")
                + rng.gauss(0, formula["noise_sd"])
            )
            hours = min(formula["max"], max(formula["min"], hours))
            delivered_at = predicted_at + math.ceil(hours * HOUR)
            orders.append(order)
            labels.append({
                "order_id": order["order_id"],
                "delivered_at": delivered_at,
                "label_ready_at": delivered_at + rng.randint(0, config["label_ingest_max_seconds"]),
                "delivery_hours": hours,
            })

    return {"orders": orders, "warehouse_events": events, "labels": labels}


def select_period(data, config, name):
    period = config["periods"][name]
    start = start_time(config)
    left = start + period["start_day"] * DAY
    right = start + period["end_day"] * DAY
    orders = [row for row in data["orders"] if left <= row["ingested_at"] < right]
    selected = orders
    snapshot_at = None
    if "snapshot_day" in period:
        snapshot_at = start + period["snapshot_day"] * DAY
        ready_at = {row["order_id"]: row["label_ready_at"] for row in data["labels"]}
        selected = [row for row in orders if ready_at.get(row["order_id"], math.inf) <= snapshot_at]
    return selected, {
        "start_utc": utc_time(left),
        "end_utc_exclusive": utc_time(right),
        "label_snapshot_utc": utc_time(snapshot_at) if snapshot_at is not None else None,
        "orders": len(orders),
        "selected": len(selected),
        "excluded_immature": len(orders) - len(selected) if snapshot_at is not None else None,
    }


def generate(config=None, data_dir=ROOT / "data", report_path=ROOT / "reports" / "data.json"):
    if config is None:
        config = load_config()
    data = make_data(config)
    data_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, rows in data.items():
        path = data_dir / f"{name}.csv"
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        files[path.name] = {"rows": len(rows), "sha256": sha256(path.read_bytes()).hexdigest()}
    report = {
        "seed": config["seed"],
        "files": files,
        "periods": {name: select_period(data, config, name)[1] for name in config["periods"]},
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return data


if __name__ == "__main__":
    generate()
