import argparse
import asyncio
import csv
import json
import os
import pickle
import resource
import sys
from pathlib import Path
from time import perf_counter
from typing import Literal

import uvicorn
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator

from generate import ROOT, WarehouseHistory, features_at, load_config


class Order(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    order_id: PositiveInt
    user_id: PositiveInt
    warehouse_id: str = Field(pattern=r"^w[1-9][0-9]{0,5}$")
    event_time: int = Field(ge=0)
    ingested_at: int = Field(ge=0)
    distance_km: float = Field(ge=0, le=1000)
    weather: Literal["dry", "rain"]

    @model_validator(mode="after")
    def check_times(self):
        if self.event_time > self.ingested_at:
            raise ValueError("event_time must be at or before ingested_at")
        return self


def load_history(path, max_age_hours):
    with path.open(newline="", encoding="utf-8") as file:
        events = [{
            "event_id": int(row["event_id"]),
            "warehouse_id": row["warehouse_id"],
            "event_time": int(row["event_time"]),
            "ingested_at": int(row["ingested_at"]),
            "warehouse_load": float(row["warehouse_load"]),
        } for row in csv.DictReader(file)]
    return WarehouseHistory(events, max_age_hours)


def load_bundle(path):
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    with path.open("rb") as file:
        return pickle.load(file)


def export_compact(bundle, path):
    if bundle["manifest"]["model"] != "linear":
        raise ValueError("Compact export requires a fitted linear regression")
    vectorizer = bundle["model"].named_steps["dictvectorizer"]
    regression = bundle["model"].named_steps["linearregression"]
    compact = {name: value for name, value in bundle.items() if name != "model"}
    compact["weights"] = dict(zip(vectorizer.get_feature_names_out(), regression.coef_.tolist(), strict=True))
    compact["intercept"] = float(regression.intercept_)
    path.write_text(json.dumps(compact, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return compact


def estimate_hours(bundle, features):
    if "model" in bundle:
        hours = float(bundle["model"].predict([features])[0])
    else:
        weights = bundle["weights"]
        hours = (bundle["intercept"]
                 + weights.get("distance_km", 0) * features["distance_km"]
                 + weights.get("warehouse_load", 0) * features["warehouse_load"]
                 + weights.get(f"weather={features['weather']}", 0))
    lower, upper = bundle["limits"]
    return max(lower, min(upper, hours))


def create_app(bundle, history, settings, fetch_features=None):
    app = FastAPI(title="Delivery estimate")
    timeout = settings["feature_timeout_ms"] / 1000
    limit = settings["max_in_flight"]
    manifest = bundle["manifest"]
    in_flight = 0

    if fetch_features is None:
        async def fetch_features(order):
            return features_at(order, history)

    @app.exception_handler(RequestValidationError)
    async def invalid_order(_request, error):
        detail = [{key: item[key] for key in ("loc", "msg", "type")} for item in error.errors()]
        return JSONResponse({"detail": detail}, status_code=422)

    @app.get("/health")
    async def health():
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return {
            "ready": True,
            "pid": os.getpid(),
            "model_version": manifest["model_version"],
            "data_version": manifest["data_version"],
            "feature_version": manifest["feature_version"],
            "peak_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
        }

    @app.post("/predict")
    async def predict(order: Order):
        nonlocal in_flight
        started = perf_counter()
        if in_flight >= limit:
            return JSONResponse({"detail": "overloaded"}, status_code=503)

        in_flight += 1
        try:
            features = None
            reason = None
            try:
                features = await asyncio.wait_for(fetch_features(order.model_dump()), timeout)
            except TimeoutError:
                reason = "warehouse_timeout"
            except ConnectionError:
                reason = "warehouse_unavailable"
            if reason is None and (features is None or features["warehouse_load"] is None):
                reason = "warehouse_missing"

            model_ms = 0.0
            if reason is None:
                model_started = perf_counter()
                hours = estimate_hours(bundle, features)
                model_ms = (perf_counter() - model_started) * 1000
                radius = manifest["interval_radius_hours"]
            else:
                hours = bundle["fallback_hours"]
                radius = manifest["fallback_radius_hours"]
            lower, upper = bundle["limits"]
            response = JSONResponse({
                "order_id": order.order_id,
                "model_version": manifest["model_version"],
                "source": "model" if reason is None else "fallback",
                "reason": reason,
                "prediction_hours": hours,
                "interval_hours": [max(lower, hours - radius), min(upper, hours + radius)],
            })
            service_ms = (perf_counter() - started) * 1000
            response.headers["Server-Timing"] = f"service;dur={service_ms:.6f}, model;dur={model_ms:.6f}"
            return response
        finally:
            in_flight -= 1

    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", type=Path, default=ROOT / "artifacts" / "model.pkl")
    parser.add_argument("--events", type=Path, default=ROOT / "data" / "warehouse_events.csv")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    bundle = load_bundle(args.artifact)
    history = load_history(args.events, bundle["warehouse_max_age_hours"])
    app = create_app(bundle, history, load_config()["service"])
    uvicorn.run(app, host="127.0.0.1", port=args.port, workers=1, backlog=64,
                log_level="warning", access_log=False)


if __name__ == "__main__":
    main()
