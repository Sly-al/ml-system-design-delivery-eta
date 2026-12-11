import json
import math
import pickle
import platform
from hashlib import sha256
from importlib.metadata import version

import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from generate import DAY, FEATURES, ROOT, WarehouseHistory, features_at, generate, load_config, select_period


def dataset(data, config, name, history):
    orders, _ = select_period(data, config, name)
    order_ids = {order["order_id"] for order in orders}
    labels = {row["order_id"]: row["delivery_hours"] for row in data["labels"] if row["order_id"] in order_ids}
    features = [features_at(order, history) for order in orders]
    actual = np.array([labels[order["order_id"]] for order in orders])
    return orders, features, actual


def train_models(config, features, actual, names=None):
    settings = config["training"]
    regressors = {
        "median": DummyRegressor(strategy="median"),
        "linear": LinearRegression(),
        "boosting": HistGradientBoostingRegressor(
            max_iter=settings["boosting_iterations"],
            max_leaf_nodes=settings["boosting_max_leaves"],
            min_samples_leaf=settings["boosting_min_samples_leaf"],
            early_stopping=False,
            random_state=config["seed"],
        ),
    }
    models = {}
    for name in regressors if names is None else names:
        pipeline = make_pipeline(DictVectorizer(sparse=False), regressors[name])
        models[name] = pipeline.fit(features, actual)
    return models


def predict_hours(model, features, limits):
    return np.clip(model.predict(features), *limits)


def calibration_radius(actual, predictions, coverage):
    errors = np.abs(actual - predictions)
    rank = math.ceil((len(errors) + 1) * coverage)
    if rank > len(errors):
        raise ValueError("Not enough rows to calibrate the prediction interval")
    return float(np.partition(errors, rank - 1)[rank - 1])


def prediction_interval(predictions, radius, limits):
    return np.maximum(predictions - radius, limits[0]), np.minimum(predictions + radius, limits[1])


def metrics(actual, predictions, interval=None):
    errors = actual - predictions
    result = {
        "orders": len(errors),
        "mae_hours": float(np.mean(np.abs(errors))),
        "underestimation_hours": float(np.mean(np.maximum(errors, 0))),
        "underestimated": int(np.count_nonzero(errors > 0)),
        "underestimated_share": float(np.mean(errors > 0)),
    }
    if interval is not None:
        lower, upper = interval
        result["coverage"] = float(np.mean((lower <= actual) & (actual <= upper)))
        result["width_hours"] = float(np.mean(upper - lower))
    return result


def day_bootstrap(orders, actual, baseline, predictions, repeats, seed):
    days = [order["ingested_at"] // DAY for order in orders]
    _, day_index = np.unique(days, return_inverse=True)
    differences = np.abs(predictions - actual) - np.abs(baseline - actual)
    counts = np.bincount(day_index)
    totals = np.bincount(day_index, weights=differences)
    rng = np.random.default_rng(seed)
    sampled = rng.integers(len(counts), size=(repeats, len(counts)))
    means = totals[sampled].sum(axis=1) / counts[sampled].sum(axis=1)
    return float(np.mean(differences)), np.quantile(means, [0.025, 0.975]), len(counts)


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()


def model_manifest(config, files, selected, radius, median_radius, training="train", calibration="calibration"):
    names = [line.split("==")[0] for line in (ROOT / "requirements.txt").read_text().splitlines()]
    code_files = ("generate.py", "train.py", "requirements.txt")
    source_hashes = {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in code_files}
    manifest = {
        "model": selected,
        "seed": config["seed"],
        "source_data_version": fingerprint(files),
        "data_version": fingerprint([files, config["periods"][training], config["periods"][calibration]]),
        "warehouse_events_sha256": files["warehouse_events.csv"]["sha256"],
        "code_version": fingerprint(source_hashes),
        "config_version": fingerprint(config),
        "feature_version": fingerprint([FEATURES, config["warehouse_max_age_hours"], source_hashes["generate.py"]]),
        "python": platform.python_version(),
        "dependencies": {name: version(name) for name in names},
        "training_period": training,
        "calibration_period": calibration,
        "interval_radius_hours": radius,
        "fallback_radius_hours": median_radius,
    }
    manifest["model_version"] = fingerprint(manifest)[:16]
    return manifest


def write_report(path, validation, test_results, bootstrap, calibration_size, manifest, config):
    delta, bounds, days = bootstrap
    lines = [
        "# Офлайн-оценка сроков доставки", "",
        "## Валидация", "",
        "| Модель | Заказы | MAE, ч | Средняя недооценка, ч | Недооценено |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, row in validation.items():
        lines.append(f"| {name} | {row['orders']} | {row['mae_hours']:.3f} | "
                     f"{row['underestimation_hours']:.3f} | {row['underestimated_share']:.1%} |")
    lines.extend([
        "", f"Выбрана модель `{manifest['model']}`. Радиус прогнозного интервала подобран "
        f"по {calibration_size} заказам отдельного периода калибровки.", "",
        "## Закрытый тест", "",
        "| Срез | Модель | Заказы | MAE, ч | Средняя недооценка, ч | Недооценено | Покрытие | Ширина, ч |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for label, name, row in test_results:
        lines.append(f"| {label} | {name} | {row['orders']} | {row['mae_hours']:.3f} | "
                     f"{row['underestimation_hours']:.3f} | {row['underestimated']} ({row['underestimated_share']:.1%}) | "
                     f"{row['coverage']:.1%} | {row['width_hours']:.3f} |")
    lines.extend([
        "", f"Разность MAE выбранной модели и медианы равна {delta:+.3f} ч. "
        f"95%-й доверительный интервал [{bounds[0]:+.3f}, {bounds[1]:+.3f}] ч. "
        f"Парный бутстрэп выполнен по {days} суткам UTC, "
        f"{config['evaluation']['bootstrap_repeats']} повторов.", "",
        "## Версии", "",
        "```json", json.dumps(manifest, indent=2), "```", "",
        "Число доступных меток и контрольные суммы CSV сохранены в [отчёте по данным](data.json).", "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def train(config=None, output_dir=ROOT):
    if config is None:
        config = load_config()
    reports = output_dir / "reports"
    data = generate(config, output_dir / "data", reports / "data.json")
    data_report = json.loads((reports / "data.json").read_text(encoding="utf-8"))
    history = WarehouseHistory(data["warehouse_events"], config["warehouse_max_age_hours"])
    limits = (config["delivery_hours"]["min"], config["delivery_hours"]["max"])
    settings = config["evaluation"]
    _, train_features, train_actual = dataset(data, config, "train", history)
    _, valid_features, valid_actual = dataset(data, config, "validation", history)
    with threadpool_limits(limits=1):
        models = train_models(config, train_features, train_actual)
        validation = {
            name: metrics(valid_actual, predict_hours(model, valid_features, limits))
            for name, model in models.items()
        }
        best = min(validation, key=lambda name: validation[name]["mae_hours"])
        best_mae = validation[best]["mae_hours"]
        tolerance = config["training"]["simpler_model_tolerance_hours"]
        selected = next(name for name, row in validation.items()
                        if name == best or row["mae_hours"] - best_mae < tolerance)

        _, calibration_features, calibration_actual = dataset(data, config, "calibration", history)
        compared = dict.fromkeys(("median", selected))
        radii = {
            name: calibration_radius(calibration_actual, predict_hours(models[name], calibration_features, limits),
                                     settings["interval_coverage"])
            for name in compared
        }
        orders, test_features, test_actual = dataset(data, config, "test", history)
        predictions = {name: predict_hours(models[name], test_features, limits) for name in compared}

    long_distance = settings["long_route_km"]
    high_load = settings["high_warehouse_load"]
    slices = {
        "Все заказы": np.ones(len(orders), dtype=bool),
        f"От {long_distance} км": np.array([row["distance_km"] >= long_distance for row in test_features]),
        "Дождь": np.array([row["weather"] == "rain" for row in test_features]),
        f"Загрузка от {high_load}": np.array([row["warehouse_load"] >= high_load for row in test_features]),
    }
    test_results = []
    for label, mask in slices.items():
        if mask.any():
            for name, values in predictions.items():
                interval = prediction_interval(values[mask], radii[name], limits)
                test_results.append((label, name, metrics(test_actual[mask], values[mask], interval)))
    bootstrap = day_bootstrap(orders, test_actual, predictions["median"], predictions[selected],
                              settings["bootstrap_repeats"], config["seed"])
    manifest = model_manifest(config, data_report["files"], selected, radii[selected], radii["median"])
    artifact_dir = output_dir / "artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "manifest": manifest,
        "model": models[selected],
        "limits": limits,
        "fallback_hours": float(np.median(train_actual)),
        "warehouse_max_age_hours": config["warehouse_max_age_hours"],
    }
    with (artifact_dir / "model.pkl").open("wb") as file:
        pickle.dump(bundle, file, protocol=5)
    write_report(reports / "offline.md", validation, test_results, bootstrap,
                 len(calibration_actual), manifest, config)
    return bundle


if __name__ == "__main__":
    model = train()
    print(f"{model['manifest']['model']} ({model['manifest']['model_version']}) → reports/offline.md")
