from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", type=str, nargs="+")
    parser.add_argument("--output", type=str, default="coverage_comparison.png")
    parser.add_argument("--csv-output", type=str, default="coverage_comparison.csv")
    parser.add_argument(
        "--output-folder",
        type=str,
        default=None,
        help="Folder where combined plots are written. Defaults to the first input folder.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def read_coverage(path: Path) -> list[dict[str, float]]:
    with open(path, newline="") as file:
        reader = csv.DictReader(file)
        rows = []
        for row in reader:
            item = {
                "step": float(row["step"]),
                "covered_states": float(row["covered_states"]),
            }
            if "reachable_states" in row and row["reachable_states"] != "":
                item["reachable_states"] = float(row["reachable_states"])
            if "reached_rooms" in row and row["reached_rooms"] != "":
                item["reached_rooms"] = float(row["reached_rooms"])
            if "total_rooms" in row and row["total_rooms"] != "":
                item["total_rooms"] = float(row["total_rooms"])
            rows.append(item)
        return rows


def read_report_coverage(path: Path) -> list[dict[str, float]]:
    with open(path, newline="") as file:
        reader = csv.DictReader(file)
        rows = []
        for row in reader:
            item = {
                "step": float(row["step"]),
                "update": float(row["update"]),
                "recent_nonzero_states": float(row["recent_nonzero_states"]),
                "total_covered_states": float(row["total_covered_states"]),
            }
            if "reachable_states" in row and row["reachable_states"] != "":
                item["reachable_states"] = float(row["reachable_states"])
            if "reached_rooms" in row and row["reached_rooms"] != "":
                item["reached_rooms"] = float(row["reached_rooms"])
            if "total_rooms" in row and row["total_rooms"] != "":
                item["total_rooms"] = float(row["total_rooms"])
            rows.append(item)
        return rows


def infer_algorithm(run_dir: Path) -> str:
    command_path = run_dir / "command.json"
    if not command_path.exists():
        return run_dir.name.split("_seed")[0]

    command = load_json(command_path)
    script = next((item for item in command if item.endswith(".py")), "")
    args = command_to_args(command)
    if script.endswith("run_wang_iqe_experiment.py"):
        direction_selection = args.get("direction-selection", "random")
        direction_mode = args.get("direction-mode", "learned")
        if direction_selection == "covariance":
            algorithm = "Wang IQE covariance directions"
        else:
            algorithm = "Wang IQE random directions"
        if direction_mode == "natural":
            algorithm += " + natural"
        if bool(args.get("track-direction-progress", False)):
            algorithm += " + progress reset"
        return algorithm
    if script.endswith("run_wang_iqe_gridworld_experiment.py"):
        direction_update = args.get("direction-update", "fixed")
        update_suffix = {
            "fixed": "",
            "radial_start": " + radial start",
            "radial_mean": " + radial mean",
            "less_visited_target": " + less-visited target",
        }.get(str(direction_update), f" + {direction_update}")
        if args.get("agent") == "qrl_directional":
            algorithm = "QRL directional"
            qrl_direction_mode = args.get("qrl-direction-mode", "learned")
            algorithm += f" {qrl_direction_mode}"
            observation_type = args.get("observation-type", "one_hot")
            observation_label = {
                "bev": "BEV",
                "coord": "coord",
                "one_hot": "OHE",
            }.get(str(observation_type), str(observation_type))
            algorithm += f" {observation_label}"
            algorithm += update_suffix
            return algorithm
        if args.get("agent") == "td_iqe_v2":
            direction_selection = args.get("direction-selection", "random")
            direction_mode = args.get("direction-mode", "learned")
            algorithm = "TD-IQE v2"
            if direction_selection == "covariance":
                algorithm += " covariance"
            else:
                algorithm += " random"
            if direction_mode == "natural":
                algorithm += " + natural"
            else:
                algorithm += " + learned"
            if bool(args.get("track-direction-progress", False)):
                algorithm += " + progress reset"
            algorithm += update_suffix
            return algorithm
        direction_selection = args.get("direction-selection", "random")
        direction_mode = args.get("direction-mode", "natural")
        iqe_loss_mode = args.get("iqe-loss-mode", "single_goal")
        algorithm = "IQE directional"
        if iqe_loss_mode == "matrix_future":
            algorithm += " matrix future"
        else:
            algorithm += " single goal"
        if direction_selection == "covariance":
            algorithm += " covariance"
        else:
            algorithm += " random"
        if direction_mode == "natural":
            algorithm += " + natural"
        else:
            algorithm += " + learned"
        if bool(args.get("track-direction-progress", False)):
            algorithm += " + progress reset"
        algorithm += update_suffix
        ablation_names = {
            "baseline_old_like": "baseline old-like",
            "one_step_only": "one-step only",
            "batch128_only": "batch128 only",
            "gauss_sampler_only": "gauss sampler only",
            "all_three": "all three",
        }
        ablation_name = next(
            (
                label
                for marker, label in ablation_names.items()
                if marker in run_dir.name
            ),
            None,
        )
        if ablation_name is not None or run_dir.name.startswith("wang_iqe_gridworld_ablate_"):
            one_step = args.get("one-step-state-loss-weight", "default")
            batch_size = args.get("train-batch-size", "default")
            sampler = args.get("random-direction-sampler", "default")
            prefix = f" {ablation_name}" if ablation_name is not None else ""
            algorithm += f"{prefix} [one={one_step}, B={batch_size}, sampler={sampler}]"
        return algorithm
    if script.endswith("run_wang_iqe_pointmaze_experiment.py"):
        direction_selection = args.get("direction-selection", "random")
        direction_mode = args.get("direction-mode", "natural")
        algorithm = "PointMaze IQE"
        algorithm += " random" if direction_selection == "random" else f" {direction_selection}"
        algorithm += " + natural" if direction_mode == "natural" else " + learned"
        if bool(args.get("track-direction-progress", False)):
            algorithm += " + progress reset"
        return algorithm
    if script.endswith("run_sun_pointmaze_experiment.py"):
        return f"PointMaze SUN {args.get('sun-config', 'unknown')}"
    if script.endswith("run_experiment_sun.py"):
        return f"SUN {args.get('sun-config', 'unknown')}"
    if script.endswith("run_sun_experiment.py"):
        if args.get("value-architecture") == "iqe":
            return "SUN + IQE"
        return "SUN"
    if not script.endswith("run_mrn_experiment.py"):
        return run_dir.name.split("_seed")[0]

    direction_selection = args.get("direction-selection", "random")
    tracks_progress = bool(args.get("track-direction-progress", False))
    uses_iqe = args.get("value-architecture") == "iqe"
    uses_batched_iqe = bool(args.get("iqe-batch-training", False))
    if direction_selection == "covariance":
        algorithm = "Covariance directions"
    else:
        algorithm = "Random directions"
    if tracks_progress:
        algorithm += " + progress reset"
    if uses_iqe:
        algorithm += " + IQE"
    if uses_batched_iqe:
        algorithm += " + batched training"
    return algorithm


def command_to_args(command: list[str]) -> dict[str, str | bool]:
    args: dict[str, str | bool] = {}
    index = 0
    while index < len(command):
        token = command[index]
        if not token.startswith("--"):
            index += 1
            continue
        key = token[2:]
        if index + 1 >= len(command) or command[index + 1].startswith("--"):
            args[key] = True
            index += 1
        else:
            args[key] = command[index + 1]
            index += 2
    return args


def collect_runs(folder: Path) -> dict[str, list[dict[str, Any]]]:
    runs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for run_dir in sorted(path for path in folder.iterdir() if path.is_dir()):
        coverage_path = run_dir / "coverage_history.csv"
        report_coverage_path = run_dir / "report_coverage_history.csv"
        summary_path = run_dir / "experiment_summary.json"
        if not coverage_path.exists() or not summary_path.exists():
            continue

        summary = load_json(summary_path)
        runs[infer_algorithm(run_dir)].append(
            {
                "name": run_dir.name,
                "coverage": read_coverage(coverage_path),
                "report_coverage": (
                    read_report_coverage(report_coverage_path)
                    if report_coverage_path.exists()
                    else []
                ),
                "left_first": summary.get("left_first_visit_step"),
                "right_first": summary.get("right_first_visit_step"),
            }
        )
    return runs


def collect_runs_from_folders(folders: list[Path]) -> dict[str, list[dict[str, Any]]]:
    combined: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for folder in folders:
        for algorithm, runs in collect_runs(folder).items():
            combined[algorithm].extend(runs)
    return combined


def aggregate_coverage(runs: list[dict[str, Any]]) -> list[dict[str, float]]:
    by_step: dict[float, dict[str, list[float]]] = defaultdict(
        lambda: {
            "covered_states": [],
            "reachable_states": [],
            "reached_rooms": [],
            "total_rooms": [],
        }
    )
    for run in runs:
        for point in run["coverage"]:
            by_step[point["step"]]["covered_states"].append(point["covered_states"])
            if "reachable_states" in point:
                by_step[point["step"]]["reachable_states"].append(point["reachable_states"])
            if "reached_rooms" in point:
                by_step[point["step"]]["reached_rooms"].append(point["reached_rooms"])
            if "total_rooms" in point:
                by_step[point["step"]]["total_rooms"].append(point["total_rooms"])
    aggregates = []
    for step, values in sorted(by_step.items()):
        item = {
            "step": step,
            "mean_coverage": mean(values["covered_states"]),
            "std_coverage": pstdev(values["covered_states"]),
            "num_runs": float(len(values["covered_states"])),
        }
        if values["reached_rooms"]:
            item["mean_reached_rooms"] = mean(values["reached_rooms"])
            item["std_reached_rooms"] = pstdev(values["reached_rooms"])
        if values["reachable_states"]:
            item["mean_reachable_states"] = mean(values["reachable_states"])
        if values["total_rooms"]:
            item["mean_total_rooms"] = mean(values["total_rooms"])
        aggregates.append(item)
    return aggregates


def aggregate_report_coverage(runs: list[dict[str, Any]]) -> list[dict[str, float]]:
    by_step: dict[float, dict[str, list[float]]] = defaultdict(
        lambda: {
            "recent_nonzero_states": [],
            "total_covered_states": [],
            "reached_rooms": [],
            "total_rooms": [],
            "reachable_states": [],
        }
    )
    for run in runs:
        for point in run["report_coverage"]:
            by_step[point["step"]]["recent_nonzero_states"].append(
                point["recent_nonzero_states"]
            )
            by_step[point["step"]]["total_covered_states"].append(
                point["total_covered_states"]
            )
            if "reached_rooms" in point:
                by_step[point["step"]]["reached_rooms"].append(point["reached_rooms"])
            if "total_rooms" in point:
                by_step[point["step"]]["total_rooms"].append(point["total_rooms"])
            if "reachable_states" in point:
                by_step[point["step"]]["reachable_states"].append(point["reachable_states"])
    aggregates = []
    for step, values in sorted(by_step.items()):
        if not values["recent_nonzero_states"]:
            continue
        item = {
            "step": step,
            "mean_recent_nonzero_states": mean(values["recent_nonzero_states"]),
            "std_recent_nonzero_states": pstdev(values["recent_nonzero_states"]),
            "mean_total_covered_states": mean(values["total_covered_states"]),
            "std_total_covered_states": pstdev(values["total_covered_states"]),
            "num_runs": float(len(values["recent_nonzero_states"])),
        }
        if values["reached_rooms"]:
            item["mean_reached_rooms"] = mean(values["reached_rooms"])
            item["std_reached_rooms"] = pstdev(values["reached_rooms"])
        if values["total_rooms"]:
            item["mean_total_rooms"] = mean(values["total_rooms"])
        if values["reachable_states"]:
            item["mean_reachable_states"] = mean(values["reachable_states"])
        aggregates.append(item)
    return aggregates


def mean_marker_step(runs: list[dict[str, Any]], key: str) -> float | None:
    values = [
        float(run[key])
        for run in runs
        if run.get(key) is not None
    ]
    if not values:
        return None
    return mean(values)


def interpolate_coverage(points: list[dict[str, float]], marker_step: float) -> float:
    if not points:
        return 0.0
    if marker_step <= points[0]["step"]:
        return points[0]["mean_coverage"]
    for prev, curr in zip(points, points[1:]):
        if prev["step"] <= marker_step <= curr["step"]:
            span = curr["step"] - prev["step"]
            if span <= 0:
                return curr["mean_coverage"]
            weight = (marker_step - prev["step"]) / span
            return prev["mean_coverage"] + weight * (
                curr["mean_coverage"] - prev["mean_coverage"]
            )
    return points[-1]["mean_coverage"]


def max_point_value(
    aggregates: dict[str, list[dict[str, float]]],
    key: str,
) -> float | None:
    values = [
        point[key]
        for points in aggregates.values()
        for point in points
        if key in point
    ]
    if not values:
        return None
    return max(values)


def save_aggregate_csv(
    folder: Path,
    output_name: str,
    aggregates: dict[str, list[dict[str, float]]],
    runs_by_algorithm: dict[str, list[dict[str, Any]]],
) -> None:
    path = folder / output_name
    with open(path, "w", newline="") as file:
        fieldnames = [
            "algorithm",
            "step",
            "mean_coverage",
            "std_coverage",
            "mean_reachable_states",
            "mean_reached_rooms",
            "std_reached_rooms",
            "mean_total_rooms",
            "num_runs",
            "mean_left_first_step",
            "mean_right_first_step",
        ]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for algorithm, points in aggregates.items():
            left = mean_marker_step(runs_by_algorithm[algorithm], "left_first")
            right = mean_marker_step(runs_by_algorithm[algorithm], "right_first")
            for point in points:
                writer.writerow(
                    {
                        "algorithm": algorithm,
                        "step": point["step"],
                        "mean_coverage": point["mean_coverage"],
                        "std_coverage": point["std_coverage"],
                        "mean_reachable_states": point.get("mean_reachable_states", ""),
                        "mean_reached_rooms": point.get("mean_reached_rooms", ""),
                        "std_reached_rooms": point.get("std_reached_rooms", ""),
                        "mean_total_rooms": point.get("mean_total_rooms", ""),
                        "num_runs": point["num_runs"],
                        "mean_left_first_step": left,
                        "mean_right_first_step": right,
                    }
                )


def plot_coverage(
    folder: Path,
    output_name: str,
    aggregates: dict[str, list[dict[str, float]]],
    runs_by_algorithm: dict[str, list[dict[str, Any]]],
) -> None:
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(9, 5), constrained_layout=True)
    color_cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for color_index, (algorithm, points) in enumerate(aggregates.items()):
        color = color_cycle[color_index % len(color_cycle)]
        steps = [point["step"] for point in points]
        coverage = [point["mean_coverage"] for point in points]
        std = [point["std_coverage"] for point in points]
        axis.plot(steps, coverage, label=algorithm, color=color, linewidth=2)
        axis.fill_between(
            steps,
            [value - deviation for value, deviation in zip(coverage, std)],
            [value + deviation for value, deviation in zip(coverage, std)],
            color=color,
            alpha=0.18,
            linewidth=0,
        )

        left = mean_marker_step(runs_by_algorithm[algorithm], "left_first")
        if left is not None:
            axis.scatter(
                [left],
                [interpolate_coverage(points, left)],
                marker="^",
                color=color,
                s=80,
                edgecolor="black",
                linewidth=0.8,
                zorder=3,
            )

        right = mean_marker_step(runs_by_algorithm[algorithm], "right_first")
        if right is not None:
            axis.scatter(
                [right],
                [interpolate_coverage(points, right)],
                marker="s",
                color=color,
                s=70,
                edgecolor="black",
                linewidth=0.8,
                zorder=3,
            )

    max_states = max_point_value(aggregates, "mean_reachable_states")
    if max_states is not None:
        axis.axhline(
            max_states,
            color="black",
            linestyle="--",
            linewidth=1.2,
            alpha=0.65,
            label=f"max reachable states ({max_states:.0f})",
        )

    axis.set_title("State coverage over time")
    axis.set_xlabel("environment steps")
    axis.set_ylabel("covered states")
    axis.grid(True, alpha=0.3)
    axis.legend()
    fig.savefig(folder / output_name, dpi=160)
    plt.close(fig)


def plot_room_coverage(
    folder: Path,
    output_name: str,
    aggregates: dict[str, list[dict[str, float]]],
) -> None:
    import matplotlib.pyplot as plt

    has_rooms = any(
        any("mean_reached_rooms" in point for point in points)
        for points in aggregates.values()
    )
    if not has_rooms:
        return

    fig, axis = plt.subplots(figsize=(9, 5), constrained_layout=True)
    color_cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for color_index, (algorithm, points) in enumerate(aggregates.items()):
        room_points = [point for point in points if "mean_reached_rooms" in point]
        if not room_points:
            continue
        color = color_cycle[color_index % len(color_cycle)]
        steps = [point["step"] for point in room_points]
        rooms = [point["mean_reached_rooms"] for point in room_points]
        std = [point.get("std_reached_rooms", 0.0) for point in room_points]
        axis.plot(steps, rooms, label=algorithm, color=color, linewidth=2)
        axis.fill_between(
            steps,
            [value - deviation for value, deviation in zip(rooms, std)],
            [value + deviation for value, deviation in zip(rooms, std)],
            color=color,
            alpha=0.18,
            linewidth=0,
        )
    max_rooms = max_point_value(aggregates, "mean_total_rooms")
    if max_rooms is not None:
        axis.axhline(
            max_rooms,
            color="black",
            linestyle="--",
            linewidth=1.2,
            alpha=0.65,
            label=f"max rooms ({max_rooms:.0f})",
        )
    axis.set_title("Room coverage over time")
    axis.set_xlabel("environment steps")
    axis.set_ylabel("rooms reached")
    axis.grid(True, alpha=0.3)
    axis.legend()
    fig.savefig(folder / output_name, dpi=160)
    plt.close(fig)


def save_report_coverage_csv(
    folder: Path,
    runs_by_algorithm: dict[str, list[dict[str, Any]]],
) -> dict[str, list[dict[str, float]]]:
    aggregates = {
        algorithm: aggregate_report_coverage(runs)
        for algorithm, runs in runs_by_algorithm.items()
    }
    with open(folder / "report_coverage_comparison.csv", "w", newline="") as file:
        fieldnames = [
            "algorithm",
            "step",
            "mean_recent_nonzero_states",
            "std_recent_nonzero_states",
            "mean_total_covered_states",
            "std_total_covered_states",
            "mean_reachable_states",
            "mean_reached_rooms",
            "std_reached_rooms",
            "mean_total_rooms",
            "num_runs",
        ]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for algorithm, points in aggregates.items():
            for point in points:
                writer.writerow({"algorithm": algorithm, **point})
    return aggregates


def safe_filename(name: str) -> str:
    return (
        name.lower()
        .replace(" ", "_")
        .replace("/", "_")
        .replace("-", "_")
        .replace("+", "plus")
    )


def plot_report_coverage_by_algorithm(
    folder: Path,
    aggregates: dict[str, list[dict[str, float]]],
    runs_by_algorithm: dict[str, list[dict[str, Any]]],
) -> None:
    import matplotlib.pyplot as plt

    for algorithm, points in aggregates.items():
        if not points:
            continue
        steps = [point["step"] for point in points]
        recent_mean = [point["mean_recent_nonzero_states"] for point in points]
        total_mean = [point["mean_total_covered_states"] for point in points]

        has_rooms = any("mean_reached_rooms" in point for point in points)
        max_states = max_point_value({algorithm: points}, "mean_reachable_states")
        max_rooms = max_point_value({algorithm: points}, "mean_total_rooms")
        n_cols = 3 if has_rooms else 2
        fig, axes = plt.subplots(1, n_cols, figsize=(6.5 * n_cols, 4), constrained_layout=True)
        axes = list(axes)
        for run in runs_by_algorithm[algorithm]:
            report_points = run["report_coverage"]
            if not report_points:
                continue
            run_steps = [point["step"] for point in report_points]
            axes[0].plot(
                run_steps,
                [point["recent_nonzero_states"] for point in report_points],
                alpha=0.35,
                linewidth=0.9,
            )
            axes[1].plot(
                run_steps,
                [point["total_covered_states"] for point in report_points],
                alpha=0.35,
                linewidth=0.9,
            )
            if has_rooms:
                axes[2].plot(
                    run_steps,
                    [point.get("reached_rooms", 0.0) for point in report_points],
                    alpha=0.35,
                    linewidth=0.9,
                )
        axes[0].plot(steps, recent_mean, label="mean", color="black", linewidth=2)
        axes[1].plot(steps, total_mean, label="mean", color="black", linewidth=2)
        if max_states is not None:
            axes[0].axhline(max_states, color="black", linestyle="--", linewidth=1.0, alpha=0.55, label="max states")
            axes[1].axhline(max_states, color="black", linestyle="--", linewidth=1.0, alpha=0.55, label="max states")
        axes[0].set_title("recent non-zero states")
        axes[1].set_title("total covered states")
        if has_rooms:
            room_mean = [point.get("mean_reached_rooms", 0.0) for point in points]
            axes[2].plot(steps, room_mean, label="mean", color="black", linewidth=2)
            if max_rooms is not None:
                axes[2].axhline(max_rooms, color="black", linestyle="--", linewidth=1.0, alpha=0.55, label="max rooms")
            axes[2].set_title("rooms reached")
        for axis in axes:
            axis.set_xlabel("environment steps")
            axis.set_ylabel("states")
            axis.grid(True, alpha=0.3)
            axis.legend()
        fig.suptitle(f"{algorithm}: report coverage by run")
        fig.savefig(folder / f"report_coverage_{safe_filename(algorithm)}.png", dpi=160)
        plt.close(fig)


def main() -> None:
    args = parse_args()
    folders = [Path(folder) for folder in args.folders]
    output_folder = Path(args.output_folder) if args.output_folder else folders[0]
    output_folder.mkdir(parents=True, exist_ok=True)
    runs_by_algorithm = collect_runs_from_folders(folders)
    if not runs_by_algorithm:
        raise SystemExit(f"No completed runs found in {', '.join(str(folder) for folder in folders)}.")

    aggregates = {
        algorithm: aggregate_coverage(runs)
        for algorithm, runs in runs_by_algorithm.items()
    }
    save_aggregate_csv(output_folder, args.csv_output, aggregates, runs_by_algorithm)
    plot_coverage(output_folder, args.output, aggregates, runs_by_algorithm)
    plot_room_coverage(output_folder, "room_coverage_comparison.png", aggregates)
    report_aggregates = save_report_coverage_csv(output_folder, runs_by_algorithm)
    plot_report_coverage_by_algorithm(output_folder, report_aggregates, runs_by_algorithm)


if __name__ == "__main__":
    main()
