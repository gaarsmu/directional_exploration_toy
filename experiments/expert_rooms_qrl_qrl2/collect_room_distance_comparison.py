from __future__ import annotations

import argparse
import csv
from pathlib import Path


EXPERIMENT_DIR = Path(__file__).resolve().parent
ROOM_SIZES = (3, 5, 7)
OBSERVATIONS = (
    ("ohe", "OHE"),
    ("coord", "Coord"),
    ("bev", "BEV"),
)
ALGORITHMS = (
    ("qrl", "QRL"),
    ("qrl2", "QRL2"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect QRL/QRL2 room-center distance comparisons.")
    parser.add_argument("--experiment-dir", type=Path, default=EXPERIMENT_DIR)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def read_distances(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as file:
        return [
            row
            for row in csv.DictReader(file)
            if row["target_room"] != "total_absolute_error"
        ]


def format_estimate(estimate: float, truth: float) -> str:
    error = estimate - truth
    if abs(error) < 0.05:
        error = 0.0
    return f"{estimate:.1f} ({error:+.1f})"


def format_sum(estimates: list[float], truths: list[float]) -> str:
    estimate_sum = sum(estimates)
    absolute_error_sum = sum(abs(estimate - truth) for estimate, truth in zip(estimates, truths))
    return f"{estimate_sum:.1f} ({absolute_error_sum:.1f})"


def format_table(room_size: int, results_dir: Path) -> list[str]:
    runs: dict[tuple[str, str], list[dict[str, str]]] = {}
    for observation, _ in OBSERVATIONS:
        for algorithm, _ in ALGORITHMS:
            path = (
                results_dir
                / f"{algorithm}_rooms{room_size}_{observation}_seed0"
                / "room_center_distances.csv"
            )
            if not path.is_file():
                raise FileNotFoundError(f"Missing completed evaluation: {path}")
            runs[(observation, algorithm)] = read_distances(path)

    reference = runs[(OBSERVATIONS[0][0], ALGORITHMS[0][0])]
    room_names = [row["target_room"] for row in reference]
    truths = [float(row["true_distance"]) for row in reference]
    for key, rows in runs.items():
        if [row["target_room"] for row in rows] != room_names:
            raise ValueError(f"Room ordering differs for {key}")
        run_truths = [float(row["true_distance"]) for row in rows]
        if run_truths != truths:
            raise ValueError(f"True distances differ for {key}")

    headers = ["room", "true"]
    columns: list[tuple[str, str]] = []
    for observation, observation_label in OBSERVATIONS:
        for algorithm, algorithm_label in ALGORITHMS:
            headers.append(f"{observation_label}-{algorithm_label}")
            columns.append((observation, algorithm))

    table_rows: list[list[str]] = []
    estimates_by_column: dict[tuple[str, str], list[float]] = {}
    for column in columns:
        estimates_by_column[column] = [
            float(row["estimated_distance"]) for row in runs[column]
        ]

    for index, (room_name, truth) in enumerate(zip(room_names, truths)):
        row = [room_name, f"{truth:.1f}"]
        for column in columns:
            row.append(format_estimate(estimates_by_column[column][index], truth))
        table_rows.append(row)

    truth_sum = sum(truths)
    sum_row = ["SUM", f"{truth_sum:.1f}"]
    for column in columns:
        sum_row.append(format_sum(estimates_by_column[column], truths))
    table_rows.append(sum_row)

    widths = [
        max(len(headers[index]), *(len(row[index]) for row in table_rows))
        for index in range(len(headers))
    ]

    def render(row: list[str]) -> str:
        return "  ".join(
            value.ljust(widths[index]) if index == 0 else value.rjust(widths[index])
            for index, value in enumerate(row)
        )

    title = f"{room_size}x{room_size} rooms: center-room distances"
    return [
        title,
        "=" * len(title),
        render(headers),
        render(["-" * width for width in widths]),
        *[render(row) for row in table_rows],
        "",
    ]


def main() -> None:
    args = parse_args()
    results_dir = args.experiment_dir / "results"
    output_path = args.output or (args.experiment_dir / "room_center_distance_comparison.txt")
    lines: list[str] = []
    for room_size in ROOM_SIZES:
        lines.extend(format_table(room_size, results_dir))
    output_path.write_text("\n".join(lines))
    print(f"wrote {output_path}")


if __name__ == "__main__":
    main()
