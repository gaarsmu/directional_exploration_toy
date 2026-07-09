from __future__ import annotations

import argparse
import fnmatch
import os
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


ALGORITHM_SCRIPTS = {
    "mrn": "run_mrn_experiment.py",
    "sun_mrn": "run_sun_experiment.py",
    "wang_iqe_directional": "run_wang_iqe_experiment.py",
    "wang_iqe_gridworld": "run_wang_iqe_gridworld_experiment.py",
    "wang_iqe_pointmaze": "run_wang_iqe_pointmaze_experiment.py",
    "sun_tabular_gridworld": "run_experiment_sun.py",
    "sun_pointmaze": "run_sun_pointmaze_experiment.py",
    "discounted": "run_experiment.py",
}
BOOLEAN_OPTIONAL_FLAGS = {
    "use_goal_enc",
    "encoding_layer_norm",
}
PROGRESS_FILE_SCRIPTS = {
    "run_mrn_experiment.py",
    "run_sun_experiment.py",
    "run_wang_iqe_experiment.py",
    "run_wang_iqe_gridworld_experiment.py",
    "run_wang_iqe_pointmaze_experiment.py",
    "run_experiment_sun.py",
    "run_sun_pointmaze_experiment.py",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=str)
    parser.add_argument(
        "--include",
        action="append",
        default=[],
        help="Run only experiment names matching this shell-style pattern. Repeatable.",
    )
    return parser.parse_args()


def resolve_config_path(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_file():
        return candidate

    json_files = sorted(candidate.glob("*.json"))
    json_files = [
        path
        for path in json_files
        if path.name not in {"batch_summary.json", "batch_config.json"}
    ]
    if len(json_files) != 1:
        raise ValueError(
            f"Expected exactly one JSON config in {candidate}, found {len(json_files)}."
        )
    return json_files[0]


def load_config(path: str | Path) -> tuple[dict[str, Any], Path]:
    config_path = resolve_config_path(path)
    text = config_path.read_text()
    if config_path.suffix.lower() == ".json":
        return json.loads(text), config_path

    try:
        import yaml
    except ImportError as error:
        raise ImportError(
            "YAML config requires PyYAML. Use a .json config or install pyyaml."
        ) from error
    return yaml.safe_load(text), config_path


def make_command(script: Path, args: dict[str, Any]) -> list[str]:
    command = [sys.executable, str(script)]
    for key, value in args.items():
        flag = f"--{key.replace('_', '-')}"
        if value is None:
            continue
        if isinstance(value, bool):
            if value:
                command.append(flag)
            elif key in BOOLEAN_OPTIONAL_FLAGS:
                command.append(f"--no-{key.replace('_', '-')}")
        elif isinstance(value, (list, tuple)):
            command.append(flag)
            command.extend(str(item) for item in value)
        else:
            command.extend([flag, str(value)])
    return command


def resolve_script(experiment: dict[str, Any], root: Path) -> Path:
    if experiment.get("script"):
        return root / experiment["script"]
    algorithm = experiment.get("algorithm", "mrn")
    if algorithm not in ALGORITHM_SCRIPTS:
        raise ValueError(f"Unknown algorithm '{algorithm}'. Use script=... for custom runs.")
    return root / ALGORITHM_SCRIPTS[algorithm]


def expand_experiments(config: dict[str, Any]) -> list[dict[str, Any]]:
    if "experiments" in config:
        return config["experiments"]

    shared_args = dict(config.get("shared_args", {}))
    expanded = []
    for algorithm_config in config["algorithms"]:
        algorithm = algorithm_config.get("algorithm", "mrn")
        algorithm_args = dict(shared_args)
        algorithm_args.update(algorithm_config.get("args", {}))
        variants = algorithm_config.get("variants") or [{}]

        seeds = algorithm_config.get("seeds")
        copies = int(algorithm_config.get("copies", 1))
        if seeds is None:
            seeds = [algorithm_args.get("seed", copy_index) for copy_index in range(copies)]

        for variant_index, variant in enumerate(variants):
            variant_args = dict(algorithm_args)
            variant_args.update(variant.get("args", {}))
            variant_name = variant.get("name", f"variant{variant_index}")
            for copy_index, seed in enumerate(seeds):
                args = dict(variant_args)
                if seed is not None:
                    args["seed"] = seed
                if (
                    algorithm == "wang_iqe_gridworld"
                    and args.get("agent", "wang_iqe") == "wang_iqe"
                    and args.get("max_episode_steps") is not None
                ):
                    args["max_q_value"] = args["max_episode_steps"]

                name_template = algorithm_config.get("name", algorithm)
                name = name_template.format(
                    algorithm=algorithm,
                    seed=seed,
                    copy=copy_index,
                    variant=variant_name,
                    **variant,
                )
                if len(seeds) > 1 and "{seed" not in name_template and "{copy" not in name_template:
                    name = f"{name}_seed{seed}"
                if not name.startswith(f"{algorithm}_"):
                    name = f"{algorithm}_{name}"

                expanded.append(
                    {
                        "name": name,
                        "algorithm": algorithm,
                        "script": algorithm_config.get("script"),
                        "resource_type": algorithm_config.get("resource_type"),
                        "args": args,
                    }
                )
    return expanded


def launch_experiment(
    experiment: dict[str, Any],
    root: Path,
    output_dir: Path,
    cuda_device: int | None = None,
) -> subprocess.Popen[Any]:
    name = experiment["name"]
    exp_dir = output_dir / name
    exp_dir.mkdir(parents=True, exist_ok=True)

    args = dict(experiment.get("args", {}))
    args["eval_dir"] = str(exp_dir)

    script = resolve_script(experiment, root)
    if script.name in PROGRESS_FILE_SCRIPTS:
        args["progress_file"] = str(exp_dir / "progress.jsonl")
    command = make_command(script, args)

    (exp_dir / "command.json").write_text(json.dumps(command, indent=2))
    stdout = open(exp_dir / "stdout.log", "w")
    stderr = open(exp_dir / "stderr.log", "w")
    env = os.environ.copy()
    if cuda_device is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(cuda_device)
    process = subprocess.Popen(command, cwd=root, stdout=stdout, stderr=stderr, env=env)
    process._codex_stdout = stdout  # type: ignore[attr-defined]
    process._codex_stderr = stderr  # type: ignore[attr-defined]
    process._codex_name = name  # type: ignore[attr-defined]
    process._codex_progress_file = exp_dir / "progress.jsonl"  # type: ignore[attr-defined]
    process._codex_seen_progress = 0  # type: ignore[attr-defined]
    process._codex_cuda_device = cuda_device  # type: ignore[attr-defined]
    return process


def close_process_logs(process: subprocess.Popen[Any]) -> None:
    stdout = getattr(process, "_codex_stdout", None)
    stderr = getattr(process, "_codex_stderr", None)
    if stdout is not None:
        stdout.close()
    if stderr is not None:
        stderr.close()


def read_new_progress_events(process: subprocess.Popen[Any]) -> list[dict[str, Any]]:
    progress_file = getattr(process, "_codex_progress_file", None)
    if progress_file is None or not progress_file.exists():
        return []

    seen = getattr(process, "_codex_seen_progress", 0)
    lines = progress_file.read_text().splitlines()
    new_lines = lines[seen:]
    process._codex_seen_progress = len(lines)  # type: ignore[attr-defined]

    events = []
    for line in new_lines:
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events


def print_progress_events(process: subprocess.Popen[Any]) -> None:
    name = getattr(process, "_codex_name", "<unknown>")
    for event in read_new_progress_events(process):
        event_type = event.get("event")
        step = event.get("step")
        if event_type == "started":
            print(f"experiment {name} started", flush=True)
        elif event_type == "eval_completed":
            eval_count = event.get("eval_count")
            print(
                f"eval {eval_count} at step {step} of experiment {name} completed",
                flush=True,
            )
        elif event_type == "finished":
            print(f"experiment {name} finished at step {step}", flush=True)


def batch_print(message: str, quiet: bool) -> None:
    if not quiet:
        print(message, flush=True)


def run_batch(
    config: dict[str, Any],
    config_path: Path,
    root: Path,
    include_patterns: list[str] | None = None,
) -> None:
    if "output_dir" in config:
        output_dir = Path(config["output_dir"])
    else:
        output_dir = config_path.parent
    if not output_dir.is_absolute() and "output_dir" in config:
        output_dir = config_path.parent / output_dir
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "batch_config.json").write_text(json.dumps(config, indent=2))
    quiet = bool(config.get("quiet", False))

    experiments = expand_experiments(config)
    include_patterns = include_patterns or []
    if include_patterns:
        experiments = [
            experiment
            for experiment in experiments
            if any(
                fnmatch.fnmatch(experiment["name"], pattern)
                for pattern in include_patterns
            )
        ]
        if not experiments:
            raise ValueError(
                f"No experiments matched include patterns: {include_patterns}"
            )
    max_parallel = int(config.get("max_parallel", 1))
    max_parallel_cpu = int(config.get("max_parallel_cpu", max_parallel))
    gpu_devices = list(config.get("gpu_devices", []))
    max_parallel_gpu = int(config.get("max_parallel_gpu", len(gpu_devices)))
    if not gpu_devices and max_parallel_gpu > 0:
        gpu_devices = list(range(max_parallel_gpu))
    rerun_completed = bool(config.get("rerun_completed", False))

    pending = []
    skipped = []
    for experiment in experiments:
        summary_path = output_dir / experiment["name"] / "experiment_summary.json"
        if summary_path.exists() and not rerun_completed:
            skipped.append(experiment["name"])
            batch_print(f"experiment {experiment['name']} already completed; skipping", quiet)
        else:
            pending.append(experiment)
    running_cpu: list[subprocess.Popen[Any]] = []
    running_gpu: list[subprocess.Popen[Any]] = []
    failures: list[tuple[str, int]] = []

    def experiment_resource_type(experiment: dict[str, Any]) -> str:
        if experiment.get("resource_type"):
            return experiment["resource_type"]
        algorithm = experiment.get("algorithm", "")
        if algorithm in {"sun_tabular_gridworld", "sun_pointmaze"}:
            return "cpu"
        return "gpu"

    def handle_finished(processes: list[subprocess.Popen[Any]]) -> list[subprocess.Popen[Any]]:
        still_running = []
        for process in processes:
            if not quiet:
                print_progress_events(process)
            return_code = process.poll()
            if return_code is None:
                still_running.append(process)
                continue

            name = getattr(process, "_codex_name", "<unknown>")
            close_process_logs(process)
            if return_code != 0:
                failures.append((name, return_code))
            batch_print(f"process for experiment {name} exited with return_code={return_code}", quiet)
        return still_running

    while pending or running_cpu or running_gpu:
        running_cpu = handle_finished(running_cpu)
        running_gpu = handle_finished(running_gpu)

        free_gpus = [
            device for device in gpu_devices
            if device not in {
                getattr(process, "_codex_cuda_device", None)
                for process in running_gpu
            }
        ]

        launched_any = True
        while pending and launched_any:
            launched_any = False
            for index, experiment in list(enumerate(pending)):
                resource_type = experiment_resource_type(experiment)
                if resource_type == "cpu":
                    if len(running_cpu) >= max_parallel_cpu:
                        continue
                    pending.pop(index)
                    process = launch_experiment(experiment, root, output_dir)
                    running_cpu.append(process)
                    batch_print(f"experiment {experiment['name']} launched", quiet)
                    launched_any = True
                    break
                if resource_type == "gpu":
                    if len(running_gpu) >= max_parallel_gpu or not free_gpus:
                        continue
                    pending.pop(index)
                    cuda_device = free_gpus.pop(0)
                    process = launch_experiment(experiment, root, output_dir, cuda_device=cuda_device)
                    running_gpu.append(process)
                    batch_print(
                        f"experiment {experiment['name']} launched on CUDA_VISIBLE_DEVICES={cuda_device}",
                        quiet,
                    )
                    launched_any = True
                    break
                raise ValueError(f"Unknown resource_type '{resource_type}' for {experiment['name']}")

        if running_cpu or running_gpu or pending:
            time.sleep(1.0)

    summary = {
        "description": config.get("description", ""),
        "include_patterns": include_patterns,
        "num_experiments": len(experiments),
        "experiments": [experiment["name"] for experiment in experiments],
        "num_skipped_completed": len(skipped),
        "skipped_completed": skipped,
        "num_failures": len(failures),
        "failures": failures,
    }
    (output_dir / "batch_summary.json").write_text(json.dumps(summary, indent=2))
    if failures:
        raise SystemExit(f"Batch finished with failures: {failures}")


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parent
    config, config_path = load_config(args.folder)
    run_batch(config, config_path, root, include_patterns=args.include)


if __name__ == "__main__":
    main()
