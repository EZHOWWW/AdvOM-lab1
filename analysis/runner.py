"""
runner.py — запуск бинаря advom-lab1 из Python.

Ключевые функции:
  run_ga(**kwargs) -> dict          — один прогон, результат кэшируется на диск
  parallel_runs(grid) -> DataFrame  — параллельно по списку dict-ов с kwargs
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import pandas as pd
from tqdm import tqdm

_REPO = Path(__file__).parent.parent.resolve()
BINARY = _REPO / "target" / "release" / "advom-lab1"
CACHE_DIR = Path(__file__).parent / ".cache"
CACHE_DIR.mkdir(exist_ok=True)


def _ensure_binary() -> None:
    if not BINARY.exists():
        print("Бинарь не найден, запускаю cargo build --release...", file=sys.stderr)
        subprocess.run(
            ["cargo", "build", "--release"],
            cwd=_REPO,
            check=True,
        )


def _build_argv(kwargs: dict) -> list[str]:
    argv = [str(BINARY)]
    bool_flags = {"quiet", "stats_json"}
    for k, v in kwargs.items():
        flag = "--" + k.replace("_", "-")
        if k in bool_flags:
            if v:
                argv.append(flag)
        else:
            argv.extend([flag, str(v)])
    argv.append("--stats-json")
    return argv


def _cache_key(argv: list[str]) -> str:
    return hashlib.md5(" ".join(argv).encode()).hexdigest()


def _run_single(argv: list[str], log_path: Optional[Path]) -> dict:
    """Вызов subprocess, парсинг JSON из stdout."""
    _ensure_binary()
    if log_path:
        argv = argv + ["--log", str(log_path)]
    result = subprocess.run(argv, capture_output=True, text=True, check=True)
    return json.loads(result.stdout.strip())


def run_ga(
    n: int = 50,
    m: int = 3,
    p: int = 100,
    eps: float = 0.05,
    th: float = 0.95,
    seed: int = 42,
    fitness_seed: int = 43,
    mutation: str = "single",
    k: int = 4,
    t: int = 4,
    crossover: str = "random",
    max_epochs: int = 100_000,
    log: Optional[str] = None,
    _cache: bool = True,
) -> dict:
    """
    Запускает один прогон ГА и возвращает dict с полями:
      stop, epochs, best, elapsed_s, ops.*, alloc.*

    При log=<path> туда пишется JSONL-лог популяций (каждая эпоха).
    _cache=True: кэшировать на диск по хэшу аргументов (игнорируется если log задан).
    """
    kwargs = dict(
        n=n, m=m, p=p, eps=eps, th=th, seed=seed, fitness_seed=fitness_seed,
        mutation=mutation, k=k, t=t, crossover=crossover, max_epochs=max_epochs,
    )
    argv = _build_argv(kwargs)

    use_cache = _cache and log is None
    cache_file: Optional[Path] = None
    if use_cache:
        cache_file = CACHE_DIR / (_cache_key(argv) + ".json")
        if cache_file.exists():
            return json.loads(cache_file.read_text())

    log_path = Path(log) if log else None
    data = _run_single(argv, log_path)
    data.update(kwargs)  # добавляем входные параметры в результат

    if use_cache and cache_file is not None:
        cache_file.write_text(json.dumps(data))
    return data


def _worker(item: dict) -> dict:
    """Вспомогательная функция для ProcessPoolExecutor (должна быть pickle-able)."""
    return run_ga(**item)


def parallel_runs(
    param_grid: list[dict],
    workers: Optional[int] = None,
    desc: str = "runs",
) -> pd.DataFrame:
    """
    Параллельно выполняет список прогонов.

    param_grid — список dict-ов, каждый передаётся в run_ga() как **kwargs.
    Возвращает DataFrame с одной строкой на прогон.
    """
    if workers is None:
        workers = min(os.cpu_count() or 4, 8)

    results: list[dict] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_worker, item): item for item in param_grid}
        for fut in tqdm(as_completed(futures), total=len(futures), desc=desc):
            results.append(fut.result())

    return pd.DataFrame(results)


# ── smoke test ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        print("Smoke-прогон...")
        r = run_ga(n=30, p=50, max_epochs=500, _cache=False)
        print(json.dumps(r, indent=2))
        assert r["epochs"] > 0
        assert 0.0 <= r["best"] <= 1.0
        assert r["elapsed_s"] > 0
        print("OK")
