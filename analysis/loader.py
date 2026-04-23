"""
loader.py — чтение JSONL-логов популяций и вычисление метрик качества.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def load_jsonl(path: str | Path) -> tuple[np.ndarray, list[np.ndarray]]:
    """
    Читает JSONL-лог (формат {"epoch":N,"f":[...]}) и возвращает:
      epochs — 1-D массив номеров эпох
      fitnesses — list[np.ndarray], fitnesses[i] — вектор фитнесов эпохи i

    Размер популяции может меняться между эпохами (edge case), поэтому
    fitnesses — список, а не прямоугольная матрица.
    """
    epochs = []
    fitnesses = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            epochs.append(obj["epoch"])
            fitnesses.append(np.array(obj["f"], dtype=np.float64))
    return np.array(epochs, dtype=np.int64), fitnesses


def quality_q1(fitnesses: list[np.ndarray]) -> np.ndarray:
    """
    Качество популяции (п.10 задачи): для каждой эпохи берём среднее
    значений первой квартили (т.е. значения ≤ q25).

    Возвращает 1-D массив длиной len(fitnesses).
    """
    q = np.empty(len(fitnesses))
    for i, f in enumerate(fitnesses):
        q25 = np.quantile(f, 0.25)
        mask = f <= q25
        q[i] = float(np.mean(f[mask])) if mask.any() else float(np.mean(f))
    return q
