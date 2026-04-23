# %% [markdown]
# # 2.1.3 Исследование стабильности (п.17–22)
#
# Для каждого варианта параметра запускаем N_RUNS прогонов с разными seed,
# фиксируем число эпох до достижения порога → сортируем → выборочный ряд.

# %% [setup]
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from runner import parallel_runs

OUT = Path(__file__).parent / "out"
OUT.mkdir(exist_ok=True)

BASE = dict(n=50, m=3, p=100, eps=0.05, th=0.95, fitness_seed=43, max_epochs=5000)
N_RUNS = 300   # 1000 по заданию; уменьшите до 100 для быстрого прогона


def build_grid(param: str, values: list, n_runs: int = N_RUNS) -> list[dict]:
    grid = []
    for v in values:
        for seed in range(n_runs):
            grid.append({**BASE, param: v, "seed": seed})
    return grid


def stability_series(df: pd.DataFrame, param: str, values: list) -> dict[str, np.ndarray]:
    """Для каждого значения параметра возвращает отсортированный ряд эпох."""
    series = {}
    for v in values:
        epochs = np.asarray(df[df[param] == v]["epochs"], dtype=np.int64)
        series[v] = np.sort(epochs)
    return series


def plot_stability(series: dict, param: str, title: str, fname: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    for label, s in series.items():
        ax.plot(s, label=str(label))
    ax.set_xlabel("Индекс (ранг прогона)")
    ax.set_ylabel("Эпох до порога")
    ax.set_title(title)
    ax.legend(title=param)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = OUT / fname
    fig.savefig(path, dpi=120)
    print(f"Сохранено: {path}")
    plt.show()


# %% [vary-n]
print("Варьирование n...")
vals_n = [20, 40, 60, 80, 100]
df_n = parallel_runs(build_grid("n", vals_n), desc="stability n")
plot_stability(stability_series(df_n, "n", vals_n), "n",
               f"Выборочный ряд — разные n (N={N_RUNS})", "stability_n.png")

# %% [vary-m]
print("Варьирование m...")
vals_m = [1, 2, 3, 5, 10]
df_m = parallel_runs(build_grid("m", vals_m), desc="stability m")
plot_stability(stability_series(df_m, "m", vals_m), "m",
               f"Выборочный ряд — разные m (N={N_RUNS})", "stability_m.png")

# %% [vary-eps]
print("Варьирование eps...")
vals_eps = [0.01, 0.02, 0.05, 0.1, 0.2, 0.4]
df_eps = parallel_runs(build_grid("eps", vals_eps), desc="stability eps")
plot_stability(stability_series(df_eps, "eps", vals_eps), "eps",
               f"Выборочный ряд — разные eps (N={N_RUNS})", "stability_eps.png")

# %% [vary-p]
print("Варьирование p...")
vals_p = [20, 50, 100, 200, 500]
df_p = parallel_runs(build_grid("p", vals_p), desc="stability p")
plot_stability(stability_series(df_p, "p", vals_p), "p",
               f"Выборочный ряд — разные p (N={N_RUNS})", "stability_p.png")

# %% [vary-th]
print("Варьирование th...")
vals_th = [0.7, 0.8, 0.9, 0.95, 0.99]
df_th = parallel_runs(build_grid("th", vals_th), desc="stability th")
plot_stability(stability_series(df_th, "th", vals_th), "th",
               f"Выборочный ряд — разные th (N={N_RUNS})", "stability_th.png")
