# %% [markdown]
# # 2.1.2 Исследование качества популяции (п.11–16)
#
# Метрика качества — среднее первой квартили фитнесов по эпохам (п.10).
# Для каждого параметра запускаем один прогон с логированием (--log),
# читаем JSONL и строим кривую quality vs epoch.

# %% [setup]
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import tempfile
import matplotlib.pyplot as plt
import numpy as np
from loader import load_jsonl, quality_q1
from runner import run_ga

OUT = Path(__file__).parent / "out"
OUT.mkdir(exist_ok=True)

BASE = dict(n=50, m=3, p=100, eps=0.05, th=0.95, seed=42, fitness_seed=43,
            max_epochs=2000)

def run_with_log(overrides: dict) -> np.ndarray:
    """Один прогон с логом → кривая качества."""
    kwargs = {**BASE, **overrides}
    with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as f:
        log_path = f.name
    run_ga(**kwargs, log=log_path, _cache=False)
    _, fitnesses = load_jsonl(log_path)
    return quality_q1(fitnesses)

def plot_series(curves: dict, xlabel: str, title: str, fname: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    for label, q in curves.items():
        ax.plot(q, label=str(label))
    ax.set_xlabel("Эпоха")
    ax.set_ylabel("Качество (среднее Q1)")
    ax.set_title(title)
    ax.legend(title=xlabel)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = OUT / fname
    fig.savefig(path, dpi=120)
    print(f"Сохранено: {path}")
    plt.show()


# %% [vary-n] Варьирование n (длина вектора)
curves_n = {}
for n in [20, 40, 60, 80, 100]:
    print(f"  n={n}...", end=" ", flush=True)
    curves_n[n] = run_with_log({"n": n})
    print(f"{len(curves_n[n])} эпох")

plot_series(curves_n, "n", "Качество vs эпоха — разные n", "quality_n.png")

# %% [vary-m] Варьирование m (число эталонов)
curves_m = {}
for m in [1, 2, 3, 5, 10]:
    print(f"  m={m}...", end=" ", flush=True)
    curves_m[m] = run_with_log({"m": m})
    print(f"{len(curves_m[m])} эпох")

plot_series(curves_m, "m", "Качество vs эпоха — разные m", "quality_m.png")

# %% [vary-eps] Варьирование eps (вероятность мутации)
curves_eps = {}
for eps in [0.01, 0.02, 0.05, 0.1, 0.2, 0.4]:
    print(f"  eps={eps}...", end=" ", flush=True)
    curves_eps[eps] = run_with_log({"eps": eps})
    print(f"{len(curves_eps[eps])} эпох")

plot_series(curves_eps, "eps", "Качество vs эпоха — разные eps", "quality_eps.png")

# %% [vary-p] Варьирование p (размер популяции)
curves_p = {}
for p in [20, 50, 100, 200, 500]:
    print(f"  p={p}...", end=" ", flush=True)
    curves_p[p] = run_with_log({"p": p})
    print(f"{len(curves_p[p])} эпох")

plot_series(curves_p, "p", "Качество vs эпоха — разные p", "quality_p.png")

# %% [vary-th] Варьирование th (порог остановки)
curves_th = {}
for th in [0.7, 0.8, 0.9, 0.95, 0.99]:
    print(f"  th={th}...", end=" ", flush=True)
    curves_th[th] = run_with_log({"th": th})
    print(f"{len(curves_th[th])} эпох")

plot_series(curves_th, "th", "Качество vs эпоха — разные th", "quality_th.png")
