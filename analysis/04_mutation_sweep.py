# %% [markdown]
# # 2.1.5 Бенчмаркинг алгоритма (п.28–30)
#
# Часть A (п.28–29): сравнение видов мутации.
# Часть B (п.30): random search оптимальной конфигурации (бюджет ≤ 1 час).

# %% [setup]
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import time
import random
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from runner import run_ga, parallel_runs

OUT = Path(__file__).parent / "out"
OUT.mkdir(exist_ok=True)

# Параметры из 2.1.4 с условием среднего > 10000 эпох
BENCH_PARAMS = dict(n=50, m=3, p=50, eps=0.05, th=0.99,
                    fitness_seed=43, max_epochs=500_000)
N_REPS = 100  # повторов на вариант мутации (200 по заданию, уменьшить при тесте)


# %% [A — сравнение мутаций]
mutations = [
    dict(mutation="single"),
    dict(mutation="kbit", k=2),
    dict(mutation="kbit", k=4),
    dict(mutation="kbit", k=8),
    dict(mutation="substring", t=2),
    dict(mutation="substring", t=4),
    dict(mutation="substring", t=8),
]
labels = [
    "single",
    "kbit(k=2)", "kbit(k=4)", "kbit(k=8)",
    "sub(t=2)", "sub(t=4)", "sub(t=8)",
]

grid_mut: list[dict] = []
for mut_kwargs in mutations:
    for seed in range(N_REPS):
        grid_mut.append({**BENCH_PARAMS, **mut_kwargs, "seed": seed})

print(f"Запускаем {len(grid_mut)} прогонов для сравнения мутаций...")
df_mut = parallel_runs(grid_mut, desc="mutations")

# Определяем столбец метки мутации
def mut_label(row: pd.Series) -> str:
    m = str(row.get("mutation", "single") or "single")
    if m == "single":
        return "single"
    if m == "kbit":
        return f"kbit(k={int(row.get('k') or 4)})"
    return f"sub(t={int(row.get('t') or 4)})"

df_mut["label"] = df_mut.apply(mut_label, axis=1)

fig, ax = plt.subplots(figsize=(10, 5))
groups = [np.asarray(df_mut[df_mut["label"] == lbl]["elapsed_s"], dtype=float) for lbl in labels]
ax.boxplot(groups, tick_labels=labels, showfliers=False)
ax.set_ylabel("Время работы (с)")
ax.set_title("Сравнение видов мутации (бокс-плот времени)")
ax.tick_params(axis="x", rotation=20)
fig.tight_layout()
fig.savefig(OUT / "mutation_boxplot.png", dpi=120)
print(f"Сохранено: {OUT / 'mutation_boxplot.png'}")
plt.show()

# Сводная таблица
print(df_mut.groupby("label")["elapsed_s"]
      .agg(["mean", "median", "std"]).sort_values(by="mean"))


# %% [B — Random search + grid refine]
BUDGET_S = 3600        # 1 час
N_REPS_RS = 5          # прогонов на точку в random search
N_REPS_GRID = 20       # прогонов на точку при refine
TOP_K = 10             # сколько лучших точек уточняем

FIXED = dict(n=50, m=3, th=0.95, fitness_seed=43, max_epochs=200_000)

rng_rs = random.Random(0)

def sample_config(rng: random.Random) -> dict:
    """Случайная конфигурация из пространства поиска."""
    p = int(10 ** rng.uniform(1, 4))   # 10 .. 10000 (log-scale)
    eps = round(rng.uniform(0, 0.95), 2)
    mut = rng.choice(["single", "kbit", "substring"])
    k = rng.randint(1, 50) if mut == "kbit" else 4
    t = rng.randint(1, 50) if mut == "substring" else 4
    return dict(p=p, eps=eps, mutation=mut, k=k, t=t)


def eval_config(cfg: dict, n_reps: int) -> float:
    """Медианное время работы для конфигурации (n_reps прогонов)."""
    times = []
    for seed in range(n_reps):
        r = run_ga(**FIXED, **cfg, seed=seed, _cache=True)
        times.append(r["elapsed_s"])
    return float(np.median(times))


records = []
t_start = time.monotonic()
iteration = 0

print(f"Random search (бюджет {BUDGET_S//60} мин)...")
while time.monotonic() - t_start < BUDGET_S:
    cfg = sample_config(rng_rs)
    t = eval_config(cfg, N_REPS_RS)
    records.append({**cfg, "median_time": t, "phase": "random"})
    iteration += 1
    if iteration % 20 == 0:
        elapsed = time.monotonic() - t_start
        best_so_far = min(r["median_time"] for r in records)
        print(f"  iter={iteration}  elapsed={elapsed:.0f}s  best={best_so_far:.3f}s")

df_rs = pd.DataFrame(records)
print(f"\nRandom search: {len(df_rs)} точек")

# Grid refine — уточняем топ-10
top_cfgs = df_rs.nsmallest(TOP_K, "median_time")
refine_records = []
for _, row in top_cfgs.iterrows():
    cfg = {k: row[k] for k in ["p", "eps", "mutation", "k", "t"]}
    t = eval_config(cfg, N_REPS_GRID)
    refine_records.append({**cfg, "median_time": t, "phase": "refine"})

df_refine = pd.DataFrame(refine_records)
df_all = pd.concat([df_rs, df_refine], ignore_index=True)
df_all.to_csv(OUT / "sweep_results.csv", index=False)
print(f"Сохранено: {OUT / 'sweep_results.csv'}")

best = df_refine.nsmallest(1, "median_time").iloc[0]
print(f"\n== Лучшая конфигурация ==")
print(best.to_string())

# График: scatter времени по p (цвет = mutation)
fig2, ax2 = plt.subplots(figsize=(8, 4))
for mut in df_rs["mutation"].unique():
    sub = df_rs[df_rs["mutation"] == mut]
    ax2.scatter(sub["p"], sub["median_time"], label=mut, alpha=0.4, s=10)
ax2.set_xscale("log")
ax2.set_xlabel("p (лог. шкала)")
ax2.set_ylabel("Медиана времени (с)")
ax2.set_title("Random search: время vs p")
ax2.legend()
fig2.tight_layout()
fig2.savefig(OUT / "sweep_scatter.png", dpi=120)
print(f"Сохранено: {OUT / 'sweep_scatter.png'}")
plt.show()
