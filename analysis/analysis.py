# %% [markdown]
# # J3211 — Генетические алгоритмы: полный аналитический пайплайн
#
# Ноутбук охватывает разделы 2.1.2–2.1.5 задания (пп. 11–30).
#
# **Запуск**: `cd analysis && uv run jupyter lab analysis.py`
# или ячейка за ячейкой в VS Code Interactive (Python: Run All Cells).
#
# Перед запуском убедитесь, что бинарь собран:
# ```
# cd .. && cargo build --release
# ```

# %% [markdown]
# ## 0. Настройка

# %%
from __future__ import annotations

import sys
import random
import tempfile
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LassoCV
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(".").resolve()))
from runner import parallel_runs, run_ga
from loader import load_jsonl, quality_q1

OUT = Path("out")
OUT.mkdir(exist_ok=True)

# Базовые параметры (дефолты из задания)
BASE = dict(n=50, m=3, p=100, eps=0.05, th=0.95,
            seed=42, fitness_seed=43, max_epochs=2000)

OPS_COLS = ["vec_writes", "int_light", "int_heavy",
            "float_light", "float_heavy", "index_reads", "dyn_vec_ops"]

TRIM = 50  # обрезка хвостов для trimmed mean (п.24)

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
print("Инициализация завершена.")


# %% [markdown]
# ## Вспомогательные функции

# %%
def run_with_log(overrides: dict) -> np.ndarray:
    """Один прогон с JSONL-логом → кривая качества Q1."""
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
    fig.tight_layout()
    fig.savefig(OUT / fname, dpi=120)
    plt.show()


def build_stability_grid(param: str, values: list, n_runs: int = 300) -> list[dict]:
    return [
        {**BASE, param: v, "seed": s, "max_epochs": 5000}
        for v in values for s in range(n_runs)
    ]


def stability_series(df: pd.DataFrame, param: str, values: list) -> dict:
    return {
        v: np.sort(np.asarray(df[df[param] == v]["epochs"], dtype=np.int64))
        for v in values
    }


def plot_stability(series: dict, param: str, title: str, fname: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    for label, s in series.items():
        ax.plot(s, label=str(label))
    ax.set_xlabel("Индекс (ранг прогона)")
    ax.set_ylabel("Эпох до порога")
    ax.set_title(title)
    ax.legend(title=param)
    fig.tight_layout()
    fig.savefig(OUT / fname, dpi=120)
    plt.show()


def expand_ops(df: pd.DataFrame) -> pd.DataFrame:
    """Разворачивает колонку ops:{...} в плоские колонки."""
    if "ops" in df.columns:
        ops_df = pd.json_normalize(df["ops"].tolist())
        df = pd.concat([df.drop(columns=["ops"]), ops_df], axis=1)
    return df


def per_epoch_stats(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df["epochs"] > 0].copy()
    e = np.asarray(df["epochs"], dtype=float)
    df["time_per_epoch"] = np.asarray(df["elapsed_s"], dtype=float) / e
    for col in OPS_COLS:
        if col in df.columns:
            df[f"{col}_per_epoch"] = np.asarray(df[col], dtype=float) / e
    stat_cols = ["time_per_epoch"] + [f"{c}_per_epoch" for c in OPS_COLS if c in df.columns]
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df[df[stat_cols].notna().all(axis=1)].copy()
    return df


print("Вспомогательные функции определены.")


# %% [markdown]
# ---
# ## 2.1.2 Исследование качества популяции (пп. 11–16)
#
# Метрика: **среднее первой квартили фитнесов** по эпохам (п.10).
# Параметры варьируются по одному, остальные фиксированы.

# %% [markdown]
# ### п.12 — Варьирование n (длина вектора)

# %%
curves_n = {}
for n in [20, 40, 60, 80, 100]:
    print(f"  n={n}...", end=" ", flush=True)
    curves_n[n] = run_with_log({"n": n})
    print(f"{len(curves_n[n])} эпох")

plot_series(curves_n, "n", "Качество vs эпоха — разные n (п.12)", "quality_n.png")

# %% [markdown]
# ### п.13 — Варьирование m (число эталонов)

# %%
curves_m = {}
for m in [1, 2, 3, 5, 10]:
    print(f"  m={m}...", end=" ", flush=True)
    curves_m[m] = run_with_log({"m": m})
    print(f"{len(curves_m[m])} эпох")

plot_series(curves_m, "m", "Качество vs эпоха — разные m (п.13)", "quality_m.png")

# %% [markdown]
# ### п.14 — Варьирование eps (вероятность мутации)

# %%
curves_eps = {}
for eps in [0.01, 0.02, 0.05, 0.1, 0.2, 0.4]:
    print(f"  eps={eps}...", end=" ", flush=True)
    curves_eps[eps] = run_with_log({"eps": eps})
    print(f"{len(curves_eps[eps])} эпох")

plot_series(curves_eps, "eps", "Качество vs эпоха — разные eps (п.14)", "quality_eps.png")

# %% [markdown]
# ### п.15 — Варьирование p (размер популяции)

# %%
curves_p = {}
for p in [20, 50, 100, 200, 500]:
    print(f"  p={p}...", end=" ", flush=True)
    curves_p[p] = run_with_log({"p": p})
    print(f"{len(curves_p[p])} эпох")

plot_series(curves_p, "p", "Качество vs эпоха — разные p (п.15)", "quality_p.png")

# %% [markdown]
# ### п.16 — Варьирование th (порог остановки)

# %%
curves_th = {}
for th in [0.7, 0.8, 0.9, 0.95, 0.99]:
    print(f"  th={th}...", end=" ", flush=True)
    curves_th[th] = run_with_log({"th": th})
    print(f"{len(curves_th[th])} эпох")

plot_series(curves_th, "th", "Качество vs эпоха — разные th (п.16)", "quality_th.png")


# %% [markdown]
# ---
# ## 2.1.3 Распределение стабильности эпох (пп. 17–22)
#
# 300 прогонов (seed = 0..299) на каждый вариант параметра.
# Результат — отсортированный выборочный ряд числа эпох до достижения порога.

# %% [markdown]
# ### п.18 — n

# %%
vals_n = [20, 40, 60, 80, 100]
print("Stability: варьирование n...")
df_stab_n = parallel_runs(build_stability_grid("n", vals_n), desc="stab n")
plot_stability(stability_series(df_stab_n, "n", vals_n),
               "n", "Выборочный ряд — разные n (п.18)", "stab_n.png")

# %% [markdown]
# ### п.19 — m

# %%
vals_m = [1, 2, 3, 5, 10]
print("Stability: варьирование m...")
df_stab_m = parallel_runs(build_stability_grid("m", vals_m), desc="stab m")
plot_stability(stability_series(df_stab_m, "m", vals_m),
               "m", "Выборочный ряд — разные m (п.19)", "stab_m.png")

# %% [markdown]
# ### п.20 — eps

# %%
vals_eps = [0.01, 0.02, 0.05, 0.1, 0.2, 0.4]
print("Stability: варьирование eps...")
df_stab_eps = parallel_runs(build_stability_grid("eps", vals_eps), desc="stab eps")
plot_stability(stability_series(df_stab_eps, "eps", vals_eps),
               "eps", "Выборочный ряд — разные eps (п.20)", "stab_eps.png")

# %% [markdown]
# ### п.21 — p

# %%
vals_p = [20, 50, 100, 200, 500]
print("Stability: варьирование p...")
df_stab_p = parallel_runs(build_stability_grid("p", vals_p), desc="stab p")
plot_stability(stability_series(df_stab_p, "p", vals_p),
               "p", "Выборочный ряд — разные p (п.21)", "stab_p.png")

# %% [markdown]
# ### п.22 — th

# %%
vals_th = [0.7, 0.8, 0.9, 0.95, 0.99]
print("Stability: варьирование th...")
df_stab_th = parallel_runs(build_stability_grid("th", vals_th), desc="stab th")
plot_stability(stability_series(df_stab_th, "th", vals_th),
               "th", "Выборочный ряд — разные th (п.22)", "stab_th.png")


# %% [markdown]
# ---
# ## 2.1.4 Бенчмаркинг эпохи (пп. 23–27)
#
# **п.24**: подобрать (n, th, p) так, что trimmed mean (без хвостов ±50) > 10 000 эпох.
# **п.25–26**: оценить время/эпоху и ops/эпоху.
# **п.27**: LASSO-регрессия времени по категориям операций.

# %% [markdown]
# ### Автопоиск параметров с trimmed mean > 10 000

# %%
PROBE_RUNS = 200

def trimmed_mean_epochs(params: dict) -> float:
    grid = [{**params, "seed": s} for s in range(PROBE_RUNS)]
    df_ = parallel_runs(grid, desc="probe", workers=8)
    epochs = np.sort(np.asarray(df_["epochs"], dtype=np.int64))
    return float(epochs[TRIM:-TRIM].mean()) if len(epochs) > 2 * TRIM else float(epochs.mean())


candidates = [
    dict(n=2000,  m=3, p=50, eps=0.05, th=0.95, fitness_seed=43, max_epochs=5_000_000),
    dict(n=5000,  m=3, p=50, eps=0.05, th=0.95, fitness_seed=43, max_epochs=5_000_000),
    dict(n=10000, m=3, p=50, eps=0.05, th=0.95, fitness_seed=43, max_epochs=5_000_000),
    dict(n=5000,  m=3, p=100, eps=0.05, th=0.95, fitness_seed=43, max_epochs=5_000_000),
]

BENCH_PARAMS: dict | None = None
for cand in candidates:
    tm = trimmed_mean_epochs(cand)
    mark = "✓" if tm > 10_000 else " "
    print(f"  [{mark}] n={cand['n']:5d} p={cand['p']:3d}  trimmed_mean={tm:.0f}")
    if tm > 10_000 and BENCH_PARAMS is None:
        BENCH_PARAMS = cand

if BENCH_PARAMS is None:
    print("⚠ Используем последний кандидат")
    BENCH_PARAMS = candidates[-1]

print(f"\nBENCH_PARAMS = {BENCH_PARAMS}")

# %% [markdown]
# ### Сбор 300 прогонов для бенчмарка (пп. 25–26)

# %%
N_BENCH = 300
grid_bench = [{**BENCH_PARAMS, "seed": s} for s in range(N_BENCH)]
print(f"Запускаем {N_BENCH} прогонов...")
df_bench_raw = parallel_runs(grid_bench, desc="bench")

# Убираем вырожденные прогоны (epochs=0 → деление на 0)
n_zero = int((df_bench_raw["epochs"] == 0).sum())
if n_zero:
    print(f"Отфильтровано {n_zero} прогонов с epochs=0")

df_bench_raw = expand_ops(df_bench_raw)
df_bench = per_epoch_stats(df_bench_raw)

sorted_bench = np.sort(np.asarray(df_bench["epochs"], dtype=np.int64))
if len(sorted_bench) > 2 * TRIM:
    tm_final = sorted_bench[TRIM:-TRIM].mean()
    status = "✓" if tm_final > 10_000 else "⚠"
    print(f"{status} Trimmed mean эпох = {tm_final:.0f}")

print(df_bench[["time_per_epoch"] + [f"{c}_per_epoch" for c in OPS_COLS
                                      if f"{c}_per_epoch" in df_bench.columns]]
      .describe().round(8))

# %% [markdown]
# ### п.27 — LASSO: время эпохи ~ категории операций
#
# При фиксированных параметрах ops/эпоху почти константны.
# Для значимой регрессии обучаем LASSO на сетке (n × p) — разные (n, p) дают разные объёмы работы.

# %%
LASSO_N = [100, 500, 1000, 2000, 5000]
LASSO_P = [20, 50, 100]
LASSO_REPS = 30

lasso_fixed = dict(m=3, eps=0.05, th=0.95, fitness_seed=43, max_epochs=500_000)
lasso_grid = [
    {**lasso_fixed, "n": n, "p": p, "seed": s}
    for n in LASSO_N for p in LASSO_P for s in range(LASSO_REPS)
]
print(f"Сбор данных для LASSO: {len(lasso_grid)} прогонов...")
df_lasso_raw = parallel_runs(lasso_grid, desc="lasso-grid")
df_lasso_raw = expand_ops(df_lasso_raw)
df_lasso_raw = per_epoch_stats(df_lasso_raw)

stat_cols_l = ["time_per_epoch"] + [f"{c}_per_epoch" for c in OPS_COLS
                                     if f"{c}_per_epoch" in df_lasso_raw.columns]
df_lasso = df_lasso_raw.groupby(["n", "p"])[stat_cols_l].mean().reset_index()

active_ops = [c for c in OPS_COLS if f"{c}_per_epoch" in df_lasso.columns
              and df_lasso[f"{c}_per_epoch"].std() > 0]

X = np.asarray(df_lasso[[f"{c}_per_epoch" for c in active_ops]], dtype=float)
y = np.asarray(df_lasso["time_per_epoch"], dtype=float)

scaler_X, scaler_y = StandardScaler(), StandardScaler()
X_sc = scaler_X.fit_transform(X)
y_sc = scaler_y.fit_transform(y.reshape(-1, 1)).ravel()

lasso = LassoCV(cv=5, max_iter=20_000, random_state=0)
lasso.fit(X_sc, y_sc)
r2 = lasso.score(X_sc, y_sc)
coef = pd.Series(lasso.coef_, index=active_ops)

print(f"\nLASSO R² = {r2:.4f}")
print(coef.sort_values(key=abs, ascending=False).to_string())

sorted_coef = coef.sort_values()
fig, ax = plt.subplots(figsize=(8, 4))
sorted_coef.plot.barh(ax=ax, color=["steelblue" if v >= 0 else "tomato" for v in sorted_coef])
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("LASSO-коэффициент (стандартизованный)")
ax.set_title(f"Вклад категорий операций во время эпохи  (R²={r2:.3f})")
fig.tight_layout()
fig.savefig(OUT / "bench_lasso.png", dpi=120)
plt.show()

top_col = str(coef.abs().idxmax())
fig2, ax2 = plt.subplots(figsize=(6, 4))
ax2.scatter(df_lasso[f"{top_col}_per_epoch"], df_lasso["time_per_epoch"], s=40)
ax2.set_xlabel(f"{top_col} / эпоху")
ax2.set_ylabel("Время / эпоху (с)")
ax2.set_title(f"Время vs {top_col} (по конфигурациям (n,p))")
fig2.tight_layout()
fig2.savefig(OUT / "bench_scatter.png", dpi=120)
plt.show()


# %% [markdown]
# ---
# ## 2.1.5 Бенчмаркинг алгоритма (пп. 28–30)
#
# **пп.28–29**: сравнение видов мутации при фиксированных параметрах.
# **п.30**: random search оптимальной конфигурации (бюджет 1 час).

# %% [markdown]
# ### пп. 28–29 — Сравнение мутаций

# %%
MUTATION_VARIANTS = [
    dict(mutation="single"),
    dict(mutation="kbit",      k=2),
    dict(mutation="kbit",      k=4),
    dict(mutation="kbit",      k=8),
    dict(mutation="substring", t=2),
    dict(mutation="substring", t=4),
    dict(mutation="substring", t=8),
]
MUT_LABELS = ["single", "kbit(2)", "kbit(4)", "kbit(8)", "sub(2)", "sub(4)", "sub(8)"]
MUT_REPS = 100

grid_mut = [
    {**BENCH_PARAMS, **mv, "seed": s}
    for mv in MUTATION_VARIANTS for s in range(MUT_REPS)
]
print(f"Сравнение мутаций: {len(grid_mut)} прогонов...")
df_mut = parallel_runs(grid_mut, desc="mutations")


def mut_label(row: pd.Series) -> str:
    m = str(row.get("mutation") or "single")
    if m == "single":
        return "single"
    if m == "kbit":
        return f"kbit({int(row.get('k') or 4)})"
    return f"sub({int(row.get('t') or 4)})"

df_mut["label"] = df_mut.apply(mut_label, axis=1)

groups = [np.asarray(df_mut[df_mut["label"] == lbl]["elapsed_s"], dtype=float)
          for lbl in MUT_LABELS]

fig, ax = plt.subplots(figsize=(10, 5))
ax.boxplot(groups, tick_labels=MUT_LABELS, showfliers=False)
ax.set_ylabel("Время работы (с)")
ax.set_title("Сравнение видов мутации — время работы (пп. 28–29)")
ax.tick_params(axis="x", rotation=15)
fig.tight_layout()
fig.savefig(OUT / "mutation_boxplot.png", dpi=120)
plt.show()

print(df_mut.groupby("label")["elapsed_s"]
      .agg(["mean", "median", "std"]).sort_values(by="mean").to_string())

# %% [markdown]
# ### п.30 — Random search оптимальной конфигурации
#
# Фиксируем: `n`, `m`, `th ≥ 0.95`, `fitness_seed`.
# Варьируем: `p`, `eps`, вид мутации и её параметры.
# Бюджет: 1 час (`BUDGET_S`). После — grid refine топ-10.

# %%
BUDGET_S = 3600
RS_REPS = 5       # прогонов на точку в random search
GRID_REPS = 20    # прогонов на точку при refine
TOP_K = 10

RS_FIXED = dict(n=50, m=3, th=0.95, fitness_seed=43, max_epochs=200_000)
rng_rs = random.Random(0)


def sample_config() -> dict:
    p = int(10 ** rng_rs.uniform(1, 4))
    eps = round(rng_rs.uniform(0.0, 0.95), 2)
    mut = rng_rs.choice(["single", "kbit", "substring"])
    k = rng_rs.randint(1, 50) if mut == "kbit" else 4
    t = rng_rs.randint(1, 50) if mut == "substring" else 4
    return dict(p=p, eps=eps, mutation=mut, k=k, t=t)


def eval_config(cfg: dict, n_reps: int) -> float:
    times = [run_ga(**RS_FIXED, **cfg, seed=s)["elapsed_s"] for s in range(n_reps)]
    return float(np.median(times))


records: list[dict] = []
t0 = time.monotonic()
it = 0

print(f"Random search (бюджет {BUDGET_S // 60} мин)...")
while time.monotonic() - t0 < BUDGET_S:
    cfg = sample_config()
    t_med = eval_config(cfg, RS_REPS)
    records.append({**cfg, "median_time": t_med, "phase": "random"})
    it += 1
    if it % 50 == 0:
        elapsed = time.monotonic() - t0
        best = min(r["median_time"] for r in records)
        print(f"  iter={it:4d}  elapsed={elapsed:5.0f}s  best={best:.4f}s")

df_rs = pd.DataFrame(records)
print(f"\nRandom search: {len(df_rs)} точек исследовано")

# Grid refine
top_cfgs = df_rs.nsmallest(TOP_K, "median_time")
refine_records = []
for _, row in top_cfgs.iterrows():
    cfg = {k: row[k] for k in ["p", "eps", "mutation", "k", "t"]}
    t_med = eval_config(cfg, GRID_REPS)
    refine_records.append({**cfg, "median_time": t_med, "phase": "refine"})

df_refine = pd.DataFrame(refine_records)
df_all = pd.concat([df_rs, df_refine], ignore_index=True)
df_all.to_csv(OUT / "sweep_results.csv", index=False)

best_row = df_refine.nsmallest(1, "median_time").iloc[0]
print("\n== Лучшая конфигурация ==")
print(best_row.to_string())

fig3, ax3 = plt.subplots(figsize=(8, 4))
for mut in df_rs["mutation"].unique():
    sub = df_rs[df_rs["mutation"] == mut]
    ax3.scatter(sub["p"], sub["median_time"], label=str(mut), alpha=0.5, s=12)
ax3.set_xscale("log")
ax3.set_xlabel("p (лог. шкала)")
ax3.set_ylabel("Медиана времени (с)")
ax3.set_title("Random search: время vs p  (п.30)")
ax3.legend()
fig3.tight_layout()
fig3.savefig(OUT / "sweep_scatter.png", dpi=120)
plt.show()

print(f"\nВсе графики сохранены в {OUT.resolve()}/")
