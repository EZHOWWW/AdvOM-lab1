# %% [markdown]
# # 2.1.4 Бенчмаркинг эпохи (п.23–27)
#
# Цель — подобрать параметры (n, th, p) так, чтобы среднее число эпох
# (без хвостов по 50 с каждой стороны) превышало 10000.
# Затем оценить время/эпоху, ops/эпоху и корреляцию через LASSO.

# %% [setup]
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from runner import parallel_runs
from sklearn.linear_model import LassoCV
from sklearn.preprocessing import StandardScaler

OUT = Path(__file__).parent / "out"
OUT.mkdir(exist_ok=True)

OPS_COLS = ["vec_writes", "int_light", "int_heavy",
            "float_light", "float_heavy", "index_reads", "dyn_vec_ops"]


# %% [find-params] Автопоиск параметров с trimmed mean > 10000
# Бинарный поиск по th: фиксируем n=50, p=20, увеличиваем th пока не выполнится условие.
# Ячейку можно пропустить и задать BENCH_PARAMS вручную.

PROBE_N_RUNS = 200   # прогонов для оценки (быстро, не точно)
TRIM = 50

def trimmed_mean_epochs(params: dict, n_runs: int = PROBE_N_RUNS) -> float:
    grid = [{**params, "seed": s} for s in range(n_runs)]
    df_ = parallel_runs(grid, desc="probe", workers=8)
    epochs = np.sort(np.asarray(df_["epochs"], dtype=np.int64))
    if len(epochs) > 2 * TRIM:
        return float(epochs[TRIM:-TRIM].mean())
    return float(epochs.mean())

# Кандидаты от лёгкого к тяжёлому: p=10 делает каждую эпоху быстрой
# но их требуется много; n=100 увеличивает трудность поиска.
candidates = [
    dict(n=2000,  m=3, p=50, eps=0.05, th=0.95, fitness_seed=43, max_epochs=5_000_000),
    dict(n=5000,  m=3, p=50, eps=0.05, th=0.95, fitness_seed=43, max_epochs=5_000_000),
    dict(n=10000, m=3, p=50, eps=0.05, th=0.95, fitness_seed=43, max_epochs=5_000_000),
    dict(n=5000,  m=3, p=100, eps=0.05, th=0.95, fitness_seed=43, max_epochs=5_000_000),
]

BENCH_PARAMS = None
for cand in candidates:
    tm = trimmed_mean_epochs(cand)
    print(f"  {cand}  →  trimmed_mean={tm:.0f}")
    if tm > 10_000 and BENCH_PARAMS is None:
        BENCH_PARAMS = cand
        print("  ✓ Используем эти параметры")

if BENCH_PARAMS is None:
    print("⚠ Ни один кандидат не дал trimmed_mean > 10000. Берём последний.")
    BENCH_PARAMS = candidates[-1]


# %% [collect]
N_RUNS = 300    # по заданию ~10000; уменьшите для теста

print(f"\nЗапускаем {N_RUNS} прогонов с BENCH_PARAMS={BENCH_PARAMS}...")
grid = [{**BENCH_PARAMS, "seed": s} for s in range(N_RUNS)]
df = parallel_runs(grid, desc="bench")

# Убираем вырожденные прогоны: epochs=0 означает что начальная популяция
# уже прошла порог, делить на 0 нельзя.
n_zero = int((df["epochs"] == 0).sum())
if n_zero:
    print(f"  Отфильтровано {n_zero} прогонов с epochs=0")
df = df[df["epochs"] > 0].copy()

sorted_epochs = np.sort(np.asarray(df["epochs"], dtype=np.int64))
if len(sorted_epochs) > 2 * TRIM:
    trimmed_mean = sorted_epochs[TRIM:-TRIM].mean()
    print(f"Среднее эпох (без хвостов ±{TRIM}): {trimmed_mean:.0f}")
    if trimmed_mean < 10_000:
        print("⚠ Условие п.24 не выполнено — скорректируйте BENCH_PARAMS выше")
else:
    print("⚠ Слишком мало прогонов после фильтрации для обрезки")


# %% [per-epoch stats]
ALLOC_COLS = ["allocs", "deallocs", "reallocs", "bytes_allocated"]

if "ops" in df.columns:
    ops_df = pd.json_normalize(df["ops"].tolist())
    df = pd.concat([df.drop(columns=["ops"]), ops_df], axis=1)

if "alloc" in df.columns:
    alloc_df = pd.json_normalize(df["alloc"].tolist())
    df = pd.concat([df.drop(columns=["alloc"]), alloc_df], axis=1)

epochs_arr = np.asarray(df["epochs"], dtype=float)
elapsed_arr = np.asarray(df["elapsed_s"], dtype=float)

df["time_per_epoch"] = elapsed_arr / epochs_arr
for col in OPS_COLS:
    df[f"{col}_per_epoch"] = np.asarray(df[col], dtype=float) / epochs_arr
for col in ALLOC_COLS:
    df[f"{col}_per_epoch"] = np.asarray(df[col], dtype=float) / epochs_arr

stat_cols = (
    ["time_per_epoch"]
    + [f"{c}_per_epoch" for c in OPS_COLS]
    + [f"{c}_per_epoch" for c in ALLOC_COLS]
)
df = df.replace([np.inf, -np.inf], np.nan)
df = df[df[stat_cols].notna().all(axis=1)].copy()
print(f"Строк после очистки: {len(df)}")
print(df[stat_cols].describe().round(6))


# %% [p27 — LASSO корреляция]
# При фиксированных параметрах ops/epoch почти константны — дисперсии нет.
# Для осмысленной регрессии запускаем небольшую сетку (n × p), чтобы
# ops/epoch реально различались между группами.
LASSO_GRID_N = [100, 500, 1000, 2000, 5000]
LASSO_GRID_P = [20, 50, 100]
LASSO_N_REPS = 30  # прогонов на ячейку (достаточно для доверительных средних)

lasso_params = dict(m=3, eps=0.05, th=0.95, fitness_seed=43, max_epochs=500_000)
lasso_run_grid = [
    {**lasso_params, "n": n, "p": p, "seed": s}
    for n in LASSO_GRID_N
    for p in LASSO_GRID_P
    for s in range(LASSO_N_REPS)
]
print(f"\nСбор данных для LASSO: {len(lasso_run_grid)} прогонов...")
df_lasso_raw = parallel_runs(lasso_run_grid, desc="lasso-grid")
df_lasso_raw = df_lasso_raw[df_lasso_raw["epochs"] > 0].copy()

if "ops" in df_lasso_raw.columns:
    ops_exp = pd.json_normalize(df_lasso_raw["ops"].tolist())
    df_lasso_raw = pd.concat([df_lasso_raw.drop(columns=["ops"]), ops_exp], axis=1)

epochs_l = np.asarray(df_lasso_raw["epochs"], dtype=float)
elapsed_l = np.asarray(df_lasso_raw["elapsed_s"], dtype=float)
df_lasso_raw["time_per_epoch"] = elapsed_l / epochs_l
for col in OPS_COLS:
    df_lasso_raw[f"{col}_per_epoch"] = np.asarray(df_lasso_raw[col], dtype=float) / epochs_l
df_lasso_raw = df_lasso_raw.replace([np.inf, -np.inf], np.nan)
df_lasso_raw = df_lasso_raw[df_lasso_raw["time_per_epoch"].notna()].copy()

# Группируем по (n, p): берём средние значения → одна точка на конфигурацию
stat_cols_lasso = ["time_per_epoch"] + [f"{c}_per_epoch" for c in OPS_COLS]
df_lasso = df_lasso_raw.groupby(["n", "p"])[stat_cols_lasso].mean().reset_index()

X = np.asarray(df_lasso[[f"{c}_per_epoch" for c in OPS_COLS]], dtype=float)
y = np.asarray(df_lasso["time_per_epoch"], dtype=float)

# Убираем константные столбцы (sklearn не любит нулевую дисперсию)
col_std = X.std(axis=0)
active = col_std > 0
X_active = X[:, active]
active_names = [OPS_COLS[i] for i, a in enumerate(active) if a]

if X_active.shape[1] == 0:
    print("⚠ Все ops-столбцы константны — LASSO пропускаем")
else:
    scaler_X = StandardScaler()
    X_scaled = scaler_X.fit_transform(X_active)
    scaler_y = StandardScaler()
    y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).ravel()

    lasso = LassoCV(cv=5, max_iter=10_000, random_state=0)
    lasso.fit(X_scaled, y_scaled)

    r2 = lasso.score(X_scaled, y_scaled)
    coef = pd.Series(lasso.coef_, index=active_names)
    print(f"\nLASSO R² = {r2:.4f}")
    print(coef.sort_values(key=abs, ascending=False))

    # Барплот коэффициентов
    fig, ax = plt.subplots(figsize=(8, 4))
    sorted_coef = coef.sort_values()
    sorted_coef.plot.barh(
        ax=ax,
        color=["steelblue" if v >= 0 else "tomato" for v in sorted_coef],
    )
    ax.set_xlabel("LASSO-коэффициент (стандартизованный)")
    ax.set_title(f"Вклад категорий операций во время эпохи  (R²={r2:.3f})")
    ax.axvline(0, color="black", lw=0.8)
    fig.tight_layout()
    fig.savefig(OUT / "bench_lasso.png", dpi=120)
    print(f"Сохранено: {OUT / 'bench_lasso.png'}")
    plt.show()

    # Scatter: время vs наиболее значимая категория
    top_col = str(coef.abs().idxmax())
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    ax2.scatter(df[f"{top_col}_per_epoch"], df["time_per_epoch"], alpha=0.3, s=10)
    ax2.set_xlabel(f"{top_col} / эпоху")
    ax2.set_ylabel("Время / эпоху (с)")
    ax2.set_title(f"Время vs {top_col}")
    fig2.tight_layout()
    fig2.savefig(OUT / "bench_scatter.png", dpi=120)
    print(f"Сохранено: {OUT / 'bench_scatter.png'}")
    plt.show()
