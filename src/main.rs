use std::time::Instant;

use advom_lab1::allocator::{alloc_reset, alloc_snapshot};
use advom_lab1::config::Cli;
use advom_lab1::counter::{reset as ops_reset, snapshot as ops_snapshot};
use advom_lab1::fitness::Fitness;
use advom_lab1::ga::{Engine, GaConfig, StopReason};
use advom_lab1::logger::JsonlLogger;
use clap::Parser;
use rand::{SeedableRng, rngs::StdRng};
use serde_json::json;

fn main() {
    let cli = Cli::parse();

    // Fitness и популяция — на независимых потоках, чтобы можно было
    // фиксировать одну и варьировать другую (для п.30).
    // Defaults заведомо разведены (seed=42, fitness-seed=43) — это исключает
    // фазовые совпадения "первый эталон = первая особь".
    let mut f_rng = StdRng::seed_from_u64(cli.fitness_seed);
    let fitness = Fitness::new(cli.m, cli.n, &mut f_rng);
    let rng = StdRng::seed_from_u64(cli.seed);

    let cfg = GaConfig {
        p: cli.p,
        eps: cli.eps,
        th: cli.th,
        max_epochs: cli.max_epochs,
        mutation: cli.to_mutation(),
        crossover: cli.to_crossover(),
    };

    // Сбрасываем счётчики ПОСЛЕ подготовки, чтобы замер покрывал только прогон ГА.
    ops_reset();
    alloc_reset();

    let mut logger = cli
        .log
        .as_ref()
        .map(|p| JsonlLogger::create(p).expect("не удалось открыть лог-файл"));

    let mut engine = Engine::new(cfg, fitness, rng);
    let start = Instant::now();
    let stop = engine.run(|epoch, pop| {
        if let Some(l) = logger.as_mut() {
            l.log(epoch, pop).expect("ошибка записи в лог");
        }
    });
    let elapsed = start.elapsed();

    if let Some(l) = logger.as_mut() {
        l.flush().expect("ошибка flush");
    }

    let ops = ops_snapshot();
    let alloc = alloc_snapshot();
    let (reason, epochs) = match stop {
        StopReason::ThresholdReached(e) => ("threshold", e),
        StopReason::MaxEpochsReached => ("max_epochs", engine.cfg().max_epochs),
    };

    if cli.stats_json {
        println!(
            "{}",
            json!({
                "stop": reason,
                "epochs": epochs,
                "best": engine.pop().best(),
                "elapsed_s": elapsed.as_secs_f64(),
                "ops": {
                    "vec_writes":   ops.vec_writes,
                    "int_light":    ops.int_light,
                    "int_heavy":    ops.int_heavy,
                    "float_light":  ops.float_light,
                    "float_heavy":  ops.float_heavy,
                    "index_reads":  ops.index_reads,
                    "dyn_vec_ops":  ops.dyn_vec_ops,
                },
                "alloc": {
                    "allocs":           alloc.allocs,
                    "deallocs":         alloc.deallocs,
                    "reallocs":         alloc.reallocs,
                    "bytes_allocated":  alloc.bytes_allocated,
                }
            })
        );
    } else if !cli.quiet {
        println!("── Результат ──────────────────────────────");
        println!("  stop        : {}", reason);
        println!("  epochs      : {}", epochs);
        println!("  best fitness: {:.6}", engine.pop().best());
        println!("  elapsed     : {:.3?}", elapsed);
        println!("── Операции ───────────────────────────────");
        println!("{}", ops);
        println!("── Аллокатор ──────────────────────────────");
        println!(
            "  allocs={} deallocs={} reallocs={} bytes={}",
            alloc.allocs, alloc.deallocs, alloc.reallocs, alloc.bytes_allocated
        );
    }
}
