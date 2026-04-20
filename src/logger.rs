use crate::population::Population;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

/// Пер-эпоховый лог в JSONL: одна строка = одна эпоха.
/// Формат: `{"epoch":N,"f":[f0,f1,...]}`.
///
/// Почему не serde_json: запись идёт на каждом шаге, fitness — `f64`, и
/// `write!("{}", f)` через BufWriter ощутимо быстрее, чем `to_string` + парсинг
/// `Value`. Формат такой простой, что ручная сериализация безопасна.
pub struct JsonlLogger {
    w: BufWriter<File>,
}

impl JsonlLogger {
    pub fn create(path: impl AsRef<Path>) -> io::Result<Self> {
        Ok(Self {
            w: BufWriter::new(File::create(path)?),
        })
    }

    pub fn log(&mut self, epoch: usize, pop: &Population) -> io::Result<()> {
        write!(self.w, "{{\"epoch\":{},\"f\":[", epoch)?;
        for (i, m) in pop.members.iter().enumerate() {
            if i > 0 {
                self.w.write_all(b",")?;
            }
            write!(self.w, "{}", m.fitness)?;
        }
        self.w.write_all(b"]}\n")
    }

    pub fn flush(&mut self) -> io::Result<()> {
        self.w.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fitness::Fitness;
    use rand::{SeedableRng, rngs::StdRng};
    use std::io::Read;

    fn tmp_path(name: &str) -> std::path::PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!("advom_log_{}_{}.jsonl", std::process::id(), name));
        p
    }

    #[test]
    fn writes_one_line_per_epoch() {
        let path = tmp_path("per_epoch");
        let mut rng = StdRng::seed_from_u64(1);
        let f = Fitness::new(3, 20, &mut rng);
        let pop = Population::random(5, 20, &f, &mut rng);
        {
            let mut log = JsonlLogger::create(&path).unwrap();
            log.log(0, &pop).unwrap();
            log.log(1, &pop).unwrap();
            log.log(2, &pop).unwrap();
            log.flush().unwrap();
        }
        let mut content = String::new();
        File::open(&path)
            .unwrap()
            .read_to_string(&mut content)
            .unwrap();
        assert_eq!(content.lines().count(), 3);
        assert!(content.lines().next().unwrap().starts_with("{\"epoch\":0,"));
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn contains_all_fitness_values() {
        let path = tmp_path("all_values");
        let mut rng = StdRng::seed_from_u64(2);
        let f = Fitness::new(3, 20, &mut rng);
        let pop = Population::random(7, 20, &f, &mut rng);
        {
            let mut log = JsonlLogger::create(&path).unwrap();
            log.log(0, &pop).unwrap();
            log.flush().unwrap();
        }
        let mut content = String::new();
        File::open(&path)
            .unwrap()
            .read_to_string(&mut content)
            .unwrap();
        // 7 значений → 6 запятых внутри массива.
        let commas = content.matches(',').count();
        assert_eq!(commas, 7, "ожидаем 6 разделителей + 1 между epoch и f");
        std::fs::remove_file(&path).ok();
    }
}
