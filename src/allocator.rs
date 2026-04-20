use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering};

/// Статистика аллокатора — отдельно от 7 категорий OpCounts.
#[derive(Debug, Clone, Copy, Default)]
pub struct AllocStats {
    pub allocs: u64,
    pub deallocs: u64,
    pub reallocs: u64,
    pub bytes_allocated: u64,
}

struct CountingAllocator {
    allocs: AtomicU64,
    deallocs: AtomicU64,
    reallocs: AtomicU64,
    bytes_allocated: AtomicU64,
}

impl CountingAllocator {
    const fn new() -> Self {
        Self {
            allocs: AtomicU64::new(0),
            deallocs: AtomicU64::new(0),
            reallocs: AtomicU64::new(0),
            bytes_allocated: AtomicU64::new(0),
        }
    }
}

// Используем Relaxed: нам важна итоговая сумма, не порядок относительно других операций.
// SeqCst здесь был бы излишен и замедлял бы горячий путь.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        self.allocs.fetch_add(1, Ordering::Relaxed);
        self.bytes_allocated
            .fetch_add(layout.size() as u64, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        self.deallocs.fetch_add(1, Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        self.reallocs.fetch_add(1, Ordering::Relaxed);
        // Считаем дельту байт: может быть отрицательной, но нас интересует суммарный объём.
        self.bytes_allocated
            .fetch_add(new_size as u64, Ordering::Relaxed);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator::new();

pub fn alloc_snapshot() -> AllocStats {
    AllocStats {
        allocs: ALLOCATOR.allocs.load(Ordering::Relaxed),
        deallocs: ALLOCATOR.deallocs.load(Ordering::Relaxed),
        reallocs: ALLOCATOR.reallocs.load(Ordering::Relaxed),
        bytes_allocated: ALLOCATOR.bytes_allocated.load(Ordering::Relaxed),
    }
}

/// Сбрасывает счётчики аллокатора. Используй до и после замеряемого участка.
pub fn alloc_reset() {
    ALLOCATOR.allocs.store(0, Ordering::Relaxed);
    ALLOCATOR.deallocs.store(0, Ordering::Relaxed);
    ALLOCATOR.reallocs.store(0, Ordering::Relaxed);
    ALLOCATOR.bytes_allocated.store(0, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    // Все тесты используют дельту (after - before) вместо alloc_reset() + абсолютных значений.
    // Причина: счётчики глобальные, тесты выполняются параллельно — reset в одном тесте
    // обнуляет счётчик прямо посреди другого теста.

    #[test]
    fn alloc_counted_on_vec_creation() {
        let before = alloc_snapshot();
        let _v: Vec<u8> = Vec::with_capacity(1024);
        let after = alloc_snapshot();
        assert!(
            after.allocs > before.allocs,
            "Vec::with_capacity should trigger at least one alloc"
        );
        assert!(
            after.bytes_allocated >= before.bytes_allocated + 1024,
            "bytes_allocated should grow by at least 1024"
        );
    }

    #[test]
    fn dealloc_counted_on_drop() {
        let before = alloc_snapshot();
        {
            let _v: Vec<u8> = Vec::with_capacity(64);
        } // drop здесь
        let after = alloc_snapshot();
        assert!(
            after.deallocs > before.deallocs,
            "dealloc should be counted after drop"
        );
    }

    #[test]
    fn realloc_counted_on_vec_grow() {
        let before = alloc_snapshot();
        let mut v: Vec<u16> = Vec::new();
        for i in 0..1024u16 {
            v.push(i);
        }
        let after = alloc_snapshot();
        assert!(
            after.reallocs > before.reallocs || after.allocs > before.allocs,
            "growing Vec should trigger alloc/realloc: before={:?} after={:?}",
            before,
            after
        );
    }
}
