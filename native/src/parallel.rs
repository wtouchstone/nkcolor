use rayon::ThreadPool;
use rayon::ThreadPoolBuilder;
use std::sync::OnceLock;

const PARALLEL_ITEMS: usize = 1_000_000;
static CPU_POOL: OnceLock<ThreadPool> = OnceLock::new();

fn requested_threads() -> usize {
    if let Ok(value) = std::env::var("NKCOLOR_CPU_THREADS")
        && let Ok(threads) = value.parse::<usize>()
    {
        return threads.max(1);
    }
    std::thread::available_parallelism()
        .map(|count| count.get().saturating_sub(2).clamp(1, 8))
        .unwrap_or(1)
}

fn pool() -> &'static ThreadPool {
    CPU_POOL.get_or_init(|| {
        ThreadPoolBuilder::new()
            .num_threads(requested_threads())
            .thread_name(|index| format!("nkcolor-cpu-{}", index + 1))
            .build()
            .expect("nkcolor CPU worker pool")
    })
}

pub fn threads() -> usize {
    pool().current_num_threads()
}

pub fn should_parallel(items: usize) -> bool {
    items >= PARALLEL_ITEMS && threads() > 1
}

pub fn run<R: Send>(operation: impl FnOnce() -> R + Send) -> R {
    pool().install(operation)
}
