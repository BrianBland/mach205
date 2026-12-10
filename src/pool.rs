//! Persistent low-latency work-stealing pool with macOS AMP-aware QoS scheduling:
//! - Performance threads pinned to `QOS_CLASS_USER_INTERACTIVE` (0x21)
//! - Optional Efficiency helper threads (`QOS_CLASS_USER_INITIATED` 0x19) with a Dekker-fenced
//!   opportunistic entry + lock-free CAS tail guard: E-cores accelerate throughput when awake,
//!   never stall the main thread if XNU delays waking them, and never claim final-wave tasks.

use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;

#[cfg(all(target_os = "macos", not(miri)))]
unsafe extern "C" {
    fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
}

#[cfg(all(target_os = "macos", not(miri)))]
const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;
#[cfg(all(target_os = "macos", not(miri)))]
const QOS_CLASS_USER_INITIATED: u32 = 0x19;

pub fn promote_current_thread_pcore() {
    #[cfg(all(target_os = "macos", not(miri)))]
    unsafe {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    }
}

fn set_ecore_helper_qos() {
    #[cfg(all(target_os = "macos", not(miri)))]
    unsafe {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
    }
}

struct JobState {
    func: AtomicPtr<()>,
    ctx: AtomicPtr<()>,
    next_task: AtomicUsize,
    total_tasks: AtomicUsize,
    p_active_workers: AtomicUsize,
    e_in_flight: AtomicUsize,
    job_open: AtomicBool,
    sleeping_workers: AtomicUsize,
    tail_guard: usize,
    epoch: AtomicU64,
    shutdown: AtomicUsize,
    sleep_lock: Mutex<u64>,
    sleep_cv: Condvar,
}

pub struct FastPool {
    state: Arc<JobState>,
    p_threads: usize,
    num_threads: usize,
    handles: Vec<thread::JoinHandle<()>>,
}

impl FastPool {
    /// Creates a homogeneous P-core pool (`QOS_CLASS_USER_INTERACTIVE`).
    pub fn new(num_threads: usize) -> Self {
        Self::new_amp(num_threads, 0)
    }

    /// Creates an AMP-aware pool with `p_threads` P-core threads (`QOS_CLASS_USER_INTERACTIVE`,
    /// including the calling thread) and `e_threads` opportunistic E-core helper threads
    /// (`QOS_CLASS_USER_INITIATED`) guarded by a Dekker fence + CAS tail guard.
    pub fn new_amp(p_threads: usize, e_threads: usize) -> Self {
        assert!(p_threads >= 1);
        let num_threads = p_threads + e_threads;
        promote_current_thread_pcore();
        let state = Arc::new(JobState {
            func: AtomicPtr::new(core::ptr::null_mut()),
            ctx: AtomicPtr::new(core::ptr::null_mut()),
            next_task: AtomicUsize::new(0),
            total_tasks: AtomicUsize::new(0),
            p_active_workers: AtomicUsize::new(0),
            e_in_flight: AtomicUsize::new(0),
            job_open: AtomicBool::new(false),
            sleeping_workers: AtomicUsize::new(0),
            tail_guard: p_threads.saturating_mul(2) + 4,
            epoch: AtomicU64::new(0),
            shutdown: AtomicUsize::new(0),
            sleep_lock: Mutex::new(0),
            sleep_cv: Condvar::new(),
        });

        let mut handles = Vec::with_capacity(num_threads - 1);
        for _ in 1..p_threads {
            let st = Arc::clone(&state);
            handles.push(thread::spawn(move || {
                promote_current_thread_pcore();
                p_worker_loop(&st);
            }));
        }
        for _ in 0..e_threads {
            let st = Arc::clone(&state);
            handles.push(thread::spawn(move || {
                set_ecore_helper_qos();
                e_worker_loop(&st);
            }));
        }

        Self {
            state,
            p_threads,
            num_threads,
            handles,
        }
    }

    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Executes `f(task_idx)` for every `task_idx in 0..total_tasks` across all threads
    /// (including the calling thread) using dynamic atomic work-stealing.
    pub fn run_tasks<F: Fn(usize) + Sync>(&self, total_tasks: usize, f: &F) {
        if total_tasks == 0 {
            return;
        }
        if self.num_threads == 1 || total_tasks == 1 {
            for i in 0..total_tasks {
                f(i);
            }
            return;
        }

        fn trampoline<F: Fn(usize) + Sync>(ctx: *const (), idx: usize) {
            let func = unsafe { &*(ctx as *const F) };
            func(idx);
        }

        let fn_ptr = trampoline::<F> as *const () as *mut ();
        let ctx_ptr = (f as *const F) as *mut ();

        self.state.func.store(fn_ptr, Ordering::Relaxed);
        self.state.ctx.store(ctx_ptr, Ordering::Relaxed);
        self.state.next_task.store(0, Ordering::Relaxed);
        self.state.total_tasks.store(total_tasks, Ordering::Relaxed);
        self.state
            .p_active_workers
            .store(self.p_threads - 1, Ordering::Release);
        self.state.job_open.store(true, Ordering::SeqCst);

        let new_epoch = self.state.epoch.fetch_add(1, Ordering::SeqCst) + 1;
        if self.state.sleeping_workers.load(Ordering::SeqCst) != 0 {
            let mut g = self.state.sleep_lock.lock().unwrap();
            *g = new_epoch;
            self.state.sleep_cv.notify_all();
        }

        // Calling thread participates directly (P-core, no tail guard)
        drain_p_tasks(&self.state, fn_ptr, ctx_ptr, total_tasks);

        // Wait for all P-core workers
        while self.state.p_active_workers.load(Ordering::Acquire) != 0 {
            core::hint::spin_loop();
        }

        // Close job window (Dekker SeqCst fence) and drain ONLY E-cores currently in flight
        self.state.job_open.store(false, Ordering::SeqCst);
        while self.state.e_in_flight.load(Ordering::SeqCst) != 0 {
            core::hint::spin_loop();
        }
    }
}

impl Drop for FastPool {
    fn drop(&mut self) {
        self.state.shutdown.store(1, Ordering::SeqCst);
        {
            let mut g = self.state.sleep_lock.lock().unwrap();
            *g = u64::MAX;
            self.state.sleep_cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

#[inline(always)]
fn drain_p_tasks(state: &JobState, fn_ptr: *mut (), ctx_ptr: *mut (), total: usize) {
    let f: fn(*const (), usize) = unsafe { core::mem::transmute(fn_ptr) };
    loop {
        let idx = state.next_task.fetch_add(1, Ordering::Relaxed);
        if idx >= total {
            break;
        }
        f(ctx_ptr as *const (), idx);
    }
}

#[inline(always)]
fn drain_e_tasks(state: &JobState, fn_ptr: *mut (), ctx_ptr: *mut (), total: usize) {
    let f: fn(*const (), usize) = unsafe { core::mem::transmute(fn_ptr) };
    let cutoff = total.saturating_sub(state.tail_guard);
    loop {
        let cur = state.next_task.load(Ordering::Relaxed);
        if cur >= cutoff {
            break;
        }
        if state
            .next_task
            .compare_exchange_weak(cur, cur + 1, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            f(ctx_ptr as *const (), cur);
        }
    }
}

fn wait_for_epoch(state: &JobState, seen_epoch: u64) -> Option<u64> {
    let mut spins = 0u32;
    let mut cur = state.epoch.load(Ordering::Acquire);
    while cur == seen_epoch {
        if state.shutdown.load(Ordering::Acquire) != 0 {
            return None;
        }
        if spins < 20_000 {
            core::hint::spin_loop();
            spins += 1;
        } else {
            state.sleeping_workers.fetch_add(1, Ordering::SeqCst);
            let mut g = state.sleep_lock.lock().unwrap();
            while state.epoch.load(Ordering::Acquire) == seen_epoch
                && state.shutdown.load(Ordering::Acquire) == 0
            {
                g = state.sleep_cv.wait(g).unwrap();
            }
            drop(g);
            state.sleeping_workers.fetch_sub(1, Ordering::SeqCst);
            if state.shutdown.load(Ordering::Acquire) != 0 {
                return None;
            }
            spins = 0;
        }
        cur = state.epoch.load(Ordering::Acquire);
    }
    Some(cur)
}

fn p_worker_loop(state: &JobState) {
    let mut seen_epoch = 0u64;
    while let Some(cur) = wait_for_epoch(state, seen_epoch) {
        seen_epoch = cur;
        let fn_ptr = state.func.load(Ordering::Relaxed);
        let ctx_ptr = state.ctx.load(Ordering::Relaxed);
        let total = state.total_tasks.load(Ordering::Relaxed);
        drain_p_tasks(state, fn_ptr, ctx_ptr, total);
        state.p_active_workers.fetch_sub(1, Ordering::Release);
    }
}

fn e_worker_loop(state: &JobState) {
    let mut seen_epoch = 0u64;
    while let Some(cur) = wait_for_epoch(state, seen_epoch) {
        seen_epoch = cur;
        // Dekker entry: announce in-flight BEFORE checking job_open!
        state.e_in_flight.fetch_add(1, Ordering::SeqCst);
        if state.job_open.load(Ordering::SeqCst) && state.epoch.load(Ordering::Acquire) == cur {
            let fn_ptr = state.func.load(Ordering::Relaxed);
            let ctx_ptr = state.ctx.load(Ordering::Relaxed);
            let total = state.total_tasks.load(Ordering::Relaxed);
            drain_e_tasks(state, fn_ptr, ctx_ptr, total);
        }
        state.e_in_flight.fetch_sub(1, Ordering::SeqCst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn fast_pool_amp_executes_every_task_exactly_once() {
        let pool = FastPool::new_amp(2, 2);
        for total in [0usize, 1, 2, 7, 32, 64] {
            let hits: Vec<AtomicUsize> = (0..total).map(|_| AtomicUsize::new(0)).collect();
            pool.run_tasks(total, &|idx| {
                hits[idx].fetch_add(1, Ordering::Relaxed);
            });
            for (i, h) in hits.iter().enumerate() {
                assert_eq!(h.load(Ordering::Acquire), 1, "task {i}/{total} missed or duplicated");
            }
        }
    }
}
