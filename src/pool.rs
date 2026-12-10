//! Persistent low-latency work-stealing pool pinned to macOS `QOS_CLASS_USER_INTERACTIVE`
//! so Apple Silicon schedules workers onto Performance cores with microsecond wakeup latency.

use std::sync::atomic::{AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
}

#[cfg(target_os = "macos")]
const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;

pub fn promote_current_thread_pcore() {
    #[cfg(target_os = "macos")]
    unsafe {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    }
}

struct JobState {
    /// Function pointer `fn(ctx: *const (), task_idx: usize)`
    func: AtomicPtr<()>,
    ctx: AtomicPtr<()>,
    next_task: AtomicUsize,
    total_tasks: AtomicUsize,
    active_workers: AtomicUsize,
    epoch: AtomicU64,
    shutdown: AtomicUsize,
    sleep_lock: Mutex<u64>,
    sleep_cv: Condvar,
}

pub struct FastPool {
    state: Arc<JobState>,
    num_threads: usize,
    handles: Vec<thread::JoinHandle<()>>,
}

impl FastPool {
    pub fn new(num_threads: usize) -> Self {
        assert!(num_threads >= 1);
        promote_current_thread_pcore();
        let state = Arc::new(JobState {
            func: AtomicPtr::new(core::ptr::null_mut()),
            ctx: AtomicPtr::new(core::ptr::null_mut()),
            next_task: AtomicUsize::new(0),
            total_tasks: AtomicUsize::new(0),
            active_workers: AtomicUsize::new(0),
            epoch: AtomicU64::new(0),
            shutdown: AtomicUsize::new(0),
            sleep_lock: Mutex::new(0),
            sleep_cv: Condvar::new(),
        });

        let mut handles = Vec::with_capacity(num_threads - 1);
        for _ in 1..num_threads {
            let st = Arc::clone(&state);
            handles.push(thread::spawn(move || {
                promote_current_thread_pcore();
                worker_loop(&st);
            }));
        }

        Self {
            state,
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
            .active_workers
            .store(self.num_threads - 1, Ordering::Release);

        let new_epoch = self.state.epoch.fetch_add(1, Ordering::AcqRel) + 1;
        // Wake any parked workers
        {
            let mut g = self.state.sleep_lock.lock().unwrap();
            *g = new_epoch;
            self.state.sleep_cv.notify_all();
        }

        // Calling thread participates directly!
        drain_tasks(&self.state, fn_ptr, ctx_ptr, total_tasks);

        // Wait for all workers to finish their last task
        while self.state.active_workers.load(Ordering::Acquire) != 0 {
            core::hint::spin_loop();
        }
    }
}

impl Drop for FastPool {
    fn drop(&mut self) {
        self.state.shutdown.store(1, Ordering::Release);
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
fn drain_tasks(state: &JobState, fn_ptr: *mut (), ctx_ptr: *mut (), total: usize) {
    let f: fn(*const (), usize) = unsafe { core::mem::transmute(fn_ptr) };
    loop {
        let idx = state.next_task.fetch_add(1, Ordering::Relaxed);
        if idx >= total {
            break;
        }
        f(ctx_ptr as *const (), idx);
    }
}

fn worker_loop(state: &JobState) {
    let mut seen_epoch = 0u64;
    loop {
        // Short active spin before sleeping (keeps back-to-back signs sub-microsecond!)
        let mut spins = 0u32;
        let mut cur = state.epoch.load(Ordering::Acquire);
        while cur == seen_epoch {
            if state.shutdown.load(Ordering::Acquire) != 0 {
                return;
            }
            if spins < 20_000 {
                core::hint::spin_loop();
                spins += 1;
            } else {
                let mut g = state.sleep_lock.lock().unwrap();
                while *g == seen_epoch && state.shutdown.load(Ordering::Acquire) == 0 {
                    g = state.sleep_cv.wait(g).unwrap();
                }
                if state.shutdown.load(Ordering::Acquire) != 0 {
                    return;
                }
                spins = 0;
            }
            cur = state.epoch.load(Ordering::Acquire);
        }
        seen_epoch = cur;

        let fn_ptr = state.func.load(Ordering::Relaxed);
        let ctx_ptr = state.ctx.load(Ordering::Relaxed);
        let total = state.total_tasks.load(Ordering::Relaxed);
        drain_tasks(state, fn_ptr, ctx_ptr, total);
        state.active_workers.fetch_sub(1, Ordering::Release);
    }
}
