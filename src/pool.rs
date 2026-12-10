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

#[repr(align(64))]
struct CachePadded<T>(T);

impl<T> core::ops::Deref for CachePadded<T> {
    type Target = T;
    #[inline(always)]
    fn deref(&self) -> &T {
        &self.0
    }
}

#[cfg(all(target_os = "linux", not(miri)))]
mod linux_affinity {
    use std::fs;

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct CpuSet {
        bits: [usize; 16], // 1024 CPUs on 64-bit Linux (matches glibc cpu_set_t)
    }

    impl CpuSet {
        pub fn empty() -> Self {
            Self { bits: [0; 16] }
        }
        pub fn set(&mut self, cpu: usize) {
            let word = cpu / (usize::BITS as usize);
            let bit = cpu % (usize::BITS as usize);
            if word < self.bits.len() {
                self.bits[word] |= 1usize << bit;
            }
        }
        pub fn is_set(&self, cpu: usize) -> bool {
            let word = cpu / (usize::BITS as usize);
            let bit = cpu % (usize::BITS as usize);
            word < self.bits.len() && (self.bits[word] & (1usize << bit)) != 0
        }
    }

    unsafe extern "C" {
        fn sched_getaffinity(pid: i32, cpusetsize: usize, mask: *mut CpuSet) -> i32;
        fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const CpuSet) -> i32;
    }

    pub fn get_current_affinity() -> Option<CpuSet> {
        let mut mask = CpuSet::empty();
        let rc = unsafe { sched_getaffinity(0, core::mem::size_of::<CpuSet>(), &mut mask) };
        if rc == 0 { Some(mask) } else { None }
    }

    pub fn pin_current_to(cpu: usize) {
        let mut mask = CpuSet::empty();
        mask.set(cpu);
        let _ = unsafe { sched_setaffinity(0, core::mem::size_of::<CpuSet>(), &mask) };
    }

    pub fn restore_affinity(mask: &CpuSet) {
        let _ = unsafe { sched_setaffinity(0, core::mem::size_of::<CpuSet>(), mask) };
    }

    /// Returns allowed CPUs ordered physical-cores-first (first sibling of each core across
    /// CCDs/NUMA, then second SMT siblings), intersected with the caller's allowed mask.
    pub fn physical_first_cpus(allowed: &CpuSet) -> Vec<usize> {
        let mut primaries = Vec::new();
        let mut secondaries = Vec::new();
        let mut seen = [false; 1024];

        for cpu in 0..1024usize {
            if !allowed.is_set(cpu) || seen[cpu] {
                continue;
            }
            let path = format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list");
            let mut group = Vec::new();
            if let Ok(s) = fs::read_to_string(&path) {
                for part in s.trim().split(',') {
                    if let Some((a, b)) = part.split_once('-') {
                        if let (Ok(lo), Ok(hi)) = (a.parse::<usize>(), b.parse::<usize>()) {
                            for id in lo..=hi {
                                if id < 1024 && allowed.is_set(id) {
                                    group.push(id);
                                }
                            }
                        }
                    } else if let Ok(id) = part.parse::<usize>()
                        && id < 1024
                        && allowed.is_set(id)
                    {
                        group.push(id);
                    }
                }
            }
            if group.is_empty() {
                group.push(cpu);
            }
            group.sort_unstable();
            group.dedup();
            for (idx, &id) in group.iter().enumerate() {
                if !seen[id] {
                    seen[id] = true;
                    if idx == 0 {
                        primaries.push(id);
                    } else {
                        secondaries.push(id);
                    }
                }
            }
        }
        primaries.extend(secondaries);
        primaries
    }
}

struct JobState {
    // Read-mostly job metadata (shared read-only during run_tasks).
    func: AtomicPtr<()>,
    ctx: AtomicPtr<()>,
    total_tasks: AtomicUsize,
    tail_guard: usize,
    // Hot contended atomic counters separated onto distinct 64-byte cache lines
    // to prevent cross-CCD false sharing on multi-CCD x86_64 CPUs.
    next_task: CachePadded<AtomicUsize>,
    p_active_workers: CachePadded<AtomicUsize>,
    epoch: CachePadded<AtomicU64>,
    e_in_flight: CachePadded<AtomicUsize>,
    job_open: CachePadded<AtomicBool>,
    sleeping_workers: AtomicUsize,
    shutdown: AtomicUsize,
    sleep_lock: Mutex<u64>,
    sleep_cv: Condvar,
}

pub struct FastPool {
    state: Arc<JobState>,
    p_threads: usize,
    num_threads: usize,
    handles: Vec<thread::JoinHandle<()>>,
    #[cfg(all(target_os = "linux", not(miri)))]
    saved_caller_affinity: Option<linux_affinity::CpuSet>,
}

impl FastPool {
    /// Creates a homogeneous P-core pool (`QOS_CLASS_USER_INTERACTIVE`).
    pub fn new(num_threads: usize) -> Self {
        Self::new_amp(num_threads, 0)
    }

    /// Creates a topology-pinned homogeneous pool on Linux (pinning workers and caller
    /// physical-cores-first across allowed CPUs, restoring caller affinity on `Drop`).
    /// On non-Linux platforms, equivalent to [`FastPool::new`].
    pub fn new_pinned(num_threads: usize) -> Self {
        #[cfg(all(target_os = "linux", not(miri)))]
        {
            assert!(num_threads >= 1);
            let saved = linux_affinity::get_current_affinity();
            let cpus = saved
                .as_ref()
                .map(linux_affinity::physical_first_cpus)
                .unwrap_or_default();
            // Pin spawned worker threads (1..num_threads) physical-cores-first, leaving
            // cpus[0] free for the calling thread without mutating the caller's process mask
            // (so multiple pinned pools in the same process never collapse onto one core).
            let state = Arc::new(JobState {
                func: AtomicPtr::new(core::ptr::null_mut()),
                ctx: AtomicPtr::new(core::ptr::null_mut()),
                total_tasks: AtomicUsize::new(0),
                tail_guard: num_threads.saturating_mul(2) + 4,
                next_task: CachePadded(AtomicUsize::new(0)),
                p_active_workers: CachePadded(AtomicUsize::new(0)),
                epoch: CachePadded(AtomicU64::new(0)),
                e_in_flight: CachePadded(AtomicUsize::new(0)),
                job_open: CachePadded(AtomicBool::new(false)),
                sleeping_workers: AtomicUsize::new(0),
                shutdown: AtomicUsize::new(0),
                sleep_lock: Mutex::new(0),
                sleep_cv: Condvar::new(),
            });
            let mut handles = Vec::with_capacity(num_threads - 1);
            for w in 1..num_threads {
                let st = Arc::clone(&state);
                let pin_cpu = if cpus.is_empty() { None } else { Some(cpus[w % cpus.len()]) };
                handles.push(thread::spawn(move || {
                    if let Some(c) = pin_cpu {
                        linux_affinity::pin_current_to(c);
                    }
                    p_worker_loop(&st);
                }));
            }
            Self {
                state,
                p_threads: num_threads,
                num_threads,
                handles,
                saved_caller_affinity: None,
            }
        }
        #[cfg(not(all(target_os = "linux", not(miri))))]
        {
            Self::new(num_threads)
        }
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
            total_tasks: AtomicUsize::new(0),
            tail_guard: p_threads.saturating_mul(2) + 4,
            next_task: CachePadded(AtomicUsize::new(0)),
            p_active_workers: CachePadded(AtomicUsize::new(0)),
            epoch: CachePadded(AtomicU64::new(0)),
            e_in_flight: CachePadded(AtomicUsize::new(0)),
            job_open: CachePadded(AtomicBool::new(false)),
            sleeping_workers: AtomicUsize::new(0),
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
            #[cfg(all(target_os = "linux", not(miri)))]
            saved_caller_affinity: None,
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
        #[cfg(all(target_os = "linux", not(miri)))]
        if let Some(ref mask) = self.saved_caller_affinity {
            linux_affinity::restore_affinity(mask);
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
