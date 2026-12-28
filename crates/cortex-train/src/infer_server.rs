//! Fixed-shape batched GPU inference server for N Rayon / OS simulation workers.
//!
//! Keeps a single thread as exclusive owner of the GPU/CUDA context (zero mutex contention on
//! device handles), buckets requests into strictly fixed padded shapes `(fixed_batch, bucket_n)`,
//! runs a startup warmup batch per bucket before accepting work, falls back to a CPU closure on
//! queue saturation or oversized inputs, and records latency/fill statistics (with optional
//! `LoadBalancer` integration).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::pipeline::{DispatchKey, GpuTiming, LoadBalancer, OpKind};

/// Configuration for `BatchedInferServer`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InferServerConfig {
    /// Strictly fixed padded batch size passed to `eval_batch` (default `256`).
    pub fixed_batch: usize,
    /// Fixed shape buckets (e.g. padded entity counts `[32, 64]`). Automatically sorted & deduped.
    pub buckets: Vec<usize>,
    /// Bounded capacity of the MPSC request channel (default `1024`).
    pub queue_capacity: usize,
    /// Max wait time in microseconds before flushing a partially filled bucket (default `250`).
    pub max_wait_us: u64,
    /// Run 1 dummy warmup batch per `(fixed_batch, bucket_n)` before accepting work (default `true`).
    pub run_warmup: bool,
    /// Operation class reported when updating an attached `LoadBalancer`.
    pub op_kind: OpKind,
}

impl Default for InferServerConfig {
    fn default() -> Self {
        Self {
            fixed_batch: 256,
            buckets: vec![32, 64],
            queue_capacity: 1024,
            max_wait_us: 250,
            run_warmup: true,
            op_kind: OpKind::EvalValueAndPrior,
        }
    }
}

/// Snapshot of server throughput, fill ratio, latency, and overflow fallback counters.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct InferServerStats {
    pub batches_run: u64,
    pub total_items: u64,
    pub avg_fill: f64,
    pub avg_batch_us: f64,
    pub overflow_cpu_count: u64,
    pub warmup_batches: u64,
}

/// Startup warmup hook defining dummy padded input construction for each `(fixed_batch, bucket_n)`
/// bucket and optional post-warmup notification.
pub struct StartupWarmup<In> {
    make_dummy: Box<dyn FnMut(usize) -> In + Send + 'static>,
    on_bucket_warmed: Option<Box<dyn FnMut(usize, usize) + Send + 'static>>,
}

impl<In: Send + 'static> StartupWarmup<In> {
    /// Creates a warmup/padding hook from a dummy-input generator `make_dummy(bucket_n) -> In`.
    pub fn new<F>(make_dummy: F) -> Self
    where
        F: FnMut(usize) -> In + Send + 'static,
    {
        Self {
            make_dummy: Box::new(make_dummy),
            on_bucket_warmed: None,
        }
    }

    /// Optional callback invoked as `(fixed_batch, bucket_n)` right after each warmup batch completes.
    pub fn with_on_warmed<G>(mut self, f: G) -> Self
    where
        G: FnMut(usize, usize) + Send + 'static,
    {
        self.on_bucket_warmed = Some(Box::new(f));
        self
    }
}

struct InferRequest<In, Out> {
    bucket_idx: usize,
    input: In,
    submitted_at: Instant,
    reply_tx: SyncSender<Out>,
}

struct SharedMetrics {
    fixed_batch: usize,
    batches_run: AtomicU64,
    total_items: AtomicU64,
    total_batch_ns: AtomicU64,
    overflow_cpu_count: AtomicU64,
    warmup_batches: AtomicU64,
}

impl SharedMetrics {
    fn new(fixed_batch: usize) -> Self {
        Self {
            fixed_batch,
            batches_run: AtomicU64::new(0),
            total_items: AtomicU64::new(0),
            total_batch_ns: AtomicU64::new(0),
            overflow_cpu_count: AtomicU64::new(0),
            warmup_batches: AtomicU64::new(0),
        }
    }

    fn snapshot(&self) -> InferServerStats {
        let batches_run = self.batches_run.load(Ordering::Relaxed);
        let total_items = self.total_items.load(Ordering::Relaxed);
        let total_batch_ns = self.total_batch_ns.load(Ordering::Relaxed);
        let overflow_cpu_count = self.overflow_cpu_count.load(Ordering::Relaxed);
        let warmup_batches = self.warmup_batches.load(Ordering::Relaxed);
        let avg_fill = if batches_run > 0 {
            total_items as f64 / (batches_run as f64 * self.fixed_batch as f64)
        } else {
            0.0
        };
        let avg_batch_us = if batches_run > 0 {
            (total_batch_ns as f64 / batches_run as f64) * 1e-3
        } else {
            0.0
        };
        InferServerStats {
            batches_run,
            total_items,
            avg_fill,
            avg_batch_us,
            overflow_cpu_count,
            warmup_batches,
        }
    }
}

struct SharedState<In, Out> {
    buckets: Vec<usize>,
    fixed_batch: usize,
    op_kind: OpKind,
    tx: Mutex<Option<SyncSender<InferRequest<In, Out>>>>,
    cpu_fallback: Arc<dyn Fn(usize, In) -> Out + Send + Sync>,
    metrics: Arc<SharedMetrics>,
    load_balancer: Option<Arc<Mutex<LoadBalancer>>>,
}

/// Thread-safe (`Clone + Send + Sync`) worker handle to submit eval requests from Rayon or OS threads.
pub struct InferClient<In, Out> {
    shared: Arc<SharedState<In, Out>>,
}

impl<In, Out> Clone for InferClient<In, Out> {
    fn clone(&self) -> Self {
        Self {
            shared: Arc::clone(&self.shared),
        }
    }
}

impl<In: Send + 'static, Out: Send + 'static> InferClient<In, Out> {
    /// Submits one evaluation request of logical size `shape_n` (e.g. entity count) to the server.
    ///
    /// - Routes to the smallest fixed bucket `bucket_n >= shape_n`.
    /// - If `shape_n` exceeds all configured buckets, or the bounded queue is full, or the server
    ///   has shut down, runs the caller-side CPU fallback closure immediately and increments
    ///   `overflow_cpu_count`.
    pub fn infer(&self, shape_n: usize, input: In) -> Out {
        let Some(bucket_idx) = self.shared.buckets.iter().position(|&b| shape_n <= b) else {
            return self.run_cpu_fallback(shape_n, input, false);
        };

        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let req = InferRequest {
            bucket_idx,
            input,
            submitted_at: Instant::now(),
            reply_tx,
        };

        let send_res = {
            let guard = self.shared.tx.lock().unwrap();
            match guard.as_ref() {
                Some(tx) => tx.try_send(req),
                None => Err(TrySendError::Disconnected(req)),
            }
        };

        match send_res {
            Ok(()) => reply_rx
                .recv()
                .expect("BatchedInferServer dropped reply channel before sending output"),
            Err(TrySendError::Full(req)) => self.run_cpu_fallback(shape_n, req.input, true),
            Err(TrySendError::Disconnected(req)) => {
                self.run_cpu_fallback(shape_n, req.input, false)
            }
        }
    }

    fn run_cpu_fallback(&self, shape_n: usize, input: In, queue_full: bool) -> Out {
        self.shared
            .metrics
            .overflow_cpu_count
            .fetch_add(1, Ordering::Relaxed);
        let t0 = Instant::now();
        let out = (self.shared.cpu_fallback)(shape_n, input);
        if let Some(ref lb_arc) = self.shared.load_balancer
            && let Ok(mut lb) = lb_arc.lock()
        {
            let us = t0.elapsed().as_secs_f32() * 1e6;
            let key = DispatchKey::new(self.shared.op_kind, 1, shape_n, 0);
            lb.record_cpu_us(key, us);
            if queue_full {
                let bkey = DispatchKey::new(
                    self.shared.op_kind,
                    self.shared.fixed_batch,
                    shape_n,
                    0,
                );
                lb.record_gpu_fallback(bkey);
            }
        }
        out
    }

    /// Returns a live snapshot of server statistics.
    pub fn stats(&self) -> InferServerStats {
        self.shared.metrics.snapshot()
    }
}

struct BucketBuffer<In, Out> {
    bucket_n: usize,
    dummy: In,
    inputs: Vec<In>,
    replies: Vec<SyncSender<Out>>,
    first_at: Option<Instant>,
}

/// Single-owner fixed-shape batched inference server.
pub struct BatchedInferServer<In: Send + 'static, Out: Send + 'static> {
    shared: Arc<SharedState<In, Out>>,
    worker: Option<JoinHandle<()>>,
}

impl<In: Clone + Send + 'static, Out: Send + 'static> BatchedInferServer<In, Out> {
    /// Starts the single-owner inference thread, completes `StartupWarmup` (1 dummy batch per
    /// fixed `(fixed_batch, bucket_n)` bucket when `cfg.run_warmup == true`), and only then
    /// returns the running server handle.
    pub fn start<E, C>(
        cfg: InferServerConfig,
        warmup: StartupWarmup<In>,
        eval_batch: E,
        cpu_fallback: C,
    ) -> Self
    where
        E: FnMut(usize, &[In], &mut Vec<Out>) + Send + 'static,
        C: Fn(usize, In) -> Out + Send + Sync + 'static,
    {
        Self::start_with_load_balancer(cfg, warmup, eval_batch, cpu_fallback, None)
    }

    /// Same as `start`, additionally recording GPU batch timings and CPU overflow fallbacks into
    /// a shared `LoadBalancer`.
    pub fn start_with_load_balancer<E, C>(
        cfg: InferServerConfig,
        mut warmup: StartupWarmup<In>,
        mut eval_batch: E,
        cpu_fallback: C,
        load_balancer: Option<Arc<Mutex<LoadBalancer>>>,
    ) -> Self
    where
        E: FnMut(usize, &[In], &mut Vec<Out>) + Send + 'static,
        C: Fn(usize, In) -> Out + Send + Sync + 'static,
    {
        let fixed_batch = cfg.fixed_batch.max(1);
        let mut buckets = cfg.buckets.clone();
        buckets.sort_unstable();
        buckets.dedup();
        assert!(!buckets.is_empty(), "InferServerConfig::buckets must not be empty");

        let queue_cap = cfg.queue_capacity.max(1);
        let max_wait = Duration::from_micros(cfg.max_wait_us.max(1));
        let run_warmup = cfg.run_warmup;
        let op_kind = cfg.op_kind;

        let (tx, rx) = mpsc::sync_channel::<InferRequest<In, Out>>(queue_cap);
        let metrics = Arc::new(SharedMetrics::new(fixed_batch));
        let shared = Arc::new(SharedState {
            buckets: buckets.clone(),
            fixed_batch,
            op_kind,
            tx: Mutex::new(Some(tx)),
            cpu_fallback: Arc::new(cpu_fallback),
            metrics: Arc::clone(&metrics),
            load_balancer: load_balancer.clone(),
        });

        let (ready_tx, ready_rx) = mpsc::sync_channel::<()>(1);

        let worker = thread::Builder::new()
            .name("cortex-infer-server".into())
            .spawn(move || {
                // Preallocate per-bucket fixed-shape input buffers + shared output buffer once.
                let mut bucket_bufs: Vec<BucketBuffer<In, Out>> = buckets
                    .iter()
                    .map(|&bn| {
                        let dummy = (warmup.make_dummy)(bn);
                        let inputs = vec![dummy.clone(); fixed_batch];
                        BucketBuffer {
                            bucket_n: bn,
                            dummy,
                            inputs,
                            replies: Vec::with_capacity(fixed_batch),
                            first_at: None,
                        }
                    })
                    .collect();
                let mut output_buf: Vec<Out> = Vec::with_capacity(fixed_batch);

                // StartupWarmup: run 1 dummy batch per fixed (fixed_batch, bucket_n) BEFORE accepting work.
                if run_warmup {
                    for b in &bucket_bufs {
                        output_buf.clear();
                        eval_batch(b.bucket_n, &b.inputs, &mut output_buf);
                        assert_eq!(
                            output_buf.len(),
                            fixed_batch,
                            "eval_batch must produce exactly fixed_batch ({fixed_batch}) outputs during warmup"
                        );
                        output_buf.clear();
                        metrics.warmup_batches.fetch_add(1, Ordering::Relaxed);
                        if let Some(ref mut cb) = warmup.on_bucket_warmed {
                            cb(fixed_batch, b.bucket_n);
                        }
                    }
                }
                let _ = ready_tx.send(());

                let flush = |b: &mut BucketBuffer<In, Out>,
                             eval_batch: &mut E,
                             output_buf: &mut Vec<Out>| {
                    let valid = b.replies.len();
                    if valid == 0 {
                        return;
                    }
                    for slot in &mut b.inputs[valid..fixed_batch] {
                        slot.clone_from(&b.dummy);
                    }
                    let t0 = Instant::now();
                    let queue_us = b
                        .first_at
                        .map(|t| t0.saturating_duration_since(t).as_secs_f32() * 1e6)
                        .unwrap_or(0.0);

                    output_buf.clear();
                    eval_batch(b.bucket_n, &b.inputs, output_buf);
                    assert_eq!(
                        output_buf.len(),
                        fixed_batch,
                        "eval_batch must produce exactly fixed_batch ({fixed_batch}) outputs"
                    );
                    let elapsed_ns = t0.elapsed().as_nanos() as u64;

                    for (reply_tx, out) in b.replies.drain(..).zip(output_buf.drain(..valid)) {
                        let _ = reply_tx.send(out);
                    }
                    output_buf.clear();
                    b.first_at = None;

                    metrics.batches_run.fetch_add(1, Ordering::Relaxed);
                    metrics.total_items.fetch_add(valid as u64, Ordering::Relaxed);
                    metrics.total_batch_ns.fetch_add(elapsed_ns, Ordering::Relaxed);

                    if let Some(ref lb_arc) = load_balancer
                        && let Ok(mut lb) = lb_arc.lock()
                    {
                        let key = DispatchKey::new(op_kind, fixed_batch, b.bucket_n, 0);
                        lb.record_gpu_timing(
                            key,
                            GpuTiming {
                                queue_us,
                                transfer_us: 0.0,
                                exec_us: (elapsed_ns as f32) * 1e-3,
                                return_us: 0.0,
                            },
                        );
                    }
                };

                loop {
                    // Find earliest deadline across all non-empty buckets.
                    let earliest = bucket_bufs
                        .iter()
                        .filter_map(|b| b.first_at)
                        .min()
                        .map(|t| t + max_wait);

                    match earliest {
                        None => match rx.recv() {
                            Ok(req) => {
                                let b = &mut bucket_bufs[req.bucket_idx];
                                let pos = b.replies.len();
                                b.inputs[pos] = req.input;
                                b.replies.push(req.reply_tx);
                                if b.first_at.is_none() {
                                    b.first_at = Some(req.submitted_at);
                                }
                                if b.replies.len() == fixed_batch {
                                    flush(b, &mut eval_batch, &mut output_buf);
                                }
                            }
                            Err(_) => break,
                        },
                        Some(deadline) => {
                            let now = Instant::now();
                            if now >= deadline {
                                for b in &mut bucket_bufs {
                                    if let Some(first) = b.first_at
                                        && now >= first + max_wait
                                    {
                                        flush(b, &mut eval_batch, &mut output_buf);
                                    }
                                }
                                continue;
                            }
                            match rx.recv_timeout(deadline - now) {
                                Ok(req) => {
                                    let b = &mut bucket_bufs[req.bucket_idx];
                                    let pos = b.replies.len();
                                    b.inputs[pos] = req.input;
                                    b.replies.push(req.reply_tx);
                                    if b.first_at.is_none() {
                                        b.first_at = Some(req.submitted_at);
                                    }
                                    if b.replies.len() == fixed_batch {
                                        flush(b, &mut eval_batch, &mut output_buf);
                                    }
                                }
                                Err(RecvTimeoutError::Timeout) => {
                                    let now = Instant::now();
                                    for b in &mut bucket_bufs {
                                        if let Some(first) = b.first_at
                                            && now >= first + max_wait
                                        {
                                            flush(b, &mut eval_batch, &mut output_buf);
                                        }
                                    }
                                }
                                Err(RecvTimeoutError::Disconnected) => break,
                            }
                        }
                    }
                }

                // Drain any remaining queued or buffered items before exiting cleanly.
                while let Ok(req) = rx.try_recv() {
                    let b = &mut bucket_bufs[req.bucket_idx];
                    let pos = b.replies.len();
                    b.inputs[pos] = req.input;
                    b.replies.push(req.reply_tx);
                    if b.first_at.is_none() {
                        b.first_at = Some(req.submitted_at);
                    }
                    if b.replies.len() == fixed_batch {
                        flush(b, &mut eval_batch, &mut output_buf);
                    }
                }
                for b in &mut bucket_bufs {
                    flush(b, &mut eval_batch, &mut output_buf);
                }
            })
            .expect("spawn cortex-infer-server thread");

        // Block until StartupWarmup completes before exposing client handles.
        ready_rx
            .recv()
            .expect("cortex-infer-server panicked during startup warmup");

        Self {
            shared,
            worker: Some(worker),
        }
    }

    /// Returns a `Clone + Send + Sync` client handle for worker threads.
    pub fn client(&self) -> InferClient<In, Out> {
        InferClient {
            shared: Arc::clone(&self.shared),
        }
    }

    /// Returns a live snapshot of throughput, fill, latency, warmup, and overflow statistics.
    pub fn stats(&self) -> InferServerStats {
        self.shared.metrics.snapshot()
    }

    /// Closes the request channel, drains all accepted requests cleanly, and joins the owner thread.
    pub fn shutdown(mut self) -> InferServerStats {
        self.shutdown_inner();
        self.shared.metrics.snapshot()
    }

    fn shutdown_inner(&mut self) {
        if let Ok(mut guard) = self.shared.tx.lock() {
            guard.take();
        }
        if let Some(handle) = self.worker.take() {
            handle.join().expect("cortex-infer-server thread panicked");
        }
    }
}

impl<In: Send + 'static, Out: Send + 'static> Drop for BatchedInferServer<In, Out> {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.shared.tx.lock() {
            guard.take();
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rayon::prelude::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn warmup_fixed_shape_padding_and_concurrent_routing() {
        let warmup_log = Arc::new(Mutex::new(Vec::<(usize, usize)>::new()));
        let warmup_log_c = Arc::clone(&warmup_log);
        let seen_shapes = Arc::new(Mutex::new(Vec::<(usize, usize)>::new()));
        let seen_shapes_c = Arc::clone(&seen_shapes);

        let lb = Arc::new(Mutex::new(LoadBalancer::new(32, 64, 8, 128, 16, 256)));

        let cfg = InferServerConfig {
            fixed_batch: 8,
            buckets: vec![64, 32], // deliberately unsorted to verify sorting
            queue_capacity: 256,
            max_wait_us: 2_000,
            run_warmup: true,
            op_kind: OpKind::EvalValueAndPrior,
        };

        let warmup = StartupWarmup::new(|bucket_n| (usize::MAX, bucket_n as i64))
            .with_on_warmed(move |b, n| warmup_log_c.lock().unwrap().push((b, n)));

        let server = BatchedInferServer::start_with_load_balancer(
            cfg,
            warmup,
            move |bucket_n, batch_in: &[(usize, i64)], batch_out: &mut Vec<(usize, usize, i64)>| {
                // Strictly fixed batch shape on every single call.
                assert_eq!(batch_in.len(), 8);
                seen_shapes_c.lock().unwrap().push((batch_in.len(), bucket_n));
                for &(id, val) in batch_in {
                    batch_out.push((id, bucket_n, val * 3 + 7));
                }
            },
            |shape_n, (id, val)| (id, shape_n + 10_000, val * 3 + 7),
            Some(Arc::clone(&lb)),
        );

        // Warmup must already have finished for both buckets [32, 64] BEFORE any request is sent.
        assert_eq!(*warmup_log.lock().unwrap(), vec![(8, 32), (8, 64)]);
        assert_eq!(server.stats().warmup_batches, 2);
        assert_eq!(server.stats().batches_run, 0);

        let client = server.client();
        // Fan out 128 concurrent requests across Rayon workers mixing buckets 32 & 64 + 8 oversized (>64).
        let results: Vec<(usize, usize, i64)> = (0..136usize)
            .into_par_iter()
            .map(|id| {
                let shape_n = if id >= 128 {
                    96 // oversized -> CPU fallback
                } else if id % 2 == 0 {
                    20 // fits bucket 32
                } else {
                    48 // fits bucket 64
                };
                client.infer(shape_n, (id, id as i64))
            })
            .collect();

        for (id, (got_id, got_bucket, got_val)) in results.iter().enumerate() {
            assert_eq!(*got_id, id, "mismatched output routing for worker {id}");
            assert_eq!(*got_val, (id as i64) * 3 + 7);
            if id >= 128 {
                assert_eq!(*got_bucket, 10_096, "oversized request must take CPU fallback");
            } else if id % 2 == 0 {
                assert_eq!(*got_bucket, 32);
            } else {
                assert_eq!(*got_bucket, 64);
            }
        }

        let final_stats = server.shutdown();
        assert_eq!(final_stats.warmup_batches, 2);
        assert_eq!(final_stats.total_items, 128);
        assert_eq!(final_stats.overflow_cpu_count, 8);
        assert!(final_stats.batches_run > 0);
        assert!(final_stats.avg_fill > 0.0 && final_stats.avg_fill <= 1.0);
        assert!(final_stats.avg_batch_us >= 0.0);

        // Every eval_batch call (2 warmup + batches_run) had strictly fixed_batch == 8.
        let shapes = seen_shapes.lock().unwrap();
        assert_eq!(shapes.len(), 2 + final_stats.batches_run as usize);
        assert!(shapes.iter().all(|&(b, n)| b == 8 && (n == 32 || n == 64)));

        // LoadBalancer recorded GPU timings for fixed buckets and CPU timing for oversized fallback.
        let lb_guard = lb.lock().unwrap();
        assert!(
            lb_guard
                .bucket_stats(DispatchKey::new(OpKind::EvalValueAndPrior, 8, 32, 0))
                .unwrap()
                .gpu_samples
                > 0
        );
        assert!(
            lb_guard
                .bucket_stats(DispatchKey::new(OpKind::EvalValueAndPrior, 1, 96, 0))
                .unwrap()
                .cpu_samples
                >= 8
        );
    }

    #[test]
    fn queue_overflow_falls_back_to_cpu_and_clean_shutdown() {
        let cpu_calls = Arc::new(AtomicUsize::new(0));
        let cpu_calls_c = Arc::clone(&cpu_calls);

        let cfg = InferServerConfig {
            fixed_batch: 2,
            buckets: vec![32],
            queue_capacity: 1, // tiny bounded channel to force deterministic overflow
            max_wait_us: 1_000,
            run_warmup: false,
            op_kind: OpKind::EvalValue,
        };

        let server = BatchedInferServer::start(
            cfg,
            StartupWarmup::new(|_| 0i32),
            |_bucket_n, batch_in: &[i32], batch_out: &mut Vec<i32>| {
                // Slow GPU batch so concurrent callers hit queue_capacity=1 and fall back to CPU.
                thread::sleep(Duration::from_millis(15));
                for &x in batch_in {
                    batch_out.push(x + 1);
                }
            },
            move |_shape_n, x| {
                cpu_calls_c.fetch_add(1, Ordering::Relaxed);
                x + 1
            },
        );

        let client = server.client();
        let handles: Vec<_> = (0..12i32)
            .map(|i| {
                let c = client.clone();
                thread::spawn(move || (i, c.infer(16, i)))
            })
            .collect();

        for h in handles {
            let (i, out) = h.join().unwrap();
            assert_eq!(out, i + 1);
        }

        let stats = server.shutdown();
        assert!(
            stats.overflow_cpu_count > 0 && cpu_calls.load(Ordering::Relaxed) > 0,
            "expected queue saturation to trigger CPU fallback"
        );
        assert_eq!(
            stats.total_items + stats.overflow_cpu_count,
            12,
            "every request must be answered exactly once (GPU or CPU fallback)"
        );

        // Calling a client handle AFTER shutdown cleanly falls back to CPU instead of panicking.
        let post = client.infer(16, 41);
        assert_eq!(post, 42);
    }
}
