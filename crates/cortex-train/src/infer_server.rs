//! Fixed-shape batched GPU inference server for N Rayon / OS simulation workers.
//!
//! Keeps a single thread as exclusive owner of the GPU/CUDA context (zero mutex contention on
//! device handles), buckets requests into strictly fixed padded shapes `(fixed_batch, bucket_n)`,
//! runs a startup warmup batch per bucket before accepting work, falls back to a CPU closure on
//! queue saturation or oversized inputs, and records latency/fill statistics (with optional
//! `LoadBalancer` integration).

use std::any::{Any, TypeId};
use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender, TryRecvError, TrySendError};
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

    /// Optional callback invoked as `(batch_size, bucket_n)` right after each warmup batch completes.
    pub fn with_on_warmed<G>(mut self, f: G) -> Self
    where
        G: FnMut(usize, usize) + Send + 'static,
    {
        self.on_bucket_warmed = Some(Box::new(f));
        self
    }
}

#[repr(align(64))]
struct CachePadded<T>(T);

enum ReplyPayload<In, Out> {
    Ok(Out),
    Returned(In),
    ServerPanicked,
}

type ReplyPair<In, Out> = (
    SyncSender<ReplyPayload<In, Out>>,
    Receiver<ReplyPayload<In, Out>>,
);

struct ReplyToken<In, Out> {
    tx: SyncSender<ReplyPayload<In, Out>>,
    done: bool,
}

impl<In, Out> ReplyToken<In, Out> {
    #[inline]
    fn send_ok(mut self, out: Out) {
        self.done = true;
        let _ = self.tx.try_send(ReplyPayload::Ok(out));
    }

    #[inline]
    fn send_returned(mut self, input: In) {
        self.done = true;
        let _ = self.tx.try_send(ReplyPayload::Returned(input));
    }

    #[inline]
    fn cancel(mut self) {
        self.done = true;
    }
}

impl<In, Out> Drop for ReplyToken<In, Out> {
    fn drop(&mut self) {
        if !self.done {
            let _ = self.tx.try_send(ReplyPayload::ServerPanicked);
        }
    }
}

thread_local! {
    static TLS_REPLY_CHANNELS: RefCell<Vec<(TypeId, Box<dyn Any>)>> = const { RefCell::new(Vec::new()) };
}

#[inline]
fn take_tls_reply_pair<In: Send + 'static, Out: Send + 'static>() -> ReplyPair<In, Out> {
    let tid = TypeId::of::<(In, Out)>();
    TLS_REPLY_CHANNELS.with(|cell| {
        let mut slots = cell.borrow_mut();
        for (t, entry) in slots.iter_mut() {
            if *t == tid
                && let Some(opt) = entry.downcast_mut::<Option<ReplyPair<In, Out>>>()
            {
                return opt.take().unwrap_or_else(|| mpsc::sync_channel(1));
            }
        }
        slots.push((tid, Box::new(None::<ReplyPair<In, Out>>)));
        mpsc::sync_channel(1)
    })
}

#[inline]
fn return_tls_reply_pair<In: Send + 'static, Out: Send + 'static>(pair: ReplyPair<In, Out>) {
    let tid = TypeId::of::<(In, Out)>();
    let _ = TLS_REPLY_CHANNELS.try_with(|cell| {
        if let Ok(mut slots) = cell.try_borrow_mut() {
            for (t, entry) in slots.iter_mut() {
                if *t == tid
                    && let Some(opt) = entry.downcast_mut::<Option<ReplyPair<In, Out>>>()
                {
                    *opt = Some(pair);
                    return;
                }
            }
        }
    });
}

struct InferRequest<In, Out> {
    bucket_idx: usize,
    input: Option<In>,
    reply: Option<ReplyToken<In, Out>>,
}

impl<In, Out> Drop for InferRequest<In, Out> {
    fn drop(&mut self) {
        if let (Some(input), Some(reply)) = (self.input.take(), self.reply.take()) {
            reply.send_returned(input);
        }
    }
}

enum ServerMsg<In, Out> {
    Req(InferRequest<In, Out>),
    Shutdown,
}

struct ServerCounters {
    batches_run: AtomicU64,
    total_items: AtomicU64,
    total_dispatched_slots: AtomicU64,
    total_batch_ns: AtomicU64,
    warmup_batches: AtomicU64,
}

struct SharedMetrics {
    /// Updated exclusively by the single owner server thread.
    server: CachePadded<ServerCounters>,
    /// Updated concurrently by worker threads on overflow/oversized/post-shutdown fallback.
    overflow_cpu_count: CachePadded<AtomicU64>,
}

impl SharedMetrics {
    fn new() -> Self {
        Self {
            server: CachePadded(ServerCounters {
                batches_run: AtomicU64::new(0),
                total_items: AtomicU64::new(0),
                total_dispatched_slots: AtomicU64::new(0),
                total_batch_ns: AtomicU64::new(0),
                warmup_batches: AtomicU64::new(0),
            }),
            overflow_cpu_count: CachePadded(AtomicU64::new(0)),
        }
    }

    fn snapshot(&self) -> InferServerStats {
        let batches_run = self.server.0.batches_run.load(Ordering::Relaxed);
        let total_items = self.server.0.total_items.load(Ordering::Relaxed);
        let total_dispatched_slots = self.server.0.total_dispatched_slots.load(Ordering::Relaxed);
        let total_batch_ns = self.server.0.total_batch_ns.load(Ordering::Relaxed);
        let overflow_cpu_count = self.overflow_cpu_count.0.load(Ordering::Relaxed);
        let warmup_batches = self.server.0.warmup_batches.load(Ordering::Relaxed);
        let avg_fill = if total_dispatched_slots > 0 {
            total_items as f64 / total_dispatched_slots as f64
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
    batch_sizes: Vec<usize>,
    op_kind: OpKind,
    closed: CachePadded<AtomicBool>,
    cpu_fallback: Arc<dyn Fn(usize, In) -> Out + Send + Sync>,
    metrics: Arc<SharedMetrics>,
    load_balancer: Option<Arc<Mutex<LoadBalancer>>>,
}

/// Thread-safe (`Clone + Send + Sync`) worker handle to submit eval requests from Rayon or OS threads.
pub struct InferClient<In, Out> {
    shared: Arc<SharedState<In, Out>>,
    tx: SyncSender<ServerMsg<In, Out>>,
}

impl<In, Out> Clone for InferClient<In, Out> {
    fn clone(&self) -> Self {
        Self {
            shared: Arc::clone(&self.shared),
            tx: self.tx.clone(),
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
            return self.run_cpu_fallback(shape_n, input, None);
        };
        if self.shared.closed.0.load(Ordering::Acquire) {
            return self.run_cpu_fallback(shape_n, input, None);
        }
        let bucket_n = self.shared.buckets[bucket_idx];

        let (reply_tx, reply_rx) = take_tls_reply_pair::<In, Out>();
        let reply = ReplyToken {
            tx: reply_tx.clone(),
            done: false,
        };
        let req = InferRequest {
            bucket_idx,
            input: Some(input),
            reply: Some(reply),
        };

        match self.tx.try_send(ServerMsg::Req(req)) {
            Ok(()) => {
                let res = reply_rx.recv();
                return_tls_reply_pair((reply_tx, reply_rx));
                match res {
                    Ok(ReplyPayload::Ok(out)) => out,
                    Ok(ReplyPayload::Returned(returned_in)) => {
                        self.run_cpu_fallback(shape_n, returned_in, None)
                    }
                    Ok(ReplyPayload::ServerPanicked) | Err(_) => {
                        panic!("BatchedInferServer dropped reply channel before sending output")
                    }
                }
            }
            Err(TrySendError::Full(ServerMsg::Req(mut req))) => {
                let input = req.input.take().unwrap();
                if let Some(reply) = req.reply.take() {
                    reply.cancel();
                }
                return_tls_reply_pair((reply_tx, reply_rx));
                self.run_cpu_fallback(shape_n, input, Some(bucket_n))
            }
            Err(TrySendError::Disconnected(ServerMsg::Req(mut req))) => {
                let input = req.input.take().unwrap();
                if let Some(reply) = req.reply.take() {
                    reply.cancel();
                }
                return_tls_reply_pair((reply_tx, reply_rx));
                self.run_cpu_fallback(shape_n, input, None)
            }
            Err(TrySendError::Full(ServerMsg::Shutdown))
            | Err(TrySendError::Disconnected(ServerMsg::Shutdown)) => unreachable!(),
        }
    }

    fn run_cpu_fallback(&self, shape_n: usize, input: In, overflow_bucket_n: Option<usize>) -> Out {
        self.shared
            .metrics
            .overflow_cpu_count
            .0
            .fetch_add(1, Ordering::Relaxed);
        let t0 = Instant::now();
        let out = (self.shared.cpu_fallback)(shape_n, input);
        if let Some(ref lb_arc) = self.shared.load_balancer
            && let Ok(mut lb) = lb_arc.lock()
        {
            let us = t0.elapsed().as_secs_f32() * 1e6;
            let key = DispatchKey::new(self.shared.op_kind, 1, shape_n, 0);
            lb.record_cpu_us(key, us);
            if let Some(bucket_n) = overflow_bucket_n {
                for &b in &self.shared.batch_sizes {
                    let bkey = DispatchKey::new(self.shared.op_kind, b, bucket_n, 0);
                    lb.record_gpu_fallback(bkey);
                }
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
    replies: Vec<ReplyToken<In, Out>>,
    first_at: Option<Instant>,
}

/// Single-owner fixed-shape batched inference server.
pub struct BatchedInferServer<In: Send + 'static, Out: Send + 'static> {
    shared: Arc<SharedState<In, Out>>,
    tx: Option<SyncSender<ServerMsg<In, Out>>>,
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
        warmup: StartupWarmup<In>,
        eval_batch: E,
        cpu_fallback: C,
        load_balancer: Option<Arc<Mutex<LoadBalancer>>>,
    ) -> Self
    where
        E: FnMut(usize, &[In], &mut Vec<Out>) + Send + 'static,
        C: Fn(usize, In) -> Out + Send + Sync + 'static,
    {
        let fixed_batch = cfg.fixed_batch.max(1);
        Self::start_multi_batch_with_load_balancer(
            cfg,
            &[fixed_batch],
            warmup,
            eval_batch,
            cpu_fallback,
            load_balancer,
        )
    }

    /// Opt-in multi-batch constructor supporting multiple sorted fixed batch tiers (e.g.
    /// `&[8, 32, 128, 256]`) sharing one max-capacity buffer per `N` bucket. Warms every `(B, N)`
    /// pair before accepting work, flushes only on max capacity, oldest deadline, or shutdown, and
    /// dispatches the smallest tier `B >= valid`.
    pub fn start_multi_batch<E, C>(
        cfg: InferServerConfig,
        batch_sizes: &[usize],
        warmup: StartupWarmup<In>,
        eval_batch: E,
        cpu_fallback: C,
    ) -> Self
    where
        E: FnMut(usize, &[In], &mut Vec<Out>) + Send + 'static,
        C: Fn(usize, In) -> Out + Send + Sync + 'static,
    {
        Self::start_multi_batch_with_load_balancer(
            cfg,
            batch_sizes,
            warmup,
            eval_batch,
            cpu_fallback,
            None,
        )
    }

    /// Same as `start_multi_batch`, additionally recording per-tier GPU batch timings (keyed by
    /// actual dispatched `B`) and CPU overflow fallbacks into a shared `LoadBalancer`.
    pub fn start_multi_batch_with_load_balancer<E, C>(
        cfg: InferServerConfig,
        batch_sizes: &[usize],
        mut warmup: StartupWarmup<In>,
        mut eval_batch: E,
        cpu_fallback: C,
        load_balancer: Option<Arc<Mutex<LoadBalancer>>>,
    ) -> Self
    where
        E: FnMut(usize, &[In], &mut Vec<Out>) + Send + 'static,
        C: Fn(usize, In) -> Out + Send + Sync + 'static,
    {
        let mut batch_sizes: Vec<usize> = batch_sizes.iter().copied().filter(|&b| b > 0).collect();
        batch_sizes.sort_unstable();
        batch_sizes.dedup();
        assert!(
            !batch_sizes.is_empty(),
            "batch_sizes must contain at least one positive batch size"
        );
        let max_batch = *batch_sizes.last().unwrap();

        let mut buckets = cfg.buckets.clone();
        buckets.sort_unstable();
        buckets.dedup();
        assert!(!buckets.is_empty(), "InferServerConfig::buckets must not be empty");

        let queue_cap = cfg.queue_capacity.max(1);
        let max_wait = Duration::from_micros(cfg.max_wait_us.max(1));
        let run_warmup = cfg.run_warmup;
        let op_kind = cfg.op_kind;

        let (tx, rx) = mpsc::sync_channel::<ServerMsg<In, Out>>(queue_cap);
        let metrics = Arc::new(SharedMetrics::new());
        let shared = Arc::new(SharedState {
            buckets: buckets.clone(),
            batch_sizes: batch_sizes.clone(),
            op_kind,
            closed: CachePadded(AtomicBool::new(false)),
            cpu_fallback: Arc::new(cpu_fallback),
            metrics: Arc::clone(&metrics),
            load_balancer: load_balancer.clone(),
        });

        let (ready_tx, ready_rx) = mpsc::sync_channel::<()>(1);

        let worker = thread::Builder::new()
            .name("cortex-infer-server".into())
            .spawn(move || {
                // Preallocate one max-capacity input buffer per N bucket + one shared output buffer.
                let mut bucket_bufs: Vec<BucketBuffer<In, Out>> = buckets
                    .iter()
                    .map(|&bn| {
                        let dummy = (warmup.make_dummy)(bn);
                        let inputs = vec![dummy.clone(); max_batch];
                        BucketBuffer {
                            bucket_n: bn,
                            dummy,
                            inputs,
                            replies: Vec::with_capacity(max_batch),
                            first_at: None,
                        }
                    })
                    .collect();
                let mut output_buf: Vec<Out> = Vec::with_capacity(max_batch);

                // StartupWarmup: run 1 dummy batch per (B, bucket_n) pair BEFORE accepting work.
                if run_warmup {
                    for &bs in &batch_sizes {
                        for b in &bucket_bufs {
                            output_buf.clear();
                            eval_batch(b.bucket_n, &b.inputs[..bs], &mut output_buf);
                            assert_eq!(
                                output_buf.len(),
                                bs,
                                "eval_batch must produce exactly {bs} outputs during warmup"
                            );
                            output_buf.clear();
                            metrics.server.0.warmup_batches.fetch_add(1, Ordering::Relaxed);
                            if let Some(ref mut cb) = warmup.on_bucket_warmed {
                                cb(bs, b.bucket_n);
                            }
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
                    let dispatch_b = batch_sizes
                        .iter()
                        .copied()
                        .find(|&bs| bs >= valid)
                        .unwrap_or(max_batch);
                    for slot in &mut b.inputs[valid..dispatch_b] {
                        slot.clone_from(&b.dummy);
                    }
                    let t0 = Instant::now();
                    let queue_us = b
                        .first_at
                        .map(|t| t0.saturating_duration_since(t).as_secs_f32() * 1e6)
                        .unwrap_or(0.0);

                    output_buf.clear();
                    eval_batch(b.bucket_n, &b.inputs[..dispatch_b], output_buf);
                    assert_eq!(
                        output_buf.len(),
                        dispatch_b,
                        "eval_batch must produce exactly {dispatch_b} outputs"
                    );
                    let elapsed_ns = t0.elapsed().as_nanos() as u64;

                    for (reply_tok, out) in b.replies.drain(..).zip(output_buf.drain(..valid)) {
                        reply_tok.send_ok(out);
                    }
                    output_buf.clear();
                    b.first_at = None;

                    metrics.server.0.batches_run.fetch_add(1, Ordering::Relaxed);
                    metrics
                        .server
                        .0
                        .total_items
                        .fetch_add(valid as u64, Ordering::Relaxed);
                    metrics
                        .server
                        .0
                        .total_dispatched_slots
                        .fetch_add(dispatch_b as u64, Ordering::Relaxed);
                    metrics
                        .server
                        .0
                        .total_batch_ns
                        .fetch_add(elapsed_ns, Ordering::Relaxed);

                    if let Some(ref lb_arc) = load_balancer
                        && let Ok(mut lb) = lb_arc.lock()
                    {
                        let key = DispatchKey::new(op_kind, dispatch_b, b.bucket_n, 0);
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

                let enqueue = |mut req: InferRequest<In, Out>,
                               bucket_bufs: &mut [BucketBuffer<In, Out>],
                               eval_batch: &mut E,
                               output_buf: &mut Vec<Out>|
                 -> bool {
                    let b = &mut bucket_bufs[req.bucket_idx];
                    let pos = b.replies.len();
                    b.inputs[pos] = req.input.take().unwrap();
                    b.replies.push(req.reply.take().unwrap());
                    if b.first_at.is_none() {
                        b.first_at = Some(Instant::now());
                    }
                    if b.replies.len() == max_batch {
                        flush(b, eval_batch, output_buf);
                        true
                    } else {
                        false
                    }
                };

                let flush_expired = |now: Instant,
                                     bucket_bufs: &mut [BucketBuffer<In, Out>],
                                     eval_batch: &mut E,
                                     output_buf: &mut Vec<Out>| {
                    for b in bucket_bufs {
                        if let Some(first) = b.first_at
                            && now >= first + max_wait
                        {
                            flush(b, eval_batch, output_buf);
                        }
                    }
                };

                let drain_quota = max_batch.clamp(1, 64);

                'server: loop {
                    // Fast path: drain up to `drain_quota` queued requests without blocking,
                    // stopping immediately on a full-batch flush so expired cold sibling buckets
                    // cannot starve under continuous hot-bucket traffic.
                    let mut drained = 0usize;
                    let mut flushed_full = false;
                    while drained < drain_quota {
                        match rx.try_recv() {
                            Ok(ServerMsg::Req(req)) => {
                                drained += 1;
                                if enqueue(req, &mut bucket_bufs, &mut eval_batch, &mut output_buf)
                                {
                                    flushed_full = true;
                                    break;
                                }
                            }
                            Ok(ServerMsg::Shutdown) => break 'server,
                            Err(TryRecvError::Empty) => break,
                            Err(TryRecvError::Disconnected) => break 'server,
                        }
                    }

                    // Find earliest deadline across all non-empty buckets.
                    let earliest = bucket_bufs
                        .iter()
                        .filter_map(|b| b.first_at)
                        .min()
                        .map(|t| t + max_wait);

                    // If we hit the drain quota or just flushed a full batch, check and flush any
                    // expired buckets without sleeping, then resume draining immediately.
                    if flushed_full || drained == drain_quota {
                        if let Some(deadline) = earliest {
                            let now = Instant::now();
                            if now >= deadline {
                                flush_expired(
                                    now,
                                    &mut bucket_bufs,
                                    &mut eval_batch,
                                    &mut output_buf,
                                );
                            }
                        }
                        continue;
                    }

                    match earliest {
                        None => match rx.recv() {
                            Ok(ServerMsg::Req(req)) => {
                                let _ =
                                    enqueue(req, &mut bucket_bufs, &mut eval_batch, &mut output_buf);
                            }
                            Ok(ServerMsg::Shutdown) | Err(_) => break 'server,
                        },
                        Some(deadline) => {
                            let now = Instant::now();
                            if now >= deadline {
                                flush_expired(
                                    now,
                                    &mut bucket_bufs,
                                    &mut eval_batch,
                                    &mut output_buf,
                                );
                                continue;
                            }
                            match rx.recv_timeout(deadline - now) {
                                Ok(ServerMsg::Req(req)) => {
                                    if enqueue(
                                        req,
                                        &mut bucket_bufs,
                                        &mut eval_batch,
                                        &mut output_buf,
                                    ) && let Some(next_deadline) = bucket_bufs
                                        .iter()
                                        .filter_map(|b| b.first_at)
                                        .min()
                                        .map(|t| t + max_wait)
                                    {
                                        let now = Instant::now();
                                        if now >= next_deadline {
                                            flush_expired(
                                                now,
                                                &mut bucket_bufs,
                                                &mut eval_batch,
                                                &mut output_buf,
                                            );
                                        }
                                    }
                                }
                                Ok(ServerMsg::Shutdown) | Err(RecvTimeoutError::Disconnected) => {
                                    break 'server
                                }
                                Err(RecvTimeoutError::Timeout) => {
                                    let now = Instant::now();
                                    flush_expired(
                                        now,
                                        &mut bucket_bufs,
                                        &mut eval_batch,
                                        &mut output_buf,
                                    );
                                }
                            }
                        }
                    }
                }

                // Drain any remaining queued or buffered items before exiting cleanly.
                while let Ok(msg) = rx.try_recv() {
                    if let ServerMsg::Req(req) = msg {
                        enqueue(req, &mut bucket_bufs, &mut eval_batch, &mut output_buf);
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
            tx: Some(tx),
            worker: Some(worker),
        }
    }

    /// Returns a `Clone + Send + Sync` client handle for worker threads.
    pub fn client(&self) -> InferClient<In, Out> {
        InferClient {
            shared: Arc::clone(&self.shared),
            tx: self
                .tx
                .as_ref()
                .expect("BatchedInferServer::client called after shutdown")
                .clone(),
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
        self.shared.closed.0.store(true, Ordering::Release);
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(ServerMsg::Shutdown);
        }
        if let Some(handle) = self.worker.take() {
            handle.join().expect("cortex-infer-server thread panicked");
        }
    }
}

impl<In: Send + 'static, Out: Send + 'static> Drop for BatchedInferServer<In, Out> {
    fn drop(&mut self) {
        self.shared.closed.0.store(true, Ordering::Release);
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(ServerMsg::Shutdown);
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
        use std::sync::Barrier;

        let cpu_calls = Arc::new(AtomicUsize::new(0));
        let cpu_calls_c = Arc::clone(&cpu_calls);
        let lb = Arc::new(Mutex::new(LoadBalancer::new(32, 64, 8, 128, 16, 256)));

        let cfg = InferServerConfig {
            fixed_batch: 2,
            buckets: vec![32],
            queue_capacity: 1, // tiny bounded channel to force deterministic overflow
            max_wait_us: 1_000,
            run_warmup: false,
            op_kind: OpKind::EvalValue,
        };

        let server = BatchedInferServer::start_with_load_balancer(
            cfg,
            StartupWarmup::new(|_| 0i32),
            |_bucket_n, batch_in: &[i32], batch_out: &mut Vec<i32>| {
                // Slow GPU batch so concurrent callers hit queue_capacity=1 and fall back to CPU.
                thread::sleep(Duration::from_millis(40));
                for &x in batch_in {
                    batch_out.push(x + 1);
                }
            },
            move |_shape_n, x| {
                cpu_calls_c.fetch_add(1, Ordering::Relaxed);
                x + 1
            },
            Some(Arc::clone(&lb)),
        );

        let client = server.client();
        let barrier = Arc::new(Barrier::new(12));
        let handles: Vec<_> = (0..12i32)
            .map(|i| {
                let c = client.clone();
                let bar = Arc::clone(&barrier);
                thread::spawn(move || {
                    bar.wait();
                    (i, c.infer(16, i))
                })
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
        // Overflow cooldown must key by padded bucket_n (32), matching GPU timing DispatchKey.
        {
            let lb_guard = lb.lock().unwrap();
            let gpu_key = DispatchKey::new(OpKind::EvalValue, 2, 32, 0);
            assert!(
                lb_guard
                    .bucket_stats(gpu_key)
                    .is_some_and(|s| s.cooldown_remaining > 0),
                "expected overflow cooldown on padded bucket DispatchKey(B=2, N=32)"
            );
            assert!(
                lb_guard
                    .bucket_stats(DispatchKey::new(OpKind::EvalValue, 2, 16, 0))
                    .is_none(),
                "overflow cooldown must not use unpadded shape_n=16"
            );
        }

        // Calling a client handle AFTER shutdown cleanly falls back to CPU instead of panicking.
        let post = client.infer(16, 41);
        assert_eq!(post, 42);
    }

    #[test]
    fn multi_batch_tiers_warmup_deadlines_routing_and_fill() {
        use std::sync::Barrier;

        let warmup_log = Arc::new(Mutex::new(Vec::<(usize, usize)>::new()));
        let warmup_log_c = Arc::clone(&warmup_log);
        let seen_batches = Arc::new(Mutex::new(Vec::<(usize, usize, usize)>::new()));
        let seen_batches_c = Arc::clone(&seen_batches);
        let lb = Arc::new(Mutex::new(LoadBalancer::new(32, 64, 8, 128, 16, 256)));

        let cfg = InferServerConfig {
            fixed_batch: 999, // ignored by start_multi_batch_with_load_balancer
            buckets: vec![64, 32],
            queue_capacity: 512,
            max_wait_us: 120_000, // comfortable 120 ms window against Windows 15.6 ms timer / CPU load
            run_warmup: true,
            op_kind: OpKind::EvalValueAndPrior,
        };

        let warmup = StartupWarmup::new(|bucket_n| (usize::MAX, bucket_n as i64))
            .with_on_warmed(move |b, n| warmup_log_c.lock().unwrap().push((b, n)));

        let server = BatchedInferServer::start_multi_batch_with_load_balancer(
            cfg,
            &[256, 8, 128, 32, 32, 0], // unsorted + dup + 0 -> [8, 32, 128, 256]
            warmup,
            move |bucket_n, batch_in: &[(usize, i64)], batch_out: &mut Vec<(usize, usize, usize, i64)>| {
                let valid = batch_in.iter().take_while(|&&(id, _)| id != usize::MAX).count();
                // Every padded slot [valid..B] must be freshly dummy-filled.
                for &(id, val) in &batch_in[valid..] {
                    assert_eq!(id, usize::MAX, "padded slot must hold dummy sentinel");
                    assert_eq!(val, bucket_n as i64, "padded slot must hold bucket dummy value");
                }
                seen_batches_c
                    .lock()
                    .unwrap()
                    .push((bucket_n, batch_in.len(), valid));
                for &(id, val) in batch_in {
                    batch_out.push((id, bucket_n, batch_in.len(), val * 5 + 3));
                }
            },
            |shape_n, (id, val)| (id, shape_n + 10_000, 1, val * 5 + 3),
            Some(Arc::clone(&lb)),
        );

        // Warmup ran for every (B, N) pair BEFORE ready, and is excluded from runtime metrics.
        let mut expected_warmups = Vec::new();
        for b in [8usize, 32, 128, 256] {
            for n in [32usize, 64] {
                expected_warmups.push((b, n));
            }
        }
        assert_eq!(*warmup_log.lock().unwrap(), expected_warmups);
        assert_eq!(server.stats().warmup_batches, 8);
        assert_eq!(server.stats().batches_run, 0);
        assert_eq!(server.stats().avg_fill, 0.0);

        let client = server.client();

        // Sends `count` requests simultaneously via a barrier so they land in one batch.
        let send_wave = |count: usize, shape_n: usize, expected_bucket: usize, expected_b: usize, base_id: usize| {
            let barrier = Barrier::new(count);
            let outs: Vec<(usize, usize, usize, i64)> = thread::scope(|s| {
                let mut handles = Vec::with_capacity(count);
                for k in 0..count {
                    let c = client.clone();
                    let bar = &barrier;
                    handles.push(s.spawn(move || {
                        let id = base_id + k;
                        bar.wait();
                        c.infer(shape_n, (id, id as i64))
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for (k, (got_id, got_bucket, got_b, got_val)) in outs.into_iter().enumerate() {
                let id = base_id + k;
                assert_eq!(got_id, id, "FIFO routing mismatch");
                assert_eq!(got_bucket, expected_bucket);
                assert_eq!(got_b, expected_b, "count={count} should dispatch B={expected_b}");
                assert_eq!(got_val, (id as i64) * 5 + 3);
            }
        };

        // 1. valid = 1 -> B = 8 (bucket 32)
        send_wave(1, 20, 32, 8, 1000);
        // 2. valid = 8 -> B = 8 (bucket 64)
        send_wave(8, 50, 64, 8, 2000);

        // 3. valid = 9 -> B = 32 (bucket 32): send 8 first, pause 20ms (<< 120ms max_wait), then
        //    send 1 more. Proves reaching 8 does NOT flush early before deadline/max_batch.
        let bar9 = Barrier::new(9);
        let early_outs: Vec<(usize, usize, usize, i64)> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(9);
            for k in 0..8usize {
                let c = client.clone();
                let bar = &bar9;
                handles.push(s.spawn(move || {
                    let id = 3000 + k;
                    bar.wait();
                    c.infer(24, (id, id as i64))
                }));
            }
            let c9 = client.clone();
            let bar = &bar9;
            handles.push(s.spawn(move || {
                bar.wait();
                thread::sleep(Duration::from_millis(20));
                c9.infer(24, (3008, 3008))
            }));
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (k, (got_id, got_bucket, got_b, got_val)) in early_outs.into_iter().enumerate() {
            let id = 3000 + k;
            assert_eq!(got_id, id);
            assert_eq!(got_bucket, 32);
            assert_eq!(got_b, 32, "8 + delayed 1 within deadline must coalesce to B=32");
            assert_eq!(got_val, (id as i64) * 5 + 3);
        }

        // 4..8. valid = 32, 33, 128, 129, 256 across mixed N=32 and N=64 buckets.
        send_wave(32, 32, 32, 32, 4000);
        send_wave(33, 48, 64, 128, 5000);
        send_wave(128, 16, 32, 128, 6000);
        send_wave(129, 64, 64, 256, 7000);

        // valid = 256 hits max_batch and flushes immediately without waiting for max_wait_us.
        let t_full = Instant::now();
        send_wave(256, 28, 32, 256, 8000);
        let full_elapsed_ms = t_full.elapsed().as_secs_f64() * 1e3;

        let stats = server.shutdown();
        let total_items = 1 + 8 + 9 + 32 + 33 + 128 + 129 + 256;
        let total_slots = 8 + 8 + 32 + 32 + 128 + 128 + 256 + 256;
        let expected_fill = total_items as f64 / total_slots as f64;
        assert_eq!(stats.warmup_batches, 8);
        assert_eq!(stats.batches_run, 8);
        assert_eq!(stats.total_items, total_items as u64);
        assert_eq!(stats.overflow_cpu_count, 0);
        assert!(
            (stats.avg_fill - expected_fill).abs() < 1e-9,
            "avg_fill={} expected={expected_fill}",
            stats.avg_fill
        );

        // Verify LoadBalancer recorded DispatchKeys with actual dispatched B per (B, N).
        let lb_guard = lb.lock().unwrap();
        for (b, n) in [(8, 32), (8, 64), (32, 32), (128, 64), (128, 32), (256, 64), (256, 32)] {
            assert!(
                lb_guard
                    .bucket_stats(DispatchKey::new(OpKind::EvalValueAndPrior, b, n, 0))
                    .is_some_and(|s| s.gpu_samples >= 1),
                "missing LoadBalancer GPU sample for dispatched B={b}, N={n}"
            );
        }

        // Verify runtime batches (after 8 warmups) matched expected (bucket_n, B, valid).
        let log = seen_batches.lock().unwrap();
        assert_eq!(log.len(), 8 + 8);
        assert_eq!(
            &log[8..],
            &[
                (32, 8, 1),
                (64, 8, 8),
                (32, 32, 9),
                (32, 32, 32),
                (64, 128, 33),
                (32, 128, 128),
                (64, 256, 129),
                (32, 256, 256),
            ]
        );
        eprintln!(
            "[InferServer multi-batch] fill={:.1}% (vs fixed-256 {:.1}%) | full-256 wave={full_elapsed_ms:.2} ms | avg_batch={:.1} us",
            stats.avg_fill * 100.0,
            (total_items as f64 / (8.0 * 256.0)) * 100.0,
            stats.avg_batch_us,
        );
    }

    #[test]
    fn multi_batch_overflow_oversized_and_shutdown_drain() {
        let cpu_calls = Arc::new(AtomicUsize::new(0));
        let cpu_calls_c = Arc::clone(&cpu_calls);
        let seen = Arc::new(Mutex::new(Vec::<(usize, usize)>::new()));
        let seen_c = Arc::clone(&seen);

        // 1. Shutdown drain with long max_wait_us must flush buffered items immediately on shutdown
        //    using smallest tier B >= valid without waiting for the 10s deadline.
        let cfg = InferServerConfig {
            fixed_batch: 64,
            buckets: vec![32, 64],
            queue_capacity: 64,
            max_wait_us: 10_000_000, // 10 seconds
            run_warmup: false,
            op_kind: OpKind::EvalValue,
        };
        let server = BatchedInferServer::start_multi_batch(
            cfg,
            &[8, 32, 64],
            StartupWarmup::new(|_| -1i32),
            move |bucket_n, batch_in: &[i32], batch_out: &mut Vec<i32>| {
                seen_c.lock().unwrap().push((bucket_n, batch_in.len()));
                for &x in batch_in {
                    batch_out.push(x * 2);
                }
            },
            move |_shape_n, x| {
                cpu_calls_c.fetch_add(1, Ordering::Relaxed);
                x * 2 + 1
            },
        );
        let client = server.client();

        // Oversized request (>64) immediately takes CPU fallback.
        assert_eq!(client.infer(96, 7), 15);
        assert_eq!(cpu_calls.load(Ordering::Relaxed), 1);

        // Submit 5 items to bucket 32 and 10 items to bucket 64; neither hits max_batch=64.
        use std::sync::Barrier;
        let ready = Arc::new(Barrier::new(16));
        let mut handles = Vec::with_capacity(15);
        for i in 0..5i32 {
            let c = client.clone();
            let bar = Arc::clone(&ready);
            handles.push(thread::spawn(move || {
                bar.wait();
                (i, c.infer(20, i))
            }));
        }
        for i in 5..15i32 {
            let c = client.clone();
            let bar = Arc::clone(&ready);
            handles.push(thread::spawn(move || {
                bar.wait();
                (i, c.infer(50, i))
            }));
        }
        // Release all 15 threads simultaneously, then give them ample margin to enqueue before
        // shutdown drain (max_wait_us is 10s, so 80ms will never trigger a deadline flush).
        ready.wait();
        thread::sleep(Duration::from_millis(80));
        let t0 = Instant::now();
        let stats = server.shutdown();
        assert!(
            t0.elapsed() < Duration::from_secs(3),
            "shutdown drain must not wait for 10s deadline"
        );

        for h in handles {
            let (i, out) = h.join().unwrap();
            assert_eq!(out, i * 2);
        }
        assert_eq!(stats.total_items, 15);
        assert_eq!(stats.overflow_cpu_count, 1);
        let mut log = seen.lock().unwrap().clone();
        log.sort_unstable();
        assert_eq!(log, vec![(32, 8), (64, 32)]);
        assert!((stats.avg_fill - (15.0 / 40.0)).abs() < 1e-9);

        // Post-shutdown client cleanly falls back to CPU.
        assert_eq!(client.infer(16, 10), 21);

        // 2. Bounded queue saturation falls back to CPU in multi-batch mode and sets cooldown on
        //    every tier's padded bucket DispatchKey.
        let ov_cpu = Arc::new(AtomicUsize::new(0));
        let ov_cpu_c = Arc::clone(&ov_cpu);
        let ov_lb = Arc::new(Mutex::new(LoadBalancer::new(32, 64, 8, 128, 16, 256)));
        let ov_server = BatchedInferServer::start_multi_batch_with_load_balancer(
            InferServerConfig {
                fixed_batch: 8,
                buckets: vec![32],
                queue_capacity: 1,
                max_wait_us: 1_000,
                run_warmup: false,
                op_kind: OpKind::EvalValue,
            },
            &[2, 8],
            StartupWarmup::new(|_| 0i32),
            |_bn, batch_in: &[i32], batch_out: &mut Vec<i32>| {
                thread::sleep(Duration::from_millis(40));
                for &x in batch_in {
                    batch_out.push(x + 1);
                }
            },
            move |_sn, x| {
                ov_cpu_c.fetch_add(1, Ordering::Relaxed);
                x + 1
            },
            Some(Arc::clone(&ov_lb)),
        );
        let ov_client = ov_server.client();
        let ov_bar = Arc::new(Barrier::new(12));
        let ov_handles: Vec<_> = (0..12i32)
            .map(|i| {
                let c = ov_client.clone();
                let bar = Arc::clone(&ov_bar);
                thread::spawn(move || {
                    bar.wait();
                    (i, c.infer(16, i))
                })
            })
            .collect();
        for h in ov_handles {
            let (i, out) = h.join().unwrap();
            assert_eq!(out, i + 1);
        }
        let ov_stats = ov_server.shutdown();
        assert!(ov_stats.overflow_cpu_count > 0 && ov_cpu.load(Ordering::Relaxed) > 0);
        assert_eq!(ov_stats.total_items + ov_stats.overflow_cpu_count, 12);
        let ov_lb_g = ov_lb.lock().unwrap();
        for tier_b in [2usize, 8] {
            assert!(
                ov_lb_g
                    .bucket_stats(DispatchKey::new(OpKind::EvalValue, tier_b, 32, 0))
                    .is_some_and(|s| s.cooldown_remaining > 0),
                "expected overflow cooldown on multi-batch tier B={tier_b}, bucket N=32"
            );
        }
    }

    #[test]
    fn cold_bucket_not_starved_under_sustained_hot_bucket_traffic() {
        use std::sync::Barrier;

        let hot_batches = Arc::new(AtomicUsize::new(0));
        let hot_batches_c = Arc::clone(&hot_batches);
        let cold_batches = Arc::new(AtomicUsize::new(0));
        let cold_batches_c = Arc::clone(&cold_batches);
        let cpu_fallbacks = Arc::new(AtomicUsize::new(0));
        let cpu_fallbacks_c = Arc::clone(&cpu_fallbacks);

        let cfg = InferServerConfig {
            fixed_batch: 4,
            buckets: vec![32, 64],
            queue_capacity: 256,
            max_wait_us: 10_000, // 10 ms deadline
            run_warmup: false,
            op_kind: OpKind::EvalValue,
        };

        let server = BatchedInferServer::start(
            cfg,
            StartupWarmup::new(|_| 0u64),
            move |bucket_n, batch_in: &[u64], batch_out: &mut Vec<u64>| {
                if bucket_n == 32 {
                    hot_batches_c.fetch_add(1, Ordering::Relaxed);
                } else {
                    cold_batches_c.fetch_add(1, Ordering::Relaxed);
                }
                // Deterministic ~500 us batch execution so hot workers continuously keep `rx` non-empty.
                let t = Instant::now();
                while t.elapsed() < Duration::from_micros(500) {
                    std::hint::spin_loop();
                }
                for &x in batch_in {
                    batch_out.push(x.wrapping_mul(5).wrapping_add(11));
                }
            },
            move |_sn, x| {
                cpu_fallbacks_c.fetch_add(1, Ordering::Relaxed);
                x.wrapping_mul(5).wrapping_add(11)
            },
        );

        let client = server.client();
        let stop = Arc::new(AtomicBool::new(false));
        let hot_workers = 8usize;
        let ready = Arc::new(Barrier::new(hot_workers + 1));

        let mut hot_handles = Vec::with_capacity(hot_workers);
        for w in 0..hot_workers {
            let c = client.clone();
            let s = Arc::clone(&stop);
            let bar = Arc::clone(&ready);
            hot_handles.push(thread::spawn(move || {
                bar.wait();
                let mut k = 0u64;
                while !s.load(Ordering::Relaxed) {
                    let x = ((w as u64) << 32) | k;
                    let y = c.infer(16, x);
                    assert_eq!(y, x.wrapping_mul(5).wrapping_add(11));
                    k += 1;
                }
                k
            }));
        }

        // Release sustained hot traffic and wait until multiple full hot batches have run.
        ready.wait();
        let spin_start = Instant::now();
        while hot_batches.load(Ordering::Relaxed) < 4 {
            assert!(
                spin_start.elapsed() < Duration::from_secs(2),
                "hot workers did not ramp up"
            );
            thread::yield_now();
        }

        // Issue 8 cold-bucket probes while hot traffic continuously saturates bucket 32.
        // Without the bounded-drain / post-flush deadline check, these probes starve indefinitely!
        let mut max_cold_ms = 0.0f64;
        for p in 0..8u64 {
            let before_hot = hot_batches.load(Ordering::Relaxed);
            let t0 = Instant::now();
            let x = 0xDEAD_0000u64 | p;
            let got = client.infer(48, x);
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            max_cold_ms = max_cold_ms.max(ms);
            assert_eq!(got, x.wrapping_mul(5).wrapping_add(11));
            assert!(
                ms < 500.0,
                "cold bucket probe {p} starved under sustained hot traffic ({ms:.1} ms >= 500 ms)"
            );
            assert!(
                hot_batches.load(Ordering::Relaxed) >= before_hot,
                "hot traffic should remain active during cold probe"
            );
        }

        // Stop hot traffic and verify clean shutdown drain with zero lost requests.
        stop.store(true, Ordering::Relaxed);
        let mut total_hot_reqs = 0u64;
        for h in hot_handles {
            total_hot_reqs += h.join().unwrap();
        }
        let stats = server.shutdown();
        assert!(
            cold_batches.load(Ordering::Relaxed) >= 8,
            "cold probes must be served via GPU batches (got {})",
            cold_batches.load(Ordering::Relaxed)
        );
        assert_eq!(
            cpu_fallbacks.load(Ordering::Relaxed),
            0,
            "queue_capacity=256 with 9 threads should not overflow"
        );
        assert_eq!(stats.total_items, total_hot_reqs + 8);
        assert_eq!(stats.overflow_cpu_count, 0);
        assert!(hot_batches.load(Ordering::Relaxed) >= 20);
        eprintln!(
            "[fairness_test] max_cold={max_cold_ms:.2} ms | hot_batches={} cold_batches={} total_items={}",
            hot_batches.load(Ordering::Relaxed),
            cold_batches.load(Ordering::Relaxed),
            stats.total_items,
        );
    }

    #[test]
    fn cold_bucket_not_starved_when_hot_bucket_never_fills_drain_quota() {
        // Exercises the `drain_quota` path specifically: `max_batch=256` is larger than
        // `drain_quota=64`, so continuous hot traffic does NOT hit full-batch flush on every turn,
        // yet the cold bucket deadline MUST still fire on time!
        let cold_batches = Arc::new(AtomicUsize::new(0));
        let cold_batches_c = Arc::clone(&cold_batches);

        let cfg = InferServerConfig {
            fixed_batch: 256,
            buckets: vec![32, 64],
            queue_capacity: 512,
            max_wait_us: 15_000, // 15 ms deadline
            run_warmup: false,
            op_kind: OpKind::EvalValue,
        };
        let server = BatchedInferServer::start(
            cfg,
            StartupWarmup::new(|_| 0u64),
            move |bucket_n, batch_in: &[u64], batch_out: &mut Vec<u64>| {
                if bucket_n == 64 {
                    cold_batches_c.fetch_add(1, Ordering::Relaxed);
                }
                for &x in batch_in {
                    batch_out.push(x + 1);
                }
            },
            |_sn, x| x + 1,
        );

        let client = server.client();
        let stop = Arc::new(AtomicBool::new(false));
        let mut hot_handles = Vec::new();
        for w in 0..4usize {
            let c = client.clone();
            let s = Arc::clone(&stop);
            hot_handles.push(thread::spawn(move || {
                let mut k = 0u64;
                while !s.load(Ordering::Relaxed) {
                    let x = ((w as u64) << 32) | k;
                    assert_eq!(c.infer(16, x), x + 1);
                    k += 1;
                }
                k
            }));
        }

        let t0 = Instant::now();
        assert_eq!(client.infer(48, 777), 778);
        let cold_ms = t0.elapsed().as_secs_f64() * 1e3;
        assert!(
            cold_ms < 500.0,
            "cold bucket starved with large max_batch=256 ({cold_ms:.1} ms)"
        );

        stop.store(true, Ordering::Relaxed);
        let total_hot: u64 = hot_handles.into_iter().map(|h| h.join().unwrap()).sum();
        let stats = server.shutdown();
        assert_eq!(cold_batches.load(Ordering::Relaxed), 1);
        assert_eq!(stats.total_items, total_hot + 1);
        assert_eq!(stats.overflow_cpu_count, 0);
    }

    #[test]
    #[ignore]
    fn infer_server_multi_worker_throughput_bench() {
        use std::sync::Barrier;

        for &n_workers in &[4usize, 8, 16] {
            let iters_per_worker = 4_000usize;
            let cfg = InferServerConfig {
                fixed_batch: n_workers.min(16),
                buckets: vec![32],
                queue_capacity: 1024,
                max_wait_us: 200,
                run_warmup: false,
                op_kind: OpKind::EvalValue,
            };
            let server = BatchedInferServer::start(
                cfg,
                StartupWarmup::new(|_| 0u64),
                |_bn, batch_in: &[u64], batch_out: &mut Vec<u64>| {
                    for &x in batch_in {
                        batch_out.push(x.wrapping_mul(3).wrapping_add(1));
                    }
                },
                |_sn, x| x.wrapping_mul(3).wrapping_add(1),
            );
            let client = server.client();

            // Warmup all worker threads.
            let bar = Arc::new(Barrier::new(n_workers));
            let t0 = Instant::now();
            let mut sum = 0u64;
            thread::scope(|s| {
                let mut handles = Vec::with_capacity(n_workers);
                for w in 0..n_workers {
                    let c = client.clone();
                    let b = Arc::clone(&bar);
                    handles.push(s.spawn(move || {
                        // Warmup TLS / channels
                        let mut acc = 0u64;
                        for k in 0..64u64 {
                            acc = acc.wrapping_add(c.infer(16, k));
                        }
                        b.wait();
                        for k in 0..iters_per_worker {
                            let x = ((w as u64) << 32) | (k as u64);
                            acc = acc.wrapping_add(c.infer(16, x));
                        }
                        acc
                    }));
                }
                for h in handles {
                    sum = sum.wrapping_add(h.join().unwrap());
                }
            });
            let elapsed_s = t0.elapsed().as_secs_f64();
            let total_reqs = n_workers * (iters_per_worker + 64);
            let stats = server.shutdown();
            std::hint::black_box(sum);
            eprintln!(
                "[infer_server_bench workers={n_workers:2}] {:.1} k req/s ({:.2} us/req) | batches={} fill={:.1}% overflow={}",
                (total_reqs as f64 / elapsed_s) * 1e-3,
                (elapsed_s * 1e6) / (total_reqs as f64),
                stats.batches_run,
                stats.avg_fill * 100.0,
                stats.overflow_cpu_count,
            );
        }
    }

    #[test]
    #[ignore]
    fn bench_wave39c_infer_server_mixed_fairness() {
        use std::sync::Barrier;

        let hot_workers = 12usize;
        let hot_iters = 250usize;
        let cold_workers = 2usize;
        let cold_probes = 30usize;

        let cfg = InferServerConfig {
            fixed_batch: 8,
            buckets: vec![32, 64],
            queue_capacity: 256,
            max_wait_us: 1_500, // 1.5 ms deadline
            run_warmup: false,
            op_kind: OpKind::EvalValue,
        };

        let server = BatchedInferServer::start(
            cfg,
            StartupWarmup::new(|_| 0u64),
            |_bn, batch_in: &[u64], batch_out: &mut Vec<u64>| {
                // Deterministic ~200 us simulated GPU batch so hot queue stays non-empty.
                let t = Instant::now();
                while t.elapsed() < Duration::from_micros(200) {
                    std::hint::spin_loop();
                }
                for &x in batch_in {
                    batch_out.push(x.wrapping_mul(3).wrapping_add(1));
                }
            },
            |_sn, x| x.wrapping_mul(3).wrapping_add(1),
        );
        let client = server.client();
        let bar = Arc::new(Barrier::new(hot_workers + cold_workers));
        let t0 = Instant::now();

        let cold_latencies_us: Vec<u64> = thread::scope(|s| {
            let mut hot_handles = Vec::with_capacity(hot_workers);
            for w in 0..hot_workers {
                let c = client.clone();
                let b = Arc::clone(&bar);
                hot_handles.push(s.spawn(move || {
                    b.wait();
                    let mut acc = 0u64;
                    for k in 0..hot_iters {
                        let x = ((w as u64) << 16) | (k as u64);
                        acc = acc.wrapping_add(c.infer(16, x));
                    }
                    acc
                }));
            }

            let mut cold_handles = Vec::with_capacity(cold_workers);
            for cw in 0..cold_workers {
                let c = client.clone();
                let b = Arc::clone(&bar);
                cold_handles.push(s.spawn(move || {
                    let mut lats = Vec::with_capacity(cold_probes);
                    b.wait();
                    for p in 0..cold_probes {
                        // Space probes slightly so they hit ongoing hot traffic.
                        let spin = Instant::now();
                        while spin.elapsed() < Duration::from_micros(500) {
                            std::hint::spin_loop();
                        }
                        let ts = Instant::now();
                        let x = 0x8000_0000u64 | ((cw as u64) << 16) | (p as u64);
                        let y = c.infer(48, x);
                        let us = ts.elapsed().as_micros() as u64;
                        assert_eq!(y, x.wrapping_mul(3).wrapping_add(1));
                        lats.push(us);
                    }
                    lats
                }));
            }

            for h in hot_handles {
                std::hint::black_box(h.join().unwrap());
            }
            let mut all_lats = Vec::with_capacity(cold_workers * cold_probes);
            for h in cold_handles {
                all_lats.extend(h.join().unwrap());
            }
            all_lats
        });

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
        let stats = server.shutdown();
        let mut sorted = cold_latencies_us;
        sorted.sort_unstable();
        let p50 = sorted[sorted.len() / 2];
        let p99 = sorted[(sorted.len() * 99) / 100];
        let max = *sorted.last().unwrap();
        eprintln!(
            "[infer_mixed_bench] cold_p50={p50} us cold_p99={p99} us cold_max={max} us | batches={} fill={:.1}% overflow={} total={elapsed_ms:.1} ms",
            stats.batches_run,
            stats.avg_fill * 100.0,
            stats.overflow_cpu_count,
        );
    }
}
