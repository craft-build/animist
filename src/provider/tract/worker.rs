//! One dedicated thread owns the tract runtime; async callers await replies.

use std::{
    fmt,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread,
};

use snafu::{OptionExt, ResultExt};

use super::error;
use crate::provider::Result;

/// Marks a submitted job as cancelled when the awaiting future is dropped.
///
/// The worker skips a job whose flag is set before it starts. A forward pass
/// already in progress completes and its output is discarded.
#[derive(Debug, Default)]
pub(crate) struct CancelOnDrop(Arc<AtomicBool>);

impl CancelOnDrop {
    pub(crate) fn new() -> Self {
        Self::default()
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

/// Blocking work executed on the worker thread.
type Job = Box<dyn FnOnce(&mut Engine) + Send>;

/// The tract runtime, created and used only on the worker thread: GPU
/// streams are thread-local, so the handle never crosses threads.
pub(crate) struct Engine {
    runtime_name: &'static str,
    runtime: Option<tract::Runtime>,
}

impl fmt::Debug for Engine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Engine")
            .field("runtime_name", &self.runtime_name)
            .field("runtime", &self.runtime)
            .finish()
    }
}

impl Engine {
    fn new(runtime_name: &'static str) -> Self {
        Self {
            runtime_name,
            runtime: None,
        }
    }

    // Unlike the `match` form, `if let` keeps the shared borrow alive across
    // the insert below.
    #[expect(
        clippy::single_match_else,
        reason = "the `if let` form fails to borrow-check"
    )]
    pub(super) fn runtime(&mut self) -> Result<&tract::Runtime> {
        match self.runtime {
            Some(ref runtime) => Ok(runtime),
            None => {
                let runtime =
                    tract::runtime_for_name(self.runtime_name).context(error::RuntimeSnafu {
                        name: self.runtime_name,
                    })?;
                Ok(self.runtime.insert(runtime))
            }
        }
    }
}

/// Handle to the worker thread; dropping the last handle stops the thread.
#[derive(Clone)]
pub(crate) struct Worker {
    jobs: flume::Sender<Job>,
}

impl fmt::Debug for Worker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Worker").finish_non_exhaustive()
    }
}

impl Worker {
    pub(crate) fn spawn(runtime_name: &'static str) -> Result<Self> {
        let (jobs, receiver) = flume::bounded::<Job>(1);
        thread::Builder::new()
            .name("animist-tract".into())
            .spawn(move || {
                let mut engine = Engine::new(runtime_name);
                while let Ok(job) = receiver.recv() {
                    job(&mut engine);
                }
            })
            .context(error::SpawnWorkerSnafu)?;
        Ok(Self { jobs })
    }

    /// Runs `job` on the worker thread and awaits its reply. Dropping this
    /// future cancels the job through `cancel`; closed channels mean the
    /// worker thread is gone.
    pub(crate) async fn submit<T, F>(&self, cancel: CancelOnDrop, job: F) -> Result<T>
    where
        T: Send + 'static,
        F: FnOnce(&mut Engine) -> Result<T> + Send + 'static,
    {
        let _guard = cancel;
        let cancelled = Arc::clone(&_guard.0);
        let (reply, replies) = flume::bounded(1);
        let wrapped: Job = Box::new(move |engine| {
            let outcome = if cancelled.load(Ordering::Acquire) {
                Err(error::WorkerStoppedSnafu.build().into())
            } else {
                job(engine)
            };
            let _ = reply.send(outcome);
        });
        self.jobs
            .send_async(wrapped)
            .await
            .ok()
            .context(error::WorkerStoppedSnafu)?;
        replies
            .recv_async()
            .await
            .ok()
            .context(error::WorkerStoppedSnafu)?
    }
}
