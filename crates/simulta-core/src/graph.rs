// File: simulta/crates/simulta-core/src/graph.rs
//! Task graphs (Taskflow style).
//!
//! A [`Graph`] is described once and compiled into an [`Executable`] that can be run any
//! number of times. Running a compiled graph schedules preallocated nodes directly on the
//! work-stealing deques: no boxes, no channels and no per-run allocation.
//!
//! - Static tasks run once all strong predecessors finished.
//! - Condition tasks return the index of the branch to take; their outgoing edges are weak:
//!   a branch target is scheduled immediately, regardless of its strong predecessors. That
//!   allows loops (`init -> body -> cond -> body`). As in Taskflow, a task must not be
//!   reachable through a strong edge and a branch in the same iteration.
//! - Subflow tasks build and join a nested graph at run time (this path allocates).
//! - An executable can run another one from inside a task, which composes graphs.

use std::collections::VecDeque;
use std::error::Error;
use std::fmt::{self, Write as _};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};

use crate::job::{Job, JobRef};
use crate::latch::Probe;
use crate::registry::{self, Priority, Registry, WorkerThread};
use crate::unwind::{self, Payload};

type StaticFn<'a> = Box<dyn Fn() + Send + Sync + 'a>;
type ConditionFn<'a> = Box<dyn Fn() -> usize + Send + Sync + 'a>;
type SubflowFn<'a> = Box<dyn Fn(&mut Subflow<'a>) + Send + Sync + 'a>;

enum Work<'a> {
    Static(StaticFn<'a>),
    Condition(ConditionFn<'a>),
    Subflow(SubflowFn<'a>),
}

impl Work<'_> {
    fn kind(&self) -> &'static str {
        match self {
            Work::Static(_) => "static",
            Work::Condition(_) => "condition",
            Work::Subflow(_) => "subflow",
        }
    }
}

/// Handle to a task inside one [`Graph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TaskId(usize);

struct NodeSpec<'a> {
    name: String,
    work: Work<'a>,
    /// Successors that wait for this node (static and subflow nodes).
    strong: Vec<usize>,
    /// Branch targets of a condition node, in branch-index order.
    branches: Vec<usize>,
    strong_in: usize,
    weak_in: usize,
}

/// Errors detected when compiling a graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GraphError {
    /// A cycle made only of strong edges; it could never start. Names of the tasks involved.
    Cycle(Vec<String>),
    /// No task without predecessors, so nothing can start.
    NoSource,
    /// A `TaskId` that does not belong to this graph was used.
    UnknownTask(usize),
}

impl fmt::Display for GraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GraphError::Cycle(names) => {
                write!(f, "cycle through strong dependencies: {}", names.join(", "))
            }
            GraphError::NoSource => f.write_str("graph has no task without predecessors"),
            GraphError::UnknownTask(id) => write!(f, "task id {id} does not belong to this graph"),
        }
    }
}

impl Error for GraphError {}

/// Mutable description of a task graph. Tasks may borrow data that outlives the graph (`'a`).
pub struct Graph<'a> {
    name: String,
    nodes: Vec<NodeSpec<'a>>,
    error: Option<GraphError>,
}

impl fmt::Debug for Graph<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Graph").field("name", &self.name).field("tasks", &self.nodes.len()).finish()
    }
}

impl<'a> Graph<'a> {
    pub fn new(name: &str) -> Self {
        Graph { name: name.to_owned(), nodes: Vec::new(), error: None }
    }

    fn add(&mut self, name: &str, work: Work<'a>) -> TaskId {
        self.nodes.push(NodeSpec {
            name: name.to_owned(),
            work,
            strong: Vec::new(),
            branches: Vec::new(),
            strong_in: 0,
            weak_in: 0,
        });
        TaskId(self.nodes.len() - 1)
    }

    /// Adds a task that runs once all its predecessors finished.
    pub fn task<F>(&mut self, name: &str, func: F) -> TaskId
    where
        F: Fn() + Send + Sync + 'a,
    {
        self.add(name, Work::Static(Box::new(func)))
    }

    /// Adds a condition task. It returns the index of the branch to schedule, in the order its
    /// successors were added with [`precede`](Self::precede). An out-of-range index ends the
    /// branch.
    pub fn condition<F>(&mut self, name: &str, func: F) -> TaskId
    where
        F: Fn() -> usize + Send + Sync + 'a,
    {
        self.add(name, Work::Condition(Box::new(func)))
    }

    /// Adds a task that builds a nested graph at run time and joins it before successors run.
    pub fn subflow<F>(&mut self, name: &str, func: F) -> TaskId
    where
        F: Fn(&mut Subflow<'a>) + Send + Sync + 'a,
    {
        self.add(name, Work::Subflow(Box::new(func)))
    }

    /// `from` runs before `to`. Edges leaving a condition task are branches instead.
    pub fn precede(&mut self, from: TaskId, to: TaskId) -> &mut Self {
        let len = self.nodes.len();
        for id in [from, to] {
            if id.0 >= len {
                self.error.get_or_insert(GraphError::UnknownTask(id.0));
                return self;
            }
        }
        if matches!(self.nodes[from.0].work, Work::Condition(_)) {
            self.nodes[from.0].branches.push(to.0);
            self.nodes[to.0].weak_in += 1;
        } else {
            self.nodes[from.0].strong.push(to.0);
            self.nodes[to.0].strong_in += 1;
        }
        self
    }

    /// Adds edges along `tasks` in order.
    pub fn chain(&mut self, tasks: &[TaskId]) -> &mut Self {
        for pair in tasks.windows(2) {
            self.precede(pair[0], pair[1]);
        }
        self
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Graphviz DOT rendering; condition branches are dashed and labelled with their index.
    pub fn to_dot(&self) -> String {
        let mut out = format!("digraph \"{}\" {{\n", escape(&self.name));
        for (i, node) in self.nodes.iter().enumerate() {
            let shape = match node.work {
                Work::Condition(_) => "diamond",
                Work::Subflow(_) => "box3d",
                Work::Static(_) => "box",
            };
            let _ = writeln!(out, "  n{i} [label=\"{}\", shape={shape}];", escape(&node.name));
        }
        for (i, node) in self.nodes.iter().enumerate() {
            for &s in &node.strong {
                let _ = writeln!(out, "  n{i} -> n{s};");
            }
            for (b, &s) in node.branches.iter().enumerate() {
                let _ = writeln!(out, "  n{i} -> n{s} [style=dashed, label=\"{b}\"];");
            }
        }
        out.push_str("}\n");
        out
    }

    /// Validates the graph and freezes it for repeated execution.
    pub fn compile(self) -> Result<Executable<'a>, GraphError> {
        if let Some(err) = self.error {
            return Err(err);
        }
        let mut indegree: Vec<usize> = self.nodes.iter().map(|n| n.strong_in).collect();
        let mut queue: VecDeque<usize> = (0..self.nodes.len()).filter(|&i| indegree[i] == 0).collect();
        let mut visited = 0;
        while let Some(i) = queue.pop_front() {
            visited += 1;
            for &s in &self.nodes[i].strong {
                indegree[s] -= 1;
                if indegree[s] == 0 {
                    queue.push_back(s);
                }
            }
        }
        if visited != self.nodes.len() {
            let names =
                (0..self.nodes.len()).filter(|&i| indegree[i] > 0).map(|i| self.nodes[i].name.clone()).collect();
            return Err(GraphError::Cycle(names));
        }

        let sources: Vec<usize> =
            (0..self.nodes.len()).filter(|&i| self.nodes[i].strong_in == 0 && self.nodes[i].weak_in == 0).collect();
        if sources.is_empty() && !self.nodes.is_empty() {
            return Err(GraphError::NoSource);
        }

        let nodes = self
            .nodes
            .into_iter()
            .enumerate()
            .map(|(index, spec)| ExecNode {
                index,
                join: AtomicUsize::new(spec.strong_in),
                owner: AtomicPtr::new(std::ptr::null_mut()),
                spec,
            })
            .collect();
        Ok(Executable { name: self.name, nodes, sources, state: RunState::default(), run_lock: Mutex::new(()) })
    }
}

fn escape(value: &str) -> String {
    value
        .chars()
        .filter(|c| !c.is_control())
        .flat_map(|c| match c {
            '"' => vec!['\\', '"'],
            '\\' => vec!['\\', '\\'],
            c => vec![c],
        })
        .collect()
}

/// Builder handed to subflow tasks; the nested graph is joined before the task completes.
pub struct Subflow<'a> {
    graph: Graph<'a>,
}

impl fmt::Debug for Subflow<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Subflow").field("tasks", &self.graph.len()).finish()
    }
}

impl<'a> Subflow<'a> {
    pub fn task<F>(&mut self, name: &str, func: F) -> TaskId
    where
        F: Fn() + Send + Sync + 'a,
    {
        self.graph.task(name, func)
    }

    pub fn condition<F>(&mut self, name: &str, func: F) -> TaskId
    where
        F: Fn() -> usize + Send + Sync + 'a,
    {
        self.graph.condition(name, func)
    }

    pub fn precede(&mut self, from: TaskId, to: TaskId) -> &mut Self {
        self.graph.precede(from, to);
        self
    }

    pub fn chain(&mut self, tasks: &[TaskId]) -> &mut Self {
        self.graph.chain(tasks);
        self
    }
}

struct ExecNode<'a> {
    index: usize,
    join: AtomicUsize,
    /// Executable being run; set at the start of each run (the executable may have moved
    /// between runs).
    owner: AtomicPtr<()>,
    spec: NodeSpec<'a>,
}

#[derive(Default)]
struct RunState {
    pending: AtomicUsize,
    owner_worker: AtomicUsize,
    registry: AtomicPtr<Registry>,
    tag: AtomicU64,
    failed: AtomicBool,
    panic: Mutex<Option<Payload>>,
}

/// A compiled graph. `run` may be called repeatedly; concurrent runs of the same executable
/// are serialized.
pub struct Executable<'a> {
    name: String,
    nodes: Box<[ExecNode<'a>]>,
    sources: Vec<usize>,
    state: RunState,
    run_lock: Mutex<()>,
}

impl fmt::Debug for Executable<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Executable")
            .field("name", &self.name)
            .field("tasks", &self.nodes.len())
            .field("sources", &self.sources.len())
            .finish()
    }
}

struct PendingProbe<'s>(&'s AtomicUsize);

impl Probe for PendingProbe<'_> {
    fn probe(&self) -> bool {
        self.0.load(Ordering::SeqCst) == 0
    }
}

impl Job for ExecNode<'_> {
    unsafe fn execute(this: *const ()) {
        // SAFETY: JobRefs to nodes are only created by `schedule`, while the executable is
        // borrowed by a run that waits for every scheduled node to finish.
        let node = unsafe { &*this.cast::<ExecNode<'static>>() };
        // SAFETY: `owner` was set to the running executable before any node was scheduled.
        let exec = unsafe { &*node.owner.load(Ordering::Relaxed).cast::<Executable<'static>>() };
        exec.run_node(node.index);
    }
}

impl<'a> Executable<'a> {
    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Runs the graph once on the current pool (or the global pool).
    ///
    /// A panic in any task stops scheduling new tasks; the first panic is re-raised once
    /// running tasks finish.
    pub fn run(&self) {
        self.run_n(1);
    }

    /// Runs the graph `n` times back to back.
    pub fn run_n(&self, n: usize) {
        let mut remaining = n;
        self.run_until(move || {
            if remaining == 0 {
                return true;
            }
            remaining -= 1;
            false
        });
    }

    /// Runs the graph repeatedly until `stop` returns true (checked before each run).
    pub fn run_until<P>(&self, mut stop: P)
    where
        P: FnMut() -> bool + Send,
    {
        let _guard = self.run_lock.lock().unwrap_or_else(PoisonError::into_inner);
        registry::in_worker(|worker, _| {
            while !stop() {
                self.run_on(worker);
            }
        });
    }

    fn run_on(&self, worker: &WorkerThread) {
        if self.nodes.is_empty() {
            return;
        }
        let me = (self as *const Self).cast_mut().cast::<()>();
        for node in self.nodes.iter() {
            node.join.store(node.spec.strong_in, Ordering::Relaxed);
            node.owner.store(me, Ordering::Relaxed);
        }
        let state = &self.state;
        state.failed.store(false, Ordering::Relaxed);
        state.owner_worker.store(worker.index, Ordering::Relaxed);
        state.registry.store(std::sync::Arc::as_ptr(&worker.registry).cast_mut(), Ordering::Relaxed);
        state.tag.store(worker.isolation(), Ordering::Relaxed);
        state.pending.store(self.sources.len(), Ordering::SeqCst);

        for &source in &self.sources {
            self.schedule(source);
        }
        worker.wait_until(&PendingProbe(&state.pending));

        let payload = state.panic.lock().unwrap_or_else(PoisonError::into_inner).take();
        if let Some(payload) = payload {
            unwind::resume_unwinding(payload);
        }
    }

    /// Pushes node `index` to the current worker. Caller already counted it in `pending`.
    fn schedule(&self, index: usize) {
        // SAFETY: the node lives in `self.nodes`, which outlives the run (see `Job` impl).
        let job = unsafe { JobRef::new(&self.nodes[index] as *const ExecNode<'a>) }
            .with_tag(self.state.tag.load(Ordering::Relaxed));
        let current = WorkerThread::current();
        if current.is_null() {
            // SAFETY: the registry pointer was taken from the running worker's Arc.
            let registry = unsafe { &*self.state.registry.load(Ordering::Relaxed) };
            registry.inject(job, Priority::Normal, None);
        } else {
            // SAFETY: non-null pointer refers to the live WorkerThread of this OS thread.
            unsafe { (*current).push_spawned(job) };
        }
    }

    fn run_node(&self, index: usize) {
        let node = &self.nodes[index];
        let state = &self.state;
        let mut branch = None;

        if !state.failed.load(Ordering::Relaxed) {
            let outcome = unwind::halt_unwinding(|| match &node.spec.work {
                Work::Static(func) => {
                    func();
                    None
                }
                Work::Condition(func) => Some(func()),
                Work::Subflow(func) => {
                    let mut subflow = Subflow { graph: Graph::new(&node.spec.name) };
                    func(&mut subflow);
                    match subflow.graph.compile() {
                        Ok(nested) => {
                            let current = WorkerThread::current();
                            assert!(!current.is_null(), "subflow executed outside a worker");
                            // SAFETY: checked non-null.
                            nested.run_on(unsafe { &*current });
                        }
                        Err(err) => panic!("invalid subflow '{}': {err}", node.spec.name),
                    }
                    None
                }
            });
            match outcome {
                Ok(b) => branch = b,
                Err(payload) => {
                    let mut slot = state.panic.lock().unwrap_or_else(PoisonError::into_inner);
                    if slot.is_none() {
                        *slot = Some(payload);
                    }
                    state.failed.store(true, Ordering::Relaxed);
                }
            }
        }

        // Re-arm for loops: a condition may route execution back to this node.
        node.join.store(node.spec.strong_in, Ordering::Relaxed);

        if !state.failed.load(Ordering::Relaxed) {
            match branch {
                Some(b) => {
                    if let Some(&target) = node.spec.branches.get(b) {
                        state.pending.fetch_add(1, Ordering::SeqCst);
                        self.schedule(target);
                    }
                }
                None => {
                    for &succ in &node.spec.strong {
                        if self.nodes[succ].join.fetch_sub(1, Ordering::AcqRel) == 1 {
                            state.pending.fetch_add(1, Ordering::SeqCst);
                            self.schedule(succ);
                        }
                    }
                }
            }
        }

        let owner = state.owner_worker.load(Ordering::Relaxed);
        let registry = state.registry.load(Ordering::Relaxed);
        if state.pending.fetch_sub(1, Ordering::SeqCst) == 1 {
            // SAFETY: this runs on a worker of the same registry, which holds its own Arc.
            unsafe { (*registry).sleep.wake_specific(owner) };
        }
    }

    /// Per-task kind and name, in insertion order (for tooling).
    pub fn tasks(&self) -> impl Iterator<Item = (&str, &'static str)> + '_ {
        self.nodes.iter().map(|n| (n.spec.name.as_str(), n.spec.work.kind()))
    }
}
