// File: simulta/crates/simulta-core/src/arena.rs
//! Concurrency-limited arenas (oneTBB `task_arena`).
//!
//! An arena is a region of a pool that at most `max_concurrency` workers execute at once.
//! Several arenas share one set of threads, so components can be given separate
//! concurrency budgets without creating extra pools that oversubscribe the machine.
//! Work inside an arena is isolated: a worker waiting inside it only runs arena work.
//!
//! Every arena meters the time workers spend inside it (busy time) and, when enabled, the
//! CPU time they consume (thread CPU clock), which makes one arena per query or tenant a
//! compute meter. Nested arenas pause the outer arena's meter, so no time is counted twice.
//!
//! Each arena also owns a [`MemoryBudget`] for operators to reserve memory against.
//!
//! Admission beyond each arena's own limit (for example a limit shared by a group of arenas)
//! is decided by an optional [`ArenaPolicy`]
//! installed on the pool with
//! [`ThreadPoolBuilder::arena_policy`](crate::ThreadPoolBuilder::arena_policy). Without one,
//! a worker enters any arena that has a free permit, and the hook costs one branch.

use std::cell::Cell;
use std::fmt;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use crate::sync::Mutex as SyncMutex;
use crate::sync::atomic::{AtomicUsize as SyncUsize, Ordering as SyncOrdering};
use crate::sync::atomic::{AtomicUsize as GateCount, Ordering as GateOrdering, fence as gate_fence};
use std::any::Any;
use std::sync::atomic::{AtomicPtr, AtomicU32};
use std::sync::{Arc, Mutex, PoisonError, RwLock, Weak};

use crossbeam_utils::CachePadded;

use crate::budget::MemoryBudget;
use crate::cancel::{CancelReason, CancelToken};
use crate::profile::Profile;

use std::collections::VecDeque;

use crate::job::{HeapJob, JobRef};
use crate::latch::FnProbe;
use crate::registry::{Priority, Registry, WorkerThread};

/// Shared arena state. Its region tag (attached to arena jobs) names its slot in the
/// process-wide arena table, with the low bit set; isolation tags are even, so the two never
/// collide. See [`ARENA_BITS`] for the layout.
///
/// Jobs that reach a worker outside the arena while it is full go to the arena's overflow
/// queue, and the workers currently inside the arena (tracked in `members`) are woken so
/// they pick them up immediately.
#[repr(align(8))]
pub(crate) struct ArenaShared {
    limit: usize,
    gate: Gate,
    members: Box<[AtomicUsize]>,
    /// Jobs refused while the arena was full, sharded by isolation region.
    overflow: Overflow<JobRef>,
    entries: AtomicU64,
    rejections: AtomicU64,
    waiters: Mutex<Vec<usize>>,
    registry: Arc<Registry>,
    cpu_clock: bool,
    cpu_ns: AtomicU64,
    busy_ns: AtomicU64,
    next_region: AtomicU64,
    label: Option<Arc<str>>,
    budget: MemoryBudget,
    /// Jobs spawned into the arena or installed from outside that have not started yet.
    queued: AtomicUsize,
    policy_refusals: AtomicU64,
    cancel: CancelToken,
    profile: Arc<Profile>,
    id: u64,
    spill: Option<crate::spill::SpillManager>,
    /// Data attached by the builder for the pool's [`ArenaPolicy`] or other extensions.
    extension: Option<Arc<dyn Any + Send + Sync>>,
    /// The `Arc` this state lives in, for [`ArenaHandle::downgrade`].
    this: Weak<ArenaShared>,
    /// Index of this arena in the process-wide arena table.
    slot: u32,
}

/// Number of overflow shards per arena; a region's jobs all go to one shard. The loom model
/// uses two, enough to put two regions in different shards while keeping the state space
/// small (`drain` locks every shard).
#[cfg(not(loom))]
const OVERFLOW_SHARDS: usize = 8;
#[cfg(loom)]
const OVERFLOW_SHARDS: usize = 2;

fn shard_of(tag: u64) -> usize {
    ((tag >> ARENA_BITS) & REGION_ID_MASK) as usize % OVERFLOW_SHARDS
}

/// Items with a region tag, implemented by `JobRef` (and by plain tags in the loom model).
pub(crate) trait Tagged {
    fn region(&self) -> u64;
}

impl Tagged for JobRef {
    fn region(&self) -> u64 {
        self.tag()
    }
}

struct OverflowShard<T> {
    items: SyncMutex<VecDeque<T>>,
    /// Length of `items`, readable without the lock.
    len: SyncUsize,
}

/// Overflow queue of an arena, sharded by isolation region so the work search of one region
/// does not contend with the others.
///
/// `pending` (the total) and each shard's `len` change only while that shard's lock is held,
/// so the total never underflows. `push` publishes both with `SeqCst` before the caller
/// checks the gate: the rejecting side of the Dekker hand-off with `Gate::release`, which is
/// model-checked with loom against this type in `loom_tests`.
pub(crate) struct Overflow<T> {
    shards: [CachePadded<OverflowShard<T>>; OVERFLOW_SHARDS],
    pending: SyncUsize,
}

impl<T: Tagged> Overflow<T> {
    pub(crate) fn new() -> Self {
        Overflow {
            shards: std::array::from_fn(|_| {
                CachePadded::new(OverflowShard { items: SyncMutex::new(VecDeque::new()), len: SyncUsize::new(0) })
            }),
            pending: SyncUsize::new(0),
        }
    }

    fn lock(shard: &OverflowShard<T>) -> crate::sync::MutexGuard<'_, VecDeque<T>> {
        shard.items.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn push(&self, item: T) {
        let shard = &self.shards[shard_of(item.region())];
        let mut items = Self::lock(shard);
        items.push_back(item);
        shard.len.store(items.len(), SyncOrdering::SeqCst);
        self.pending.fetch_add(1, SyncOrdering::SeqCst);
    }

    /// True if any shard holds an item (`SeqCst`: the leaving side of the hand-off).
    pub(crate) fn is_empty(&self) -> bool {
        self.pending.load(SyncOrdering::SeqCst) == 0
    }

    /// Approximate total, for metrics.
    pub(crate) fn len_relaxed(&self) -> usize {
        self.pending.load(SyncOrdering::Relaxed)
    }

    /// Takes the oldest item of region `tag`. Only the region's shard is locked, and it is
    /// skipped without locking when empty.
    pub(crate) fn take(&self, tag: u64) -> Option<T> {
        if self.is_empty() {
            return None;
        }
        let shard = &self.shards[shard_of(tag)];
        if shard.len.load(SyncOrdering::SeqCst) == 0 {
            return None;
        }
        let mut items = Self::lock(shard);
        // Regions sharing a shard are rare, so the region's oldest item is almost always first.
        let item = if items.front().is_some_and(|item| item.region() == tag) {
            items.pop_front()
        } else {
            let position = items.iter().position(|item| item.region() == tag)?;
            items.remove(position)
        };
        shard.len.store(items.len(), SyncOrdering::SeqCst);
        self.pending.fetch_sub(1, SyncOrdering::SeqCst);
        item
    }

    /// Takes the newest item of region `tag` satisfying `matches`.
    pub(crate) fn take_matching(&self, tag: u64, matches: impl Fn(&T) -> bool) -> Option<T> {
        if self.is_empty() {
            return None;
        }
        let shard = &self.shards[shard_of(tag)];
        if shard.len.load(SyncOrdering::SeqCst) == 0 {
            return None;
        }
        let mut items = Self::lock(shard);
        let position = items.iter().rposition(|item| item.region() == tag && matches(item))?;
        let item = items.remove(position);
        shard.len.store(items.len(), SyncOrdering::SeqCst);
        self.pending.fetch_sub(1, SyncOrdering::SeqCst);
        item
    }

    /// True if an item of region `tag` is queued.
    pub(crate) fn contains(&self, tag: u64) -> bool {
        if self.is_empty() {
            return false;
        }
        let shard = &self.shards[shard_of(tag)];
        shard.len.load(SyncOrdering::SeqCst) != 0 && Self::lock(shard).iter().any(|item| item.region() == tag)
    }

    /// Removes every queued item, oldest first within each shard.
    pub(crate) fn drain(&self) -> Vec<T> {
        let mut drained = Vec::new();
        for shard in &self.shards {
            let mut items = Self::lock(shard);
            let n = items.len();
            if n != 0 {
                shard.len.store(0, SyncOrdering::SeqCst);
                self.pending.fetch_sub(n, SyncOrdering::SeqCst);
                drained.extend(items.drain(..));
            }
        }
        drained
    }
}

impl Drop for ArenaShared {
    fn drop(&mut self) {
        if let Some(policy) = &self.registry.arena_policy {
            policy.arena_retired(&ArenaHandle(self));
        }
        ARENA_TABLE.release(self.slot);
    }
}

const NO_MEMBER: usize = usize::MAX;

/// Concurrency counter of an arena.
///
/// The overflow hand-off is a Dekker pairing between a worker rejecting a job (publish to the
/// overflow queue, then `has_capacity`) and a member leaving (`release`, then check the
/// queue): with a fence on each side, at least one of them sees the other, so a rejected job
/// is never stranded. Model-checked with loom in `loom_tests` below.
pub(crate) struct Gate {
    limit: usize,
    active: GateCount,
}

impl Gate {
    pub(crate) fn new(limit: usize) -> Self {
        Gate { limit, active: GateCount::new(0) }
    }

    pub(crate) fn try_acquire(&self) -> bool {
        let mut current = self.active.load(GateOrdering::Relaxed);
        loop {
            if current >= self.limit {
                return false;
            }
            match self.active.compare_exchange_weak(current, current + 1, GateOrdering::AcqRel, GateOrdering::Relaxed) {
                Ok(_) => return true,
                Err(actual) => current = actual,
            }
        }
    }

    /// Releases a permit; the caller then checks the overflow queue.
    pub(crate) fn release(&self) {
        self.active.fetch_sub(1, GateOrdering::SeqCst);
        gate_fence(GateOrdering::SeqCst);
    }

    /// After publishing to the overflow queue: is a permit free?
    pub(crate) fn has_capacity(&self) -> bool {
        gate_fence(GateOrdering::SeqCst);
        self.active.load(GateOrdering::SeqCst) < self.limit
    }

    pub(crate) fn active(&self) -> usize {
        self.active.load(GateOrdering::Relaxed)
    }
}

/// Permit held by a worker inside an arena: its member slot, the meter frame that was active
/// on this thread before entering (resumed on leave) and the policy's admission ticket.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Permit {
    slot: usize,
    outer: Frame,
    ticket: Option<u64>,
}

/// The arena currently metering this thread and the clock readings at which it started.
#[derive(Debug, Clone, Copy)]
struct Frame {
    meter: *const ArenaShared,
    cpu_ns: u64,
    wall_ns: u64,
}

impl Frame {
    const IDLE: Frame = Frame { meter: std::ptr::null(), cpu_ns: 0, wall_ns: 0 };

    fn wants_cpu(self) -> bool {
        // SAFETY: a non-null meter is an arena this thread holds a permit for, kept alive by
        // the permit holder (`ArenaRef` or the `Arena` running `install`).
        !self.meter.is_null() && unsafe { (*self.meter).cpu_clock }
    }

    /// Adds the time since this frame started to its arena.
    fn credit(self, now: Frame) {
        if self.meter.is_null() {
            return;
        }
        // SAFETY: as in `wants_cpu`.
        let meter = unsafe { &*self.meter };
        meter.busy_ns.fetch_add(now.wall_ns.saturating_sub(self.wall_ns), Ordering::Relaxed);
        if meter.cpu_clock {
            meter.cpu_ns.fetch_add(now.cpu_ns.saturating_sub(self.cpu_ns), Ordering::Relaxed);
        }
    }
}

thread_local! {
    static FRAME: Cell<Frame> = const { Cell::new(Frame::IDLE) };
}

/// Clock readings for a frame switch; the CPU clock is read only if a side needs it.
fn now(meter: *const ArenaShared, cpu: bool) -> Frame {
    Frame { meter, cpu_ns: if cpu { thread_cpu_ns() } else { 0 }, wall_ns: wall_ns() }
}

fn wall_ns() -> u64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    u64::try_from(EPOCH.get_or_init(Instant::now).elapsed().as_nanos()).unwrap_or(u64::MAX)
}

/// CPU time consumed by the calling thread. Falls back to wall time where no per-thread CPU
/// clock is available (non-Unix targets, Miri).
#[cfg(all(unix, not(miri)))]
pub(crate) fn thread_cpu_ns() -> u64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: `ts` is a valid, writable timespec; the clock id is a constant supported on
    // every Unix target libc exposes it for.
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &raw mut ts) };
    if rc != 0 {
        return wall_ns();
    }
    let secs = u64::try_from(ts.tv_sec).unwrap_or(0);
    let nanos = u64::try_from(ts.tv_nsec).unwrap_or(0);
    secs.saturating_mul(1_000_000_000).saturating_add(nanos)
}

#[cfg(not(all(unix, not(miri))))]
pub(crate) fn thread_cpu_ns() -> u64 {
    wall_ns()
}

/// True if this platform measures per-thread CPU time (otherwise CPU time is wall time).
pub(crate) const THREAD_CPU_CLOCK: bool = cfg!(all(unix, not(miri)));

impl ArenaShared {
    pub(crate) fn try_enter(&self, worker: usize) -> Option<Permit> {
        let ticket = match &self.registry.arena_policy {
            Some(policy) => match policy.try_admit(&ArenaHandle(self)) {
                Some(ticket) => Some(ticket),
                None => {
                    self.policy_refusals.fetch_add(1, Ordering::Relaxed);
                    return None;
                }
            },
            None => None,
        };
        if !self.gate.try_acquire() {
            if let (Some(policy), Some(ticket)) = (&self.registry.arena_policy, ticket) {
                policy.released(&ArenaHandle(self), ticket);
            }
            return None;
        }
        self.entries.fetch_add(1, Ordering::Relaxed);
        // Leavers free their slot before releasing the count, so a slot is always free here.
        let slot = 'found: loop {
            for (slot, member) in self.members.iter().enumerate() {
                if member.compare_exchange(NO_MEMBER, worker, Ordering::SeqCst, Ordering::Relaxed).is_ok() {
                    break 'found slot;
                }
            }
            std::hint::spin_loop();
        };
        Some(Permit { slot, outer: self.start_meter(), ticket })
    }

    /// Pauses the thread's current meter (if any) and starts this arena's.
    fn start_meter(&self) -> Frame {
        let outer = FRAME.get();
        let reading = now(self, self.cpu_clock || outer.wants_cpu());
        outer.credit(reading);
        FRAME.set(reading);
        outer
    }

    /// Stops this arena's meter and resumes the outer one.
    fn stop_meter(&self, outer: Frame) {
        let current = FRAME.get();
        debug_assert!(std::ptr::eq(current.meter, self), "arena meter frames out of order");
        let reading = now(outer.meter, self.cpu_clock || outer.wants_cpu());
        current.credit(reading);
        FRAME.set(reading);
    }

    /// True if a permit is free here and the pool's policy has capacity for this arena.
    fn has_capacity(&self) -> bool {
        self.gate.has_capacity()
            && self.registry.arena_policy.as_ref().is_none_or(|policy| policy.has_capacity(&ArenaHandle(self)))
    }

    pub(crate) fn leave(&self, permit: Permit) {
        self.stop_meter(permit.outer);
        self.members[permit.slot].store(NO_MEMBER, Ordering::SeqCst);
        self.gate.release();
        if self.has_overflow() {
            self.rehome_overflow();
        }
        self.wake_waiter();
        if let (Some(policy), Some(ticket)) = (&self.registry.arena_policy, permit.ticket) {
            policy.released(&ArenaHandle(self), ticket);
        }
    }

    /// Wakes one worker waiting in `install` to enter this arena.
    fn wake_waiter(&self) {
        let waiter = self.waiters.lock().unwrap_or_else(PoisonError::into_inner).pop();
        if let Some(index) = waiter {
            self.registry.sleep.wake_specific(index);
        }
    }

    /// Hands a job to the workers inside the arena.
    pub(crate) fn reject(&self, job: JobRef) {
        if self.gate.active() > 0 && self.has_capacity() {
            // Refused for fairness, not for lack of permits: the members drain the overflow,
            // and the last one to leave re-homes what is left. Re-homing now would only
            // bounce the job back to a worker that is refused again.
            self.rejections.fetch_add(1, Ordering::Relaxed);
            self.push_overflow(job);
            self.wake_members();
            // Pairs with `leave`: if the last member left meanwhile, re-home.
            if self.gate.active() == 0 {
                self.rehome_overflow();
            }
            return;
        }
        self.rejections.fetch_add(1, Ordering::Relaxed);
        self.push_overflow(job);
        self.wake_members();
        // If the last member left meanwhile, nobody would look at the overflow queue: hand it
        // back to the pool, where any worker can now enter. Pairs with the check in `leave`
        // (and with the policy's `released`, which re-homes arenas it frees capacity for).
        if self.has_capacity() {
            self.rehome_overflow();
        }
    }

    /// Queues a refused job; published before the caller checks the gate (see [`Overflow`]).
    fn push_overflow(&self, job: JobRef) {
        self.overflow.push(job);
    }

    fn rehome_overflow(&self) {
        for job in self.overflow.drain() {
            self.registry.inject(job, Priority::Normal, None);
        }
    }

    pub(crate) fn note_rejection(&self) {
        self.rejections.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn has_overflow(&self) -> bool {
        !self.overflow.is_empty()
    }

    pub(crate) fn budget(&self) -> &MemoryBudget {
        &self.budget
    }

    pub(crate) fn profile(&self) -> &Arc<Profile> {
        &self.profile
    }

    fn snapshot(&self) -> ArenaSnapshot {
        ArenaSnapshot {
            id: self.id,
            label: self.label.as_deref().map(str::to_owned),
            usage: usage_of(self),
            active: self.gate.active(),
            max_concurrency: self.limit,
            memory_limit: self.budget.limit(),
            cancelled: self.cancel.reason(),
            operators: self.profile.snapshot(),
        }
    }

    /// Work known to be waiting for a worker: overflow plus jobs not started yet.
    fn waiting(&self) -> usize {
        self.overflow.len_relaxed() + self.queued.load(Ordering::Relaxed)
    }

    /// Takes the oldest overflow job of region `tag`. Jobs of other regions of this arena stay
    /// queued for the worker waiting in that region, or for the pool once a permit frees up.
    pub(crate) fn take_overflow_for(&self, tag: u64) -> Option<JobRef> {
        self.overflow.take(tag)
    }

    /// Takes job `id` of region `tag` back from the overflow queue, if a worker that could not
    /// enter the arena left it there. The job has not run; the caller runs it inline.
    pub(crate) fn reclaim(&self, tag: u64, id: *const ()) -> Option<JobRef> {
        self.overflow.take_matching(tag, |job| job.id() == id)
    }

    /// True if an overflow job of region `tag` is queued.
    pub(crate) fn has_overflow_for(&self, tag: u64) -> bool {
        self.overflow.contains(tag)
    }

    fn wake_members(&self) {
        for member in self.members.iter() {
            let index = member.load(Ordering::SeqCst);
            if index != NO_MEMBER {
                self.registry.sleep.wake_specific(index);
            }
        }
    }

    /// New isolation region nested in this arena: same arena bits, fresh region id in the
    /// high bits. Ids wrap after 65535 regions; a clash needs that many regions created while
    /// an older one with the same id is still waiting.
    pub(crate) fn sub_region(&self, base: u64) -> u64 {
        let id = loop {
            let id = self.next_region.fetch_add(1, Ordering::Relaxed) & REGION_ID_MASK;
            if id != 0 {
                break id;
            }
        };
        (base & ARENA_MASK) | (id << ARENA_BITS)
    }
}

/// Bits of an arena tag naming the arena, independent of where it sits in memory:
///
/// | bits    | content                                             |
/// |---------|-----------------------------------------------------|
/// | 0       | always 1 (arena tag; isolation tags are even)       |
/// | 1..=31  | slot index in the process-wide arena table          |
/// | 32..=47 | slot generation, bumped each time the slot is freed |
///
/// The bits above hold the isolation region id inside the arena.
const ARENA_BITS: u32 = 48;
const ARENA_MASK: u64 = (1 << ARENA_BITS) - 1;
const REGION_ID_MASK: u64 = (1 << (64 - ARENA_BITS)) - 1;
const SLOT_BITS: u32 = 31;
const SLOT_MASK: u64 = (1 << SLOT_BITS) - 1;
const GENERATION_SHIFT: u32 = 1 + SLOT_BITS;
const GENERATION_MASK: u32 = (1 << (ARENA_BITS - GENERATION_SHIFT)) - 1;
/// Segment `k` of the table holds `2^k` slots, so 31 segments hold `2^31 - 1` slots.
const TABLE_SEGMENTS: usize = SLOT_BITS as usize;

struct TableSlot {
    arena: AtomicPtr<ArenaShared>,
    generation: AtomicU32,
}

/// Process-wide table of live arenas, indexed by the slot bits of a tag.
///
/// Slots are claimed and freed under a lock (arena creation and drop only); lookups are two
/// atomic loads and never lock. Segments are allocated on demand and never freed, so a slot's
/// address is stable for the life of the process.
struct ArenaTable {
    segments: [OnceLock<Box<[TableSlot]>>; TABLE_SEGMENTS],
    alloc: Mutex<SlotAlloc>,
}

struct SlotAlloc {
    free: Vec<u32>,
    next: u32,
}

static ARENA_TABLE: ArenaTable = ArenaTable {
    segments: [const { OnceLock::new() }; TABLE_SEGMENTS],
    alloc: Mutex::new(SlotAlloc { free: Vec::new(), next: 0 }),
};

/// Segment and offset of slot `index`.
fn locate(index: u32) -> (usize, usize) {
    let n = u64::from(index) + 1;
    let segment = 63 - n.leading_zeros();
    (segment as usize, (n - (1 << segment)) as usize)
}

impl ArenaTable {
    /// Claims a free slot.
    ///
    /// # Panics
    /// If `2^31 - 1` arenas are alive at once.
    fn acquire(&self) -> u32 {
        let mut alloc = self.alloc.lock().unwrap_or_else(PoisonError::into_inner);
        let index = match alloc.free.pop() {
            Some(index) => index,
            None => {
                let index = alloc.next;
                assert!(u64::from(index) < SLOT_MASK, "more than 2^31 - 1 arenas alive at once");
                alloc.next += 1;
                index
            }
        };
        let (segment, _) = locate(index);
        self.segments[segment].get_or_init(|| {
            (0..1usize << segment)
                .map(|_| TableSlot { arena: AtomicPtr::new(std::ptr::null_mut()), generation: AtomicU32::new(0) })
                .collect()
        });
        index
    }

    fn slot(&self, index: u32) -> Option<&TableSlot> {
        let (segment, offset) = locate(index);
        self.segments.get(segment)?.get()?.get(offset)
    }

    /// Publishes `arena` in its claimed slot and returns its tag.
    fn publish(&self, index: u32, arena: *const ArenaShared) -> u64 {
        let slot = self.slot(index).expect("slot claimed by acquire");
        slot.arena.store(arena.cast_mut(), Ordering::Release);
        let generation = u64::from(slot.generation.load(Ordering::Relaxed) & GENERATION_MASK);
        1 | (u64::from(index) << 1) | (generation << GENERATION_SHIFT)
    }

    /// Frees a slot; tags issued for it stop resolving.
    fn release(&self, index: u32) {
        if let Some(slot) = self.slot(index) {
            slot.arena.store(std::ptr::null_mut(), Ordering::Release);
            slot.generation.fetch_add(1, Ordering::Relaxed);
        }
        self.alloc.lock().unwrap_or_else(PoisonError::into_inner).free.push(index);
    }

    /// The arena a tag names, or `None` for even tags and for tags whose slot has been freed
    /// (a stale tag is a bug in the caller; this check keeps it from being dereferenced).
    fn get(&self, tag: u64) -> Option<*const ArenaShared> {
        if tag & 1 == 0 {
            return None;
        }
        let index = ((tag >> 1) & SLOT_MASK) as u32;
        let slot = self.slot(index)?;
        let ptr = slot.arena.load(Ordering::Acquire);
        let generation = u64::from(slot.generation.load(Ordering::Relaxed) & GENERATION_MASK);
        let expected = (tag >> GENERATION_SHIFT) & u64::from(GENERATION_MASK);
        (!ptr.is_null() && generation == expected).then_some(ptr.cast_const())
    }
}

/// Live arenas of one pool, for snapshots and metrics.
///
/// The table holds a strong reference to each arena it lists, and an arena is removed when
/// its [`Arena`] handle is dropped. So an arena's last reference can only go away once it is
/// out of the table, after every reader of the table has let go of it.
#[derive(Default)]
pub(crate) struct ShareTable {
    arenas: RwLock<Vec<Arc<ArenaShared>>>,
}

impl ShareTable {
    fn register(&self, arena: Arc<ArenaShared>) {
        self.arenas.write().unwrap_or_else(PoisonError::into_inner).push(arena);
    }

    /// Removes `arena`; its reference is dropped after the write lock is released.
    fn unregister(&self, arena: &ArenaShared) {
        let removed = {
            let mut list = self.arenas.write().unwrap_or_else(PoisonError::into_inner);
            let position = list.iter().position(|a| std::ptr::eq(Arc::as_ptr(a), arena));
            position.map(|i| list.swap_remove(i))
        };
        drop(removed);
    }

    pub(crate) fn snapshots(&self) -> Vec<ArenaSnapshot> {
        let list = self.arenas.read().unwrap_or_else(PoisonError::into_inner);
        list.iter().map(|arena| arena.snapshot()).collect()
    }
}

/// Admission control for the arenas of a pool, beyond each arena's own concurrency limit, such
/// as a limit shared by a group of arenas or rules of your own. Installed with
/// [`ThreadPoolBuilder::arena_policy`](crate::ThreadPoolBuilder::arena_policy).
///
/// Every successful [`try_admit`](Self::try_admit) is matched by exactly one
/// [`released`](Self::released) with the same ticket, on the same thread: after the worker
/// has left the arena, or right away if the arena's own limit then refuses the worker.
///
/// A refused job goes to the arena's overflow queue. It is handed back to the pool when the
/// arena's last member leaves or when [`has_capacity`](Self::has_capacity) says the arena
/// could take a worker. A policy whose `has_capacity` can return `false` must, in `released`,
/// issue a `SeqCst` fence and then call [`ArenaHandle::rehome_overflow`] and
/// [`ArenaHandle::wake_waiter`] on every arena it may have freed capacity for; otherwise such
/// jobs can be stranded.
pub trait ArenaPolicy: Send + Sync + 'static {
    /// Called on the worker about to enter `arena`. `Some(ticket)` admits it; `None` refuses.
    fn try_admit(&self, arena: &ArenaHandle<'_>) -> Option<u64>;

    /// The worker admitted with `ticket` has left `arena`.
    fn released(&self, arena: &ArenaHandle<'_>, ticket: u64);

    /// Whether the policy would let one more worker into `arena`, ignoring fairness between
    /// arenas (which only reorders work). Default `true`.
    fn has_capacity(&self, arena: &ArenaHandle<'_>) -> bool {
        let _ = arena;
        true
    }

    /// The arena's state is being freed: its handle is gone and every job and worker in it
    /// has finished. [`ArenaHandle::usage`] holds its final meters. Default: nothing.
    fn arena_retired(&self, arena: &ArenaHandle<'_>) {
        let _ = arena;
    }
}

/// Borrowed view of an arena, given to an [`ArenaPolicy`] and reachable from [`ArenaLink`].
#[derive(Clone, Copy)]
pub struct ArenaHandle<'a>(&'a ArenaShared);

impl fmt::Debug for ArenaHandle<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ArenaHandle").field("id", &self.0.id).field("active", &self.active()).finish()
    }
}

impl<'a> ArenaHandle<'a> {
    pub fn id(&self) -> u64 {
        self.0.id
    }

    pub fn label(&self) -> Option<&'a str> {
        self.0.label.as_deref()
    }

    pub fn max_concurrency(&self) -> usize {
        self.0.limit
    }

    /// Workers inside the arena now.
    pub fn active(&self) -> usize {
        self.0.gate.active()
    }

    /// Work waiting for a worker: overflow jobs plus spawned or installed jobs not started.
    pub fn waiting(&self) -> usize {
        self.0.waiting()
    }

    /// True if workers are inside or work is waiting.
    pub fn busy(&self) -> bool {
        self.active() > 0 || self.waiting() > 0
    }

    /// Worker threads of the arena's pool.
    pub fn pool_threads(&self) -> usize {
        self.0.registry.num_threads()
    }

    /// The extension attached with [`ArenaBuilder::extension`], if it is a `T`.
    pub fn extension<T: Any + Send + Sync>(&self) -> Option<&'a T> {
        let ext: &'a (dyn Any + Send + Sync) = self.0.extension.as_deref()?;
        (ext as &dyn Any).downcast_ref::<T>()
    }

    /// Hands the arena's overflow jobs back to the pool so any worker can pick them up.
    pub fn rehome_overflow(&self) {
        if self.0.has_overflow() {
            self.0.rehome_overflow();
        }
    }

    /// Wakes one worker waiting in `install` to enter the arena.
    pub fn wake_waiter(&self) {
        self.0.wake_waiter();
    }

    /// Meters of the arena (same as [`Arena::usage`]).
    pub fn usage(&self) -> ArenaUsage {
        usage_of(self.0)
    }

    pub fn downgrade(&self) -> WeakArena {
        WeakArena(self.0.this.clone())
    }
}

/// Weak reference to an arena that does not keep it alive; see [`Arena::downgrade`].
#[derive(Clone, Default)]
pub struct WeakArena(Weak<ArenaShared>);

impl fmt::Debug for WeakArena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WeakArena").field("alive", &(self.0.strong_count() > 0)).finish()
    }
}

impl WeakArena {
    /// A strong link if the arena is still alive (its handle, spawned jobs or workers inside).
    pub fn upgrade(&self) -> Option<ArenaLink> {
        self.0.upgrade().map(ArenaLink)
    }

    /// True if both refer to the same arena.
    pub fn ptr_eq(&self, other: &WeakArena) -> bool {
        Weak::ptr_eq(&self.0, &other.0)
    }
}

/// Strong reference to an arena obtained from a [`WeakArena`]; keeps it alive while held.
pub struct ArenaLink(Arc<ArenaShared>);

impl fmt::Debug for ArenaLink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.handle().fmt(f)
    }
}

impl ArenaLink {
    pub fn handle(&self) -> ArenaHandle<'_> {
        ArenaHandle(&self.0)
    }
}

/// Extension of the innermost arena the current thread is inside (holds a permit for), if it
/// is a `T`.
pub fn current_arena_extension<T: Any + Send + Sync>() -> Option<Arc<T>> {
    let meter = FRAME.get().meter;
    if meter.is_null() {
        return None;
    }
    // SAFETY: the frame's arena is one this thread holds a permit for; the permit holder keeps
    // a reference to it until it leaves.
    let arena = unsafe { &*meter };
    Arc::clone(arena.extension.as_ref()?).downcast::<T>().ok()
}

/// True if both tags are regions of the same arena.
pub(crate) fn same_arena(a: u64, b: u64) -> bool {
    a & 1 == 1 && b & 1 == 1 && a & ARENA_MASK == b & ARENA_MASK
}

/// Strong reference to an arena taken by a worker while it executes or rejects an arena job.
///
/// A job's completion can let `Arena::install` return and drop the arena before the worker
/// has released its permit, so workers keep the arena alive themselves.
pub(crate) struct ArenaRef(*const ArenaShared);

impl ArenaRef {
    /// # Safety
    /// For odd tags, the arena must be alive at the time of the call (true while a job carrying
    /// the tag has not completed).
    pub(crate) unsafe fn retain(tag: u64) -> Option<ArenaRef> {
        let ptr = tag_ptr(tag)?;
        // SAFETY: `ptr` is `Arc::as_ptr` of a live `Arc<ArenaShared>` (stored in the arena
        // table by `Arena::new`), so it may adjust the count and, eventually, free it.
        unsafe { Arc::increment_strong_count(ptr) };
        Some(ArenaRef(ptr))
    }
}

impl std::ops::Deref for ArenaRef {
    type Target = ArenaShared;

    fn deref(&self) -> &ArenaShared {
        // SAFETY: we hold a strong count.
        unsafe { &*self.0 }
    }
}

impl Drop for ArenaRef {
    fn drop(&mut self) {
        // SAFETY: balances the increment in `retain`.
        unsafe { Arc::decrement_strong_count(self.0) };
    }
}

/// Region tag of an arena: its slot in the arena table (which holds `Arc::as_ptr`, so the
/// pointer read back may manage the allocation). Isolation regions nested in the arena add a
/// region id above `ARENA_BITS`.
fn tag_of(shared: &Arc<ArenaShared>) -> u64 {
    ARENA_TABLE.publish(shared.slot, Arc::as_ptr(shared))
}

fn tag_ptr(tag: u64) -> Option<*const ArenaShared> {
    ARENA_TABLE.get(tag)
}

/// Resolves an arena tag.
///
/// # Safety
/// For odd tags, the arena must still be alive (guaranteed while its `install` runs).
pub(crate) unsafe fn from_tag<'a>(tag: u64) -> Option<&'a ArenaShared> {
    // SAFETY: forwarded contract; odd tags are produced only by `tag_of`.
    tag_ptr(tag).map(|ptr| unsafe { &*ptr })
}

/// Handle to an arena on a pool.
pub struct Arena {
    shared: Arc<ArenaShared>,
    tag: u64,
    priority: Priority,
}

impl Drop for Arena {
    /// Leaves the pool's arena list. Jobs already spawned into the arena and workers still
    /// inside it keep it alive until they finish.
    fn drop(&mut self) {
        self.shared.registry.shares.unregister(&self.shared);
    }
}

impl fmt::Debug for Arena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Arena")
            .field("label", &self.shared.label)
            .field("max_concurrency", &self.shared.limit)
            .field("active", &self.active())
            .field("priority", &self.priority)
            .finish()
    }
}

impl Arena {
    pub(crate) fn new(registry: Arc<Registry>, max_concurrency: usize, priority: Priority) -> Self {
        ArenaBuilder::new(registry, max_concurrency).priority(priority).build()
    }

    fn from_builder(builder: ArenaBuilder) -> Self {
        let ArenaBuilder {
            registry,
            max_concurrency,
            priority,
            cpu_time,
            label,
            memory_limit,
            memory_budget,
            cancel,
            timeout,
            cancel_on_memory_limit,
            spill,
            extension,
        } = builder;
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        let cancel = cancel.unwrap_or_default();
        if let Some(timeout) = timeout {
            cancel.set_deadline(std::time::Instant::now() + timeout);
        }
        let budget = memory_budget
            .unwrap_or_else(|| memory_limit.map_or_else(MemoryBudget::unlimited, MemoryBudget::with_limit));
        if cancel_on_memory_limit {
            budget.cancel_on_refusal(cancel.clone());
        }
        let limit = max_concurrency.clamp(1, registry.num_threads().max(1));
        let slot = ARENA_TABLE.acquire();
        let shared = Arc::new_cyclic(|this| ArenaShared {
            limit,
            gate: Gate::new(limit),
            members: (0..limit).map(|_| AtomicUsize::new(NO_MEMBER)).collect(),
            overflow: Overflow::new(),
            entries: AtomicU64::new(0),
            rejections: AtomicU64::new(0),
            waiters: Mutex::new(Vec::new()),
            registry,
            cpu_clock: cpu_time,
            cpu_ns: AtomicU64::new(0),
            busy_ns: AtomicU64::new(0),
            next_region: AtomicU64::new(1),
            label,
            budget,
            queued: AtomicUsize::new(0),
            policy_refusals: AtomicU64::new(0),
            cancel,
            profile: Arc::new(Profile::new(cpu_time)),
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            spill,
            extension,
            this: this.clone(),
            slot,
        });
        let tag = tag_of(&shared);
        shared.registry.shares.register(Arc::clone(&shared));
        Arena { shared, tag, priority }
    }

    pub fn max_concurrency(&self) -> usize {
        self.shared.limit
    }

    /// Workers currently executing inside the arena.
    pub fn active(&self) -> usize {
        self.shared.gate.active()
    }

    /// Times a worker entered the arena.
    pub fn entries(&self) -> u64 {
        self.shared.entries.load(Ordering::Relaxed)
    }

    /// Times a worker found the arena full and handed the job back.
    pub fn rejections(&self) -> u64 {
        self.shared.rejections.load(Ordering::Relaxed)
    }

    /// The arena's memory budget; operators reserve against it. See also
    /// [`current_memory_budget`](crate::current_memory_budget).
    pub fn memory(&self) -> MemoryBudget {
        self.shared.budget.clone()
    }

    /// The request's cancellation token.
    pub fn cancel_token(&self) -> CancelToken {
        self.shared.cancel.clone()
    }

    /// Cancels the arena's token with [`CancelReason::Requested`].
    pub fn cancel(&self) {
        self.shared.cancel.cancel_with(CancelReason::Requested);
    }

    /// Per-operator busy time, CPU time, rows and batches recorded inside this arena.
    pub fn profile(&self) -> Arc<Profile> {
        Arc::clone(&self.shared.profile)
    }

    /// The arena's spill directory, if configured.
    pub fn spill_manager(&self) -> Option<crate::spill::SpillManager> {
        self.shared.spill.clone()
    }

    /// Stable numeric id, unique per process (used as a metrics label).
    pub fn id(&self) -> u64 {
        self.shared.id
    }

    /// Everything about the arena at once: usage, configuration, state and operators.
    pub fn snapshot(&self) -> ArenaSnapshot {
        self.shared.snapshot()
    }

    /// Label given at construction, for metrics and billing records.
    pub fn label(&self) -> Option<&str> {
        self.shared.label.as_deref()
    }

    /// View of the arena as an [`ArenaPolicy`] sees it.
    pub fn handle(&self) -> ArenaHandle<'_> {
        ArenaHandle(&self.shared)
    }

    /// Weak reference that does not keep the arena alive.
    pub fn downgrade(&self) -> WeakArena {
        WeakArena(Arc::downgrade(&self.shared))
    }

    /// The extension attached with [`ArenaBuilder::extension`], if it is a `T`.
    pub fn extension<T: Any + Send + Sync>(&self) -> Option<Arc<T>> {
        Arc::clone(self.shared.extension.as_ref()?).downcast::<T>().ok()
    }

    /// True if both arenas belong to the same pool.
    pub fn same_pool(&self, other: &Arena) -> bool {
        Arc::ptr_eq(&self.shared.registry, &other.shared.registry)
    }

    /// Wall time workers spent inside the arena, summed over workers. Includes time a worker
    /// spent waiting inside the arena for its own forked work.
    pub fn busy_time(&self) -> Duration {
        Duration::from_nanos(self.shared.busy_ns.load(Ordering::Relaxed))
    }

    /// CPU time workers consumed inside the arena, summed over workers. Zero unless enabled
    /// with [`ArenaBuilder::cpu_time`].
    pub fn cpu_time(&self) -> Duration {
        Duration::from_nanos(self.shared.cpu_ns.load(Ordering::Relaxed))
    }

    /// Snapshot of the arena's meters. A worker credits its time when it leaves the arena,
    /// which can happen just after `install` returns; the totals are final once
    /// [`active`](Self::active) is zero.
    pub fn usage(&self) -> ArenaUsage {
        usage_of(&self.shared)
    }

    /// Runs `func` inside the arena without waiting for it, like [`crate::spawn`]. It counts
    /// against the arena's limit and meter. Panics go to the pool's panic handler. The job
    /// always runs, even after the arena's token fires (it may own cleanup or wake-ups);
    /// check [`current_cancel_token`] inside to skip work.
    pub fn spawn<F>(&self, func: F)
    where
        F: FnOnce() + Send + 'static,
    {
        // The job owns a strong reference, so the arena outlives the job even if every
        // `Arena` handle is dropped first.
        let shared = Arc::clone(&self.shared);
        let registry = Arc::clone(&shared.registry);
        self.shared.queued.fetch_add(1, Ordering::Relaxed);
        let job = HeapJob::new(move || {
            shared.queued.fetch_sub(1, Ordering::Relaxed);
            let _keep = shared;
            if let Err(payload) = crate::unwind::halt_unwinding(func) {
                registry.handle_panic(payload);
            }
        })
        .into_job_ref()
        .with_tag(self.tag);
        self.shared.registry.inject(job, self.priority, None);
    }

    /// Runs `op` inside the arena. Everything it forks (`join`, `scope`, parallel iterators,
    /// graphs, batches) runs on at most `max_concurrency` workers at a time.
    pub fn install<OP, R>(&self, op: OP) -> R
    where
        OP: FnOnce() -> R + Send,
        R: Send,
    {
        let shared = &*self.shared;
        let tag = self.tag;
        let current = WorkerThread::current();
        // SAFETY: non-null pointer refers to the live WorkerThread of this OS thread.
        let worker = unsafe { current.as_ref() }
            .filter(|w| std::ptr::eq(Arc::as_ptr(&w.registry), Arc::as_ptr(&shared.registry)));

        let Some(worker) = worker else {
            shared.queued.fetch_add(1, Ordering::Relaxed);
            return shared.registry.in_worker_cold_tagged(self.priority, tag, |_, _| {
                shared.queued.fetch_sub(1, Ordering::Relaxed);
                op()
            });
        };
        if same_arena(worker.isolation(), tag) {
            return op();
        }

        let permit = Cell::new(shared.try_enter(worker.index));
        if permit.get().is_none() {
            shared.waiters.lock().unwrap_or_else(PoisonError::into_inner).push(worker.index);
            worker.wait_until(&FnProbe(|| {
                if permit.get().is_none() {
                    permit.set(shared.try_enter(worker.index));
                }
                permit.get().is_some()
            }));
            shared.waiters.lock().unwrap_or_else(PoisonError::into_inner).retain(|&w| w != worker.index);
        }
        struct Leave<'a>(&'a ArenaShared, Permit);
        impl Drop for Leave<'_> {
            fn drop(&mut self) {
                self.0.leave(self.1);
            }
        }
        let _leave = Leave(shared, permit.get().expect("arena permit acquired"));
        worker.in_region(tag, op)
    }
}

fn usage_of(shared: &ArenaShared) -> ArenaUsage {
    ArenaUsage {
        cpu_time: Duration::from_nanos(shared.cpu_ns.load(Ordering::Relaxed)),
        busy_time: Duration::from_nanos(shared.busy_ns.load(Ordering::Relaxed)),
        entries: shared.entries.load(Ordering::Relaxed),
        rejections: shared.rejections.load(Ordering::Relaxed),
        policy_refusals: shared.policy_refusals.load(Ordering::Relaxed),
        memory_used: shared.budget.used(),
        memory_peak: shared.budget.peak(),
        memory_refused: shared.budget.refused(),
        cpu_clock: if !shared.cpu_clock {
            CpuClock::Disabled
        } else if THREAD_CPU_CLOCK {
            CpuClock::Thread
        } else {
            CpuClock::WallFallback
        },
    }
}

/// Usage, configuration and operators of one arena; see [`Arena::snapshot`] and
/// [`ThreadPool::arena_snapshots`](crate::ThreadPool::arena_snapshots).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ArenaSnapshot {
    pub id: u64,
    pub label: Option<String>,
    pub usage: ArenaUsage,
    pub active: usize,
    pub max_concurrency: usize,
    pub memory_limit: Option<usize>,
    pub cancelled: Option<CancelReason>,
    pub operators: Vec<crate::profile::OperatorSnapshot>,
}

/// Token of the arena the current worker runs in, if any: the request-wide token to check
/// at cancellation points.
pub fn current_cancel_token() -> Option<CancelToken> {
    let current = WorkerThread::current();
    // SAFETY: a non-null pointer refers to the live WorkerThread of this OS thread.
    let worker = unsafe { current.as_ref() }?;
    // SAFETY: the worker is inside the region of this tag, so its arena is alive.
    let arena = unsafe { from_tag(worker.isolation()) }?;
    Some(arena.cancel.clone())
}

/// Spill manager of the arena the current worker runs in, if it has one.
pub fn current_spill_manager() -> Option<crate::spill::SpillManager> {
    let current = WorkerThread::current();
    // SAFETY: a non-null pointer refers to the live WorkerThread of this OS thread.
    let worker = unsafe { current.as_ref() }?;
    // SAFETY: the worker is inside the region of this tag, so its arena is alive.
    let arena = unsafe { from_tag(worker.isolation()) }?;
    arena.spill.clone()
}

/// How an arena measures CPU time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuClock {
    /// CPU time is not measured.
    Disabled,
    /// Per-thread CPU clock (`CLOCK_THREAD_CPUTIME_ID`).
    Thread,
    /// No per-thread CPU clock on this platform; CPU time equals busy time.
    WallFallback,
}

/// Snapshot of an arena's meters; see [`Arena::usage`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct ArenaUsage {
    pub cpu_time: Duration,
    pub busy_time: Duration,
    pub entries: u64,
    pub rejections: u64,
    /// Entries refused by the pool's [`ArenaPolicy`].
    pub policy_refusals: u64,
    /// Bytes reserved against the arena's budget at snapshot time.
    pub memory_used: usize,
    /// Highest reservation total so far (not reset by [`ArenaUsage::since`]).
    pub memory_peak: usize,
    /// Reservations refused for exceeding the memory limit.
    pub memory_refused: u64,
    pub cpu_clock: CpuClock,
}

impl ArenaUsage {
    /// Meter increase since `earlier`, for per-interval billing records.
    #[must_use]
    pub fn since(&self, earlier: &ArenaUsage) -> ArenaUsage {
        ArenaUsage {
            cpu_time: self.cpu_time.saturating_sub(earlier.cpu_time),
            busy_time: self.busy_time.saturating_sub(earlier.busy_time),
            entries: self.entries.saturating_sub(earlier.entries),
            rejections: self.rejections.saturating_sub(earlier.rejections),
            policy_refusals: self.policy_refusals.saturating_sub(earlier.policy_refusals),
            memory_used: self.memory_used,
            memory_peak: self.memory_peak,
            memory_refused: self.memory_refused.saturating_sub(earlier.memory_refused),
            cpu_clock: self.cpu_clock,
        }
    }
}

/// Configures an [`Arena`]; created by [`ThreadPool::arena_builder`](crate::ThreadPool::arena_builder).
pub struct ArenaBuilder {
    registry: Arc<Registry>,
    max_concurrency: usize,
    priority: Priority,
    cpu_time: bool,
    label: Option<Arc<str>>,
    memory_limit: Option<usize>,
    memory_budget: Option<MemoryBudget>,
    cancel: Option<CancelToken>,
    timeout: Option<std::time::Duration>,
    cancel_on_memory_limit: bool,
    spill: Option<crate::spill::SpillManager>,
    extension: Option<Arc<dyn Any + Send + Sync>>,
}

impl fmt::Debug for ArenaBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ArenaBuilder")
            .field("max_concurrency", &self.max_concurrency)
            .field("priority", &self.priority)
            .field("cpu_time", &self.cpu_time)
            .field("label", &self.label)
            .field("memory_limit", &self.memory_limit)
            .field("memory_budget", &self.memory_budget.as_ref().map(MemoryBudget::limit))
            .field("timeout", &self.timeout)
            .field("cancel_on_memory_limit", &self.cancel_on_memory_limit)
            .field("extension", &self.extension.is_some())
            .finish()
    }
}

impl ArenaBuilder {
    pub(crate) fn new(registry: Arc<Registry>, max_concurrency: usize) -> Self {
        ArenaBuilder {
            registry,
            max_concurrency,
            priority: Priority::Normal,
            cpu_time: false,
            label: None,
            memory_limit: None,
            memory_budget: None,
            cancel: None,
            timeout: None,
            cancel_on_memory_limit: false,
            spill: None,
            extension: None,
        }
    }

    /// Maximum workers executing inside the arena at once; clamped to `1..=num_threads`.
    #[must_use]
    pub fn max_concurrency(mut self, max_concurrency: usize) -> Self {
        self.max_concurrency = max_concurrency;
        self
    }

    /// Priority lane for work entering the arena from outside the pool.
    #[must_use]
    pub fn priority(mut self, priority: Priority) -> Self {
        self.priority = priority;
        self
    }

    /// Measures CPU time with the per-thread CPU clock. Costs two clock reads (about 250 ns
    /// each on Linux) every time a worker enters or leaves the arena.
    #[must_use]
    pub fn cpu_time(mut self, enabled: bool) -> Self {
        self.cpu_time = enabled;
        self
    }

    /// Label reported by [`Arena::label`], such as a tenant or query id. At most 128 bytes of
    /// printable ASCII; anything else is rejected.
    ///
    /// # Errors
    /// [`ArenaLabelError`] if the label is empty, too long or not printable ASCII.
    pub fn label(mut self, label: &str) -> Result<Self, ArenaLabelError> {
        if label.is_empty() || label.len() > MAX_LABEL_LEN || !label.bytes().all(|b| b.is_ascii_graphic() || b == b' ')
        {
            return Err(ArenaLabelError);
        }
        self.label = Some(Arc::from(label));
        Ok(self)
    }

    /// Hard memory limit for reservations made against the arena's [`MemoryBudget`].
    #[must_use]
    pub fn memory_limit(mut self, bytes: usize) -> Self {
        self.memory_limit = Some(bytes);
        self
    }

    /// Uses `budget` (for example one made with [`MemoryBudget::child_of`]) instead of a new
    /// one; takes precedence over [`memory_limit`](Self::memory_limit).
    #[must_use]
    pub fn memory_budget(mut self, budget: MemoryBudget) -> Self {
        self.memory_budget = Some(budget);
        self
    }

    /// Attaches data for the pool's [`ArenaPolicy`] or other extensions; read it back with
    /// [`Arena::extension`], [`ArenaHandle::extension`] or [`current_arena_extension`].
    #[must_use]
    pub fn extension(mut self, extension: Arc<dyn Any + Send + Sync>) -> Self {
        self.extension = Some(extension);
        self
    }

    /// Worker threads of the pool the arena will run on.
    pub fn pool_threads(&self) -> usize {
        self.registry.num_threads()
    }

    /// True if the arena will be built on the same pool as `arena`.
    pub fn same_pool(&self, arena: &Arena) -> bool {
        Arc::ptr_eq(&self.registry, &arena.shared.registry)
    }

    /// Token for the request this arena serves (default: a new one). Cancelling it stops every
    /// kernel, operator or pipeline that checks it; see
    /// [`current_cancel_token`].
    #[must_use]
    pub fn cancel_token(mut self, token: CancelToken) -> Self {
        self.cancel = Some(token);
        self
    }

    /// Cancels the arena's token `timeout` after the arena is built.
    #[must_use]
    pub fn timeout(mut self, timeout: std::time::Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }

    /// Cancels the arena's token with [`CancelReason::MemoryLimit`] the first time its memory
    /// budget refuses a reservation, stopping the whole request instead of only the operator.
    #[must_use]
    pub fn cancel_on_memory_limit(mut self, enabled: bool) -> Self {
        self.cancel_on_memory_limit = enabled;
        self
    }

    /// Spill directory for operators running in the arena; see [`current_spill_manager`].
    #[must_use]
    pub fn spill(mut self, manager: crate::spill::SpillManager) -> Self {
        self.spill = Some(manager);
        self
    }

    pub fn build(self) -> Arena {
        Arena::from_builder(self)
    }
}

const MAX_LABEL_LEN: usize = 128;

/// Returned by [`ArenaBuilder::label`] for an empty, overlong or non-printable label.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArenaLabelError;

impl fmt::Display for ArenaLabelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "arena label must be 1 to {MAX_LABEL_LEN} bytes of printable ASCII")
    }
}

impl std::error::Error for ArenaLabelError {}

/// Exhaustive interleaving check of the overflow hand-off: a job rejected while the last
/// member leaves must end up re-homed, never stranded in the overflow queue.
/// Run with `RUSTFLAGS="--cfg loom" cargo test -p simulta-core --release --lib loom`.
#[cfg(all(test, loom))]
mod loom_tests {
    use loom::sync::Arc;
    use loom::sync::atomic::{AtomicUsize, Ordering};

    use super::Gate;

    use super::{ARENA_BITS, Overflow, Tagged};

    /// A job in the model is just its region tag.
    struct Job(u64);

    impl Tagged for Job {
        fn region(&self) -> u64 {
            self.0
        }
    }

    fn region(id: u64) -> u64 {
        1 | (id << ARENA_BITS)
    }

    struct Model {
        gate: Gate,
        overflow: Overflow<Job>,
        rehomed: AtomicUsize,
        taken: AtomicUsize,
    }

    impl Model {
        fn new() -> Arc<Self> {
            Arc::new(Model {
                gate: Gate::new(1),
                overflow: Overflow::new(),
                rehomed: AtomicUsize::new(0),
                taken: AtomicUsize::new(0),
            })
        }

        fn rehome(&self) {
            let n = self.overflow.drain().len();
            self.rehomed.fetch_add(n, Ordering::Relaxed);
        }

        /// `ArenaShared::leave`.
        fn leave(&self) {
            self.gate.release();
            if !self.overflow.is_empty() {
                self.rehome();
            }
        }

        /// `ArenaShared::reject` while no permit is free.
        fn reject(&self, job: Job) {
            self.overflow.push(job);
            if self.gate.has_capacity() {
                self.rehome();
            }
        }

        fn assert_settled(&self, jobs: usize) {
            assert!(self.overflow.is_empty(), "job stranded in overflow");
            assert!(self.overflow.drain().is_empty());
            let handled = self.rehomed.load(Ordering::Relaxed) + self.taken.load(Ordering::Relaxed);
            assert_eq!(handled, jobs, "every job handed on exactly once");
        }
    }

    /// The last member leaves while a job is rejected: the job is re-homed, never stranded.
    #[test]
    fn rejected_job_is_never_stranded() {
        loom::model(|| {
            let model = Model::new();
            assert!(model.gate.try_acquire());
            let member = {
                let model = Arc::clone(&model);
                loom::thread::spawn(move || model.leave())
            };
            let rejector = {
                let model = Arc::clone(&model);
                loom::thread::spawn(move || model.reject(Job(region(0))))
            };
            member.join().unwrap();
            rejector.join().unwrap();
            model.assert_settled(1);
        });
    }

    /// Two jobs of regions in different shards rejected while the last member leaves. Three
    /// threads with lock-heavy steps are too many interleavings to explore exhaustively, so the
    /// search is bounded to 5 preemptions per execution (loom's recommended practice).
    #[test]
    fn rejections_on_two_shards_are_never_stranded() {
        let mut builder = loom::model::Builder::new();
        builder.preemption_bound = Some(5);
        builder.check(|| {
            let model = Model::new();
            assert!(model.gate.try_acquire());
            let threads: Vec<_> = [None, Some(0), Some(1)]
                .into_iter()
                .map(|job| {
                    let model = Arc::clone(&model);
                    loom::thread::spawn(move || match job {
                        None => model.leave(),
                        Some(id) => model.reject(Job(region(id))),
                    })
                })
                .collect();
            for thread in threads {
                thread.join().unwrap();
            }
            model.assert_settled(2);
        });
    }

    /// A member searching its region takes the job while another member leaves: the job is
    /// taken or re-homed exactly once, and the total never underflows.
    #[test]
    fn take_and_rehome_hand_each_job_on_once() {
        loom::model(|| {
            let model = Model::new();
            assert!(model.gate.try_acquire());
            let tag = region(3);
            let searcher = {
                let model = Arc::clone(&model);
                loom::thread::spawn(move || {
                    if model.overflow.take(tag).is_some() {
                        model.taken.fetch_add(1, Ordering::Relaxed);
                    }
                })
            };
            let member = {
                let model = Arc::clone(&model);
                loom::thread::spawn(move || model.leave())
            };
            model.reject(Job(tag));
            searcher.join().unwrap();
            member.join().unwrap();
            assert!(model.overflow.len_relaxed() <= 1, "pending underflowed");
            model.assert_settled(1);
        });
    }

    #[test]
    fn permits_never_exceed_the_limit() {
        loom::model(|| {
            let gate = Arc::new(Gate::new(1));
            let inside = Arc::new(AtomicUsize::new(0));
            let handles: Vec<_> = (0..2)
                .map(|_| {
                    let (gate, inside) = (Arc::clone(&gate), Arc::clone(&inside));
                    loom::thread::spawn(move || {
                        if gate.try_acquire() {
                            let now = inside.fetch_add(1, Ordering::SeqCst) + 1;
                            assert!(now <= 1);
                            inside.fetch_sub(1, Ordering::SeqCst);
                            gate.release();
                        }
                    })
                })
                .collect();
            for h in handles {
                h.join().unwrap();
            }
            assert_eq!(gate.active(), 0);
        });
    }
}

#[cfg(all(test, not(loom)))]
mod table_tests {
    use super::*;

    #[test]
    fn locate_covers_every_slot_once() {
        let mut expected = (0usize, 0usize);
        for index in 0..10_000u32 {
            assert_eq!(locate(index), expected, "slot {index}");
            expected.1 += 1;
            if expected.1 == 1 << expected.0 {
                expected = (expected.0 + 1, 0);
            }
        }
        assert_eq!(locate((SLOT_MASK - 1) as u32).0, TABLE_SEGMENTS - 1);
    }

    #[test]
    fn freed_slot_stops_resolving_and_reuse_gets_new_generation() {
        let table = ArenaTable {
            segments: [const { OnceLock::new() }; TABLE_SEGMENTS],
            alloc: Mutex::new(SlotAlloc { free: Vec::new(), next: 0 }),
        };
        let first = std::ptr::dangling::<ArenaShared>();
        let index = table.acquire();
        let tag = table.publish(index, first);
        assert_eq!(tag & 1, 1);
        assert_eq!(tag >> ARENA_BITS, 0);
        assert_eq!(table.get(tag), Some(first));
        assert_eq!(table.get(tag & !1), None);

        table.release(index);
        assert_eq!(table.get(tag), None);

        let reused = table.acquire();
        assert_eq!(reused, index);
        let second = table.publish(reused, first);
        assert_ne!(second, tag);
        assert_eq!(table.get(tag), None, "stale generation must not resolve");
        assert_eq!(table.get(second), Some(first));
        // Region ids above ARENA_BITS do not affect resolution.
        assert_eq!(table.get(second | (7 << ARENA_BITS)), Some(first));
    }

    #[test]
    fn regions_spread_over_shards() {
        let base = 1u64;
        let shards: std::collections::HashSet<usize> =
            (1..=OVERFLOW_SHARDS as u64).map(|id| shard_of(base | (id << ARENA_BITS))).collect();
        assert_eq!(shards.len(), OVERFLOW_SHARDS);
    }
}
