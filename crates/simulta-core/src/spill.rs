// File: simulta/crates/simulta-core/src/spill.rs
//! Temporary files for operators that spill to disk when their memory budget is exhausted.
//!
//! A [`SpillManager`] owns a private directory (created with owner-only permissions on Unix,
//! removed when the manager is dropped), hands out uniquely named spill files, enforces an
//! optional disk quota and counts what was spilled. A spill file is deleted when its last
//! handle (writer, reader or [`SharedSpillFile`]) is dropped, so a failed or cancelled query
//! leaves nothing behind.
//!
//! A manager made with [`SpillManager::with_cipher`] seals every file through a
//! [`SpillCipher`] (an authenticated cipher supplied by an extension crate). Files are then
//! written as frames of up to 64 KiB; each frame is sealed with its file number and position,
//! and a closing frame marks the end, so a frame that was modified, reordered, moved to
//! another file or cut off is reported as `InvalidData` or `UnexpectedEof` instead of being
//! read back.
//!
//! Quotas nest: [`SpillManager::child`] makes a manager (one per query, say) whose directory
//! sits inside its parent's (one per project) and whose bytes count against both quotas. A
//! child of an encrypting manager gets a fresh key from [`SpillCipher::fresh`].
//!
//! Two kinds of file:
//! - [`SpillFile`]: written once, then turned into a single [`SpillReader`].
//! - [`SharedSpillFile`]: one [`SpillWriter`] and any number of readers, which may read while
//!   the writer is still appending (they see every byte up to the writer's last `flush`).

use std::fmt;
use std::fs::{File, OpenOptions};
use std::io::{self, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Largest plaintext frame of an encrypted file.
const FRAME_PLAINTEXT: usize = 64 * 1024;
/// Frame header: little-endian `u32` plaintext length with the closing-frame flag in bit 31.
const HEADER_LEN: usize = 4;
const TAG_LEN: usize = 16;
const LAST_FRAME: u32 = 1 << 31;
/// Buffer of an unencrypted writer.
const PLAIN_BUFFER: usize = 64 * 1024;

/// Authenticated encryption of spill frames.
///
/// `file` and `frame` are unique per sealed frame under one manager (file number, frame
/// number within the file), so an implementation can build its nonce from them; `header` is
/// associated data that must be authenticated with the frame.
pub trait SpillCipher: Send + Sync + 'static {
    /// Encrypts `data` in place and returns the 16-byte authentication tag.
    ///
    /// # Errors
    /// If encryption fails.
    fn seal(&self, file: u64, frame: u64, header: &[u8], data: &mut [u8]) -> io::Result<[u8; 16]>;

    /// Verifies `tag` and decrypts `data` in place.
    ///
    /// # Errors
    /// `InvalidData` if authentication fails.
    fn open(&self, file: u64, frame: u64, header: &[u8], data: &mut [u8], tag: &[u8]) -> io::Result<()>;

    /// A cipher of the same kind under a new random key, for [`SpillManager::child`].
    ///
    /// # Errors
    /// If no key can be generated.
    fn fresh(&self) -> io::Result<Arc<dyn SpillCipher>>;
}

type Sealer = Arc<dyn SpillCipher>;

struct Inner {
    dir: PathBuf,
    limit: Option<u64>,
    used: AtomicU64,
    peak: AtomicU64,
    spilled: AtomicU64,
    files: AtomicU64,
    sealer: Option<Sealer>,
    /// Enclosing manager: every byte reserved here is reserved there too. Kept alive by the
    /// child, so the parent's directory outlives the child's.
    parent: Option<Arc<Inner>>,
}

impl Drop for Inner {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

impl Inner {
    /// Reserves here and in every enclosing manager; nothing is held if any quota refuses.
    fn reserve(&self, bytes: u64) -> io::Result<()> {
        self.reserve_local(bytes)?;
        if let Some(parent) = &self.parent
            && let Err(e) = parent.reserve(bytes)
        {
            self.release_local(bytes);
            // A refused write spilled nothing.
            self.spilled.fetch_sub(bytes, Ordering::Relaxed);
            return Err(e);
        }
        // Peaks are recorded once every level has accepted.
        self.peak.fetch_max(self.used.load(Ordering::Relaxed), Ordering::Relaxed);
        Ok(())
    }

    fn release(&self, bytes: u64) {
        self.release_local(bytes);
        if let Some(parent) = &self.parent {
            parent.release(bytes);
        }
    }

    fn reserve_local(&self, bytes: u64) -> io::Result<()> {
        let mut used = self.used.load(Ordering::Relaxed);
        loop {
            let next = used.saturating_add(bytes);
            if self.limit.is_some_and(|limit| next > limit) {
                return Err(io::Error::new(
                    io::ErrorKind::StorageFull,
                    format!("spill quota exceeded: {next} of {} bytes", self.limit.unwrap_or(0)),
                ));
            }
            match self.used.compare_exchange_weak(used, next, Ordering::AcqRel, Ordering::Relaxed) {
                Ok(_) => {
                    self.spilled.fetch_add(bytes, Ordering::Relaxed);
                    return Ok(());
                }
                Err(actual) => used = actual,
            }
        }
    }

    fn release_local(&self, bytes: u64) {
        let mut used = self.used.load(Ordering::Relaxed);
        loop {
            match self.used.compare_exchange_weak(used, used.saturating_sub(bytes), Ordering::AcqRel, Ordering::Relaxed)
            {
                Ok(_) => return,
                Err(actual) => used = actual,
            }
        }
    }
}

/// Private spill directory with an optional disk quota. Cloning shares it; the directory is
/// removed when the last clone and the last open spill file are gone.
#[derive(Clone)]
pub struct SpillManager {
    inner: Arc<Inner>,
}

impl fmt::Debug for SpillManager {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SpillManager")
            .field("dir", &self.inner.dir)
            .field("limit", &self.inner.limit)
            .field("used", &self.used_bytes())
            .field("encrypted", &self.is_encrypted())
            .finish()
    }
}

impl SpillManager {
    /// Creates a fresh directory inside `parent` (which must exist).
    ///
    /// # Errors
    /// If the directory cannot be created.
    pub fn new(parent: impl AsRef<Path>, disk_limit: Option<u64>) -> io::Result<Self> {
        Self::create_in(parent.as_ref(), disk_limit, None, None)
    }

    /// A manager nested in this one, for one query of a project, say: its directory is inside
    /// this manager's, its bytes count against both quotas (a write that would pass either
    /// fails with `StorageFull`), and this manager's counters include the child's. If this
    /// manager has a cipher, the child gets [`SpillCipher::fresh`] of it: its own key.
    ///
    /// # Errors
    /// If the directory cannot be created or the cipher cannot make a new key.
    pub fn child(&self, disk_limit: Option<u64>) -> io::Result<Self> {
        let sealer = self.inner.sealer.as_ref().map(|cipher| cipher.fresh()).transpose()?;
        Self::create_in(&self.inner.dir, disk_limit, sealer, Some(Arc::clone(&self.inner)))
    }

    /// True if this manager was made with [`child`](Self::child).
    pub fn has_parent(&self) -> bool {
        self.inner.parent.is_some()
    }

    /// A manager under the system temporary directory.
    ///
    /// # Errors
    /// If the directory cannot be created.
    pub fn temp(disk_limit: Option<u64>) -> io::Result<Self> {
        Self::new(std::env::temp_dir(), disk_limit)
    }

    /// Like [`new`](Self::new), with every file sealed by `cipher`. The quota counts sealed
    /// bytes on disk (20 bytes of overhead per 64 KiB frame).
    ///
    /// # Errors
    /// If the directory cannot be created.
    pub fn with_cipher(
        parent: impl AsRef<Path>,
        disk_limit: Option<u64>,
        cipher: Arc<dyn SpillCipher>,
    ) -> io::Result<Self> {
        Self::create_in(parent.as_ref(), disk_limit, Some(cipher), None)
    }

    fn create_in(
        parent: &Path,
        disk_limit: Option<u64>,
        sealer: Option<Sealer>,
        enclosing: Option<Arc<Inner>>,
    ) -> io::Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let nonce =
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
        let mut sealer = sealer;
        for attempt in 0..16u64 {
            let name = format!(
                "simulta-spill-{}-{}-{:x}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed),
                nonce.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(attempt)
            );
            let dir = parent.join(name);
            match create_private_dir(&dir) {
                Ok(()) => {
                    return Ok(SpillManager {
                        inner: Arc::new(Inner {
                            dir,
                            limit: disk_limit,
                            used: AtomicU64::new(0),
                            peak: AtomicU64::new(0),
                            spilled: AtomicU64::new(0),
                            files: AtomicU64::new(0),
                            sealer: sealer.take(),
                            parent: enclosing.clone(),
                        }),
                    });
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        }
        Err(io::Error::new(io::ErrorKind::AlreadyExists, "no free spill directory name"))
    }

    pub fn dir(&self) -> &Path {
        &self.inner.dir
    }

    /// True if files are sealed by a cipher (see [`with_cipher`](Self::with_cipher)).
    pub fn is_encrypted(&self) -> bool {
        self.inner.sealer.is_some()
    }

    /// Bytes currently on disk in live spill files (including buffered bytes not yet written),
    /// child managers included.
    pub fn used_bytes(&self) -> u64 {
        self.inner.used.load(Ordering::Relaxed)
    }

    pub fn peak_bytes(&self) -> u64 {
        self.inner.peak.load(Ordering::Relaxed)
    }

    /// Bytes written to spill files over the manager's lifetime.
    pub fn spilled_bytes(&self) -> u64 {
        self.inner.spilled.load(Ordering::Relaxed)
    }

    /// Spill files created over the manager's lifetime.
    pub fn files_created(&self) -> u64 {
        self.inner.files.load(Ordering::Relaxed)
    }

    /// A new empty spill file. `purpose` (letters, digits, `-`, `_`; truncated to 32) only
    /// labels the file name.
    ///
    /// # Errors
    /// If the file cannot be created.
    pub fn create(&self, purpose: &str) -> io::Result<SpillFile> {
        let file = self.create_shared(purpose)?;
        let writer = file.writer()?;
        Ok(SpillFile { writer, file })
    }

    /// A new empty spill file that can be read several times, and while it is being written.
    ///
    /// # Errors
    /// If the file cannot be created.
    pub fn create_shared(&self, purpose: &str) -> io::Result<SharedSpillFile> {
        let label: String =
            purpose.chars().filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_')).take(32).collect();
        let id = self.inner.files.fetch_add(1, Ordering::Relaxed);
        let path = self.inner.dir.join(format!("{id:08}-{}.spill", if label.is_empty() { "data" } else { &label }));
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let file = options.open(&path)?;
        Ok(SharedSpillFile {
            state: Arc::new(FileState {
                path,
                id,
                size: AtomicU64::new(0),
                finished: AtomicBool::new(false),
                handle: std::sync::Mutex::new(Some(file)),
                manager: Arc::clone(&self.inner),
            }),
        })
    }
}

fn create_private_dir(dir: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        std::fs::DirBuilder::new().mode(0o700).create(dir)
    }
    #[cfg(not(unix))]
    {
        std::fs::DirBuilder::new().create(dir)
    }
}

/// One spill file on disk; deleted (and its bytes returned to the quota) with its last handle.
struct FileState {
    path: PathBuf,
    /// Unique within the manager; part of every frame nonce.
    id: u64,
    /// Bytes reserved against the quota for this file.
    size: AtomicU64,
    /// Set once the writer has written everything (and the closing frame, if encrypted).
    finished: AtomicBool,
    /// Write handle until a writer takes it.
    handle: std::sync::Mutex<Option<File>>,
    manager: Arc<Inner>,
}

impl Drop for FileState {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
        self.manager.release(self.size.load(Ordering::Relaxed));
    }
}

impl FileState {
    fn reserve(&self, bytes: u64) -> io::Result<()> {
        self.manager.reserve(bytes)?;
        self.size.fetch_add(bytes, Ordering::Relaxed);
        Ok(())
    }

    fn unreserve(&self, bytes: u64) {
        self.manager.release(bytes);
        self.size.fetch_sub(bytes, Ordering::Relaxed);
    }
}

/// A spill file with one writer and any number of readers. Cloning shares the file.
#[derive(Clone)]
pub struct SharedSpillFile {
    state: Arc<FileState>,
}

impl fmt::Debug for SharedSpillFile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedSpillFile")
            .field("path", &self.state.path)
            .field("size", &self.size())
            .field("finished", &self.is_finished())
            .finish()
    }
}

impl SharedSpillFile {
    pub fn path(&self) -> &Path {
        &self.state.path
    }

    /// Bytes this file holds against the quota (encrypted size, including buffered bytes).
    pub fn size(&self) -> u64 {
        self.state.size.load(Ordering::Relaxed)
    }

    /// True once the writer has been finished.
    pub fn is_finished(&self) -> bool {
        self.state.finished.load(Ordering::Acquire)
    }

    /// The file's only writer.
    ///
    /// # Errors
    /// `AlreadyExists` if a writer was already taken.
    pub fn writer(&self) -> io::Result<SpillWriter> {
        let file = self
            .state
            .handle
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
            .ok_or_else(|| io::Error::new(io::ErrorKind::AlreadyExists, "spill file writer already taken"))?;
        let capacity = if self.state.manager.sealer.is_some() { FRAME_PLAINTEXT } else { PLAIN_BUFFER };
        Ok(SpillWriter {
            file: Some(file),
            buffer: Vec::with_capacity(capacity),
            state: Arc::clone(&self.state),
            frame: 0,
            finished: false,
        })
    }

    /// A reader from the start of the file. While the writer is still open, the reader ends
    /// at the writer's last `flush`; once the writer is finished it reads everything.
    ///
    /// # Errors
    /// If the file cannot be opened.
    pub fn open(&self) -> io::Result<SpillReader> {
        let file = File::open(&self.state.path)?;
        let kind = if self.state.manager.sealer.is_some() {
            ReaderKind::Sealed { file, frame: 0, plain: Vec::new(), pos: 0, offset: 0, ended: false }
        } else {
            ReaderKind::Plain(BufReader::new(file))
        };
        Ok(SpillReader { kind, state: Arc::clone(&self.state) })
    }
}

/// Appends to a [`SharedSpillFile`]. Data reaches the file (and readers) on `flush`, when the
/// buffer fills, and on [`finish`](Self::finish). Writes past the quota fail with
/// `StorageFull`.
pub struct SpillWriter {
    file: Option<File>,
    /// Unwritten bytes (plaintext of the next frame, if encrypted).
    buffer: Vec<u8>,
    state: Arc<FileState>,
    frame: u64,
    finished: bool,
}

impl fmt::Debug for SpillWriter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SpillWriter").field("path", &self.state.path).field("finished", &self.finished).finish()
    }
}

impl SpillWriter {
    /// Writes the buffer out as one frame (or as raw bytes), `last` marking the closing frame.
    fn emit(&mut self, last: bool) -> io::Result<()> {
        let Some(file) = self.file.as_mut() else {
            return Err(io::Error::other("spill writer is finished"));
        };
        let Some(sealer) = self.state.manager.sealer.as_ref() else {
            file.write_all(&self.buffer)?;
            self.buffer.clear();
            return Ok(());
        };
        if self.buffer.is_empty() && !last {
            return Ok(());
        }
        let length = u32::try_from(self.buffer.len()).map_err(|_| io::Error::other("spill frame too large"))?;
        let header = (length | if last { LAST_FRAME } else { 0 }).to_le_bytes();
        // Header and tag are new bytes on disk; the payload was reserved when it was buffered.
        self.state.reserve((HEADER_LEN + TAG_LEN) as u64)?;
        let tag = sealer.seal(self.state.id, self.frame, &header, &mut self.buffer)?;
        let mut out = Vec::with_capacity(HEADER_LEN + self.buffer.len() + TAG_LEN);
        out.extend_from_slice(&header);
        out.extend_from_slice(&self.buffer);
        out.extend_from_slice(&tag);
        self.buffer.clear();
        file.write_all(&out)?;
        self.frame += 1;
        Ok(())
    }

    /// Writes everything out, closes the file for writing and lets readers see its end.
    ///
    /// # Errors
    /// If writing fails or the quota is exceeded.
    pub fn finish(&mut self) -> io::Result<()> {
        if self.finished {
            return Ok(());
        }
        self.emit(false)?;
        if self.state.manager.sealer.is_some() {
            self.emit(true)?;
        }
        if let Some(file) = self.file.take() {
            drop(file);
        }
        self.finished = true;
        self.state.finished.store(true, Ordering::Release);
        Ok(())
    }

    /// Bytes accepted so far that are not on disk yet.
    pub fn buffered(&self) -> usize {
        self.buffer.len()
    }
}

impl Write for SpillWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.finished {
            return Err(io::Error::other("spill writer is finished"));
        }
        let capacity = self.buffer.capacity().max(1);
        let n = buf.len().min(capacity - self.buffer.len());
        if n == 0 && !buf.is_empty() {
            self.emit(false)?;
            return self.write(buf);
        }
        self.state.reserve(n as u64)?;
        self.buffer.extend_from_slice(&buf[..n]);
        if self.buffer.len() == capacity {
            self.emit(false)?;
        }
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        if self.finished {
            return Ok(());
        }
        self.emit(false)?;
        self.file.as_mut().map_or(Ok(()), Write::flush)
    }
}

impl Drop for SpillWriter {
    fn drop(&mut self) {
        // Readers of an abandoned writer see what was flushed; the rest is discarded.
        let pending = self.buffer.len() as u64;
        if !self.finished && pending > 0 {
            self.state.unreserve(pending);
        }
    }
}

/// A spill file being written, read back once with [`into_reader`](Self::into_reader).
pub struct SpillFile {
    writer: SpillWriter,
    file: SharedSpillFile,
}

impl fmt::Debug for SpillFile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SpillFile").field("path", &self.file.path()).field("size", &self.size()).finish()
    }
}

impl SpillFile {
    pub fn path(&self) -> &Path {
        self.file.path()
    }

    /// Bytes held against the quota so far (written plus buffered, with encryption overhead).
    pub fn size(&self) -> u64 {
        self.file.size()
    }

    /// Finishes writing and reads the file from the start.
    ///
    /// # Errors
    /// If finishing or opening the file fails.
    pub fn into_reader(self) -> io::Result<SpillReader> {
        let SpillFile { mut writer, file } = self;
        writer.finish()?;
        file.open()
    }

    /// The underlying shared file, for additional readers.
    pub fn shared(&self) -> &SharedSpillFile {
        &self.file
    }
}

impl Write for SpillFile {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.writer.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.writer.flush()
    }
}

enum ReaderKind {
    Plain(BufReader<File>),
    Sealed {
        file: File,
        frame: u64,
        /// Decrypted payload of the current frame and the read position in it.
        plain: Vec<u8>,
        pos: usize,
        /// File offset of the next frame.
        offset: u64,
        ended: bool,
    },
}

/// Reads a spill file. Encrypted frames are authenticated before any of their bytes are
/// returned; a modified, reordered or truncated file yields `InvalidData` or `UnexpectedEof`.
pub struct SpillReader {
    kind: ReaderKind,
    state: Arc<FileState>,
}

impl fmt::Debug for SpillReader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SpillReader").field("path", &self.state.path).finish()
    }
}

/// Reads until `buf` is full or the end of the file; returns the bytes read.
fn read_up_to(file: &mut File, buf: &mut [u8]) -> io::Result<usize> {
    let mut filled = 0;
    while filled < buf.len() {
        match file.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(filled)
}

impl SpillReader {
    /// Loads the next sealed frame. `Ok(false)` means no complete frame is on disk yet (the
    /// writer is still open) or the closing frame was reached.
    fn next_frame(&mut self) -> io::Result<bool> {
        use std::io::{Seek, SeekFrom};
        let ReaderKind::Sealed { file, frame, plain, pos, offset, ended } = &mut self.kind else {
            return Ok(false);
        };
        if *ended {
            return Ok(false);
        }
        let sealer = self.state.manager.sealer.as_ref().expect("sealed reader on an encrypted manager");
        // Read before looking at the file: if the writer had already finished, a short frame
        // can only mean the file was cut.
        let finished = self.state.finished.load(Ordering::Acquire);
        let incomplete = |file: &mut File, offset: u64| -> io::Result<bool> {
            file.seek(SeekFrom::Start(offset))?;
            if finished {
                Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "spill file ends inside a frame or before its end mark",
                ))
            } else {
                Ok(false)
            }
        };
        let mut header = [0u8; HEADER_LEN];
        if read_up_to(file, &mut header)? < HEADER_LEN {
            return incomplete(file, *offset);
        }
        let word = u32::from_le_bytes(header);
        let last = word & LAST_FRAME != 0;
        let length = (word & !LAST_FRAME) as usize;
        if length > FRAME_PLAINTEXT || (last && length != 0) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "spill frame header is corrupt"));
        }
        plain.resize(length + TAG_LEN, 0);
        if read_up_to(file, plain)? < length + TAG_LEN {
            return incomplete(file, *offset);
        }
        let (data, tag) = plain.split_at_mut(length);
        sealer.open(self.state.id, *frame, &header, data, tag)?;
        plain.truncate(length);
        *pos = 0;
        *frame += 1;
        *offset += (HEADER_LEN + length + TAG_LEN) as u64;
        if last {
            *ended = true;
            return Ok(false);
        }
        Ok(true)
    }
}

impl Read for SpillReader {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        loop {
            match &mut self.kind {
                ReaderKind::Plain(reader) => return reader.read(out),
                ReaderKind::Sealed { plain, pos, .. } => {
                    if *pos < plain.len() {
                        let n = out.len().min(plain.len() - *pos);
                        out[..n].copy_from_slice(&plain[*pos..*pos + n]);
                        *pos += n;
                        return Ok(n);
                    }
                }
            }
            if !self.next_frame()? {
                return Ok(0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_shared_file_reads_while_writing() {
        let manager = SpillManager::temp(None).expect("dir");
        let file = manager.create_shared("tail").expect("file");
        let mut writer = file.writer().expect("writer");
        assert!(file.writer().is_err(), "only one writer");
        writer.write_all(b"abc").expect("write");
        writer.flush().expect("flush");
        let mut first = Vec::new();
        file.open().expect("open").read_to_end(&mut first).expect("read");
        assert_eq!(first, b"abc");
        writer.write_all(b"def").expect("write");
        writer.finish().expect("finish");
        let mut all = Vec::new();
        file.open().expect("open").read_to_end(&mut all).expect("read");
        assert_eq!(all, b"abcdef");
    }

    #[test]
    fn child_quota_counts_against_the_parent() {
        let project = SpillManager::temp(Some(1_000)).expect("dir");
        let q1 = project.child(Some(800)).expect("child");
        let q2 = project.child(None).expect("child");
        assert!(q1.has_parent() && q1.dir().starts_with(project.dir()));
        let mut a = q1.create("a").expect("file");
        a.write_all(&[1; 600]).expect("within both quotas");
        assert_eq!(project.used_bytes(), 600);
        let mut b = q2.create("b").expect("file");
        let err = b.write_all(&[2; 500]).expect_err("project quota");
        assert_eq!(err.kind(), io::ErrorKind::StorageFull);
        assert_eq!(q2.used_bytes(), 0, "a refused write holds nothing");
        assert_eq!(project.used_bytes(), 600);
        assert!(a.write_all(&[1; 300]).is_err(), "own quota of 800");
        b.write_all(&[2; 300]).expect("fits now");
        assert_eq!(project.spilled_bytes(), 900);
        assert_eq!(project.peak_bytes(), 900, "refused writes never count toward the peak");
        assert_eq!(q2.peak_bytes(), 300);
        drop(a);
        drop(b);
        assert_eq!(project.used_bytes(), 0);
        let child_dir = q1.dir().to_path_buf();
        drop(q1);
        assert!(!child_dir.exists(), "a child's directory goes with it");
        assert!(project.dir().exists());
    }

    /// Sealed-file tests run against this toy cipher (keyed XOR stream plus a keyed FNV tag),
    /// which is enough to exercise framing, nonces and tamper detection; real ciphers live in
    /// extension crates.
    mod sealed {
        use super::*;

        struct TestCipher(u64);

        static NEXT_KEY: AtomicU64 = AtomicU64::new(0x5EED);

        fn mix(mut z: u64) -> u64 {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        impl TestCipher {
            fn stream(&self, file: u64, frame: u64, data: &mut [u8]) {
                for (i, chunk) in data.chunks_mut(8).enumerate() {
                    let ks = mix(self.0 ^ mix(file) ^ mix(frame.wrapping_add(1) << 20) ^ i as u64).to_le_bytes();
                    for (b, k) in chunk.iter_mut().zip(ks) {
                        *b ^= k;
                    }
                }
            }

            fn tag(&self, file: u64, frame: u64, header: &[u8], data: &[u8]) -> [u8; 16] {
                let mut a = 0xCBF2_9CE4_8422_2325u64 ^ self.0 ^ mix(file) ^ mix(!frame);
                let mut b = mix(a);
                for &byte in header.iter().chain(data) {
                    a = (a ^ u64::from(byte)).wrapping_mul(0x0100_0000_01B3);
                    b = mix(b ^ a);
                }
                let mut out = [0u8; 16];
                out[..8].copy_from_slice(&a.to_le_bytes());
                out[8..].copy_from_slice(&b.to_le_bytes());
                out
            }
        }

        impl SpillCipher for TestCipher {
            fn seal(&self, file: u64, frame: u64, header: &[u8], data: &mut [u8]) -> io::Result<[u8; 16]> {
                self.stream(file, frame, data);
                Ok(self.tag(file, frame, header, data))
            }

            fn open(&self, file: u64, frame: u64, header: &[u8], data: &mut [u8], tag: &[u8]) -> io::Result<()> {
                if self.tag(file, frame, header, data) != tag {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "spill frame failed authentication"));
                }
                self.stream(file, frame, data);
                Ok(())
            }

            fn fresh(&self) -> io::Result<Arc<dyn SpillCipher>> {
                Ok(Arc::new(TestCipher(mix(NEXT_KEY.fetch_add(1, Ordering::Relaxed)))))
            }
        }

        fn temp_sealed() -> SpillManager {
            let key = mix(NEXT_KEY.fetch_add(1, Ordering::Relaxed));
            SpillManager::with_cipher(std::env::temp_dir(), None, Arc::new(TestCipher(key))).expect("dir")
        }

        /// Multi-frame payloads natively; small ones under Miri.
        fn payload(len: usize) -> Vec<u8> {
            let len = if cfg!(miri) { len.min(3_000) } else { len };
            (0..len).map(|i| (i * 31 % 251) as u8).collect()
        }

        #[test]
        fn round_trip_is_not_plaintext_on_disk() {
            let manager = temp_sealed();
            assert!(manager.is_encrypted());
            let data = payload(200_000);
            let mut file = manager.create("sealed").expect("file");
            file.write_all(&data).expect("write");
            let path = file.path().to_path_buf();
            let mut reader = file.into_reader().expect("reader");
            let raw = std::fs::read(&path).expect("raw");
            assert!(raw.windows(64).all(|w| w != &data[1000..1064]), "plaintext must not reach the disk");
            assert_eq!(raw.len() as u64, manager.used_bytes());
            let mut back = Vec::new();
            reader.read_to_end(&mut back).expect("read");
            assert_eq!(back, data);
            drop(reader);
            assert_eq!(manager.used_bytes(), 0);
        }

        #[test]
        fn tailing_reader_sees_each_flush() {
            let manager = temp_sealed();
            let file = manager.create_shared("tail").expect("file");
            let mut writer = file.writer().expect("writer");
            writer.write_all(b"first").expect("write");
            let mut none = Vec::new();
            file.open().expect("open").read_to_end(&mut none).expect("nothing flushed yet");
            assert!(none.is_empty());
            writer.flush().expect("flush");
            let mut reader = file.open().expect("open");
            let mut seen = Vec::new();
            reader.read_to_end(&mut seen).expect("read");
            assert_eq!(seen, b"first");
            writer.write_all(b"-second").expect("write");
            writer.finish().expect("finish");
            reader.read_to_end(&mut seen).expect("same reader continues");
            assert_eq!(seen, b"first-second");
        }

        fn sealed_bytes(manager: &SpillManager, data: &[u8]) -> (SharedSpillFile, PathBuf) {
            let file = manager.create_shared("x").expect("file");
            let mut writer = file.writer().expect("writer");
            writer.write_all(data).expect("write");
            writer.finish().expect("finish");
            let path = file.path().to_path_buf();
            (file, path)
        }

        #[test]
        fn tampering_is_detected() {
            let manager = temp_sealed();
            let (file, path) = sealed_bytes(&manager, &payload(100_000));
            let mut raw = std::fs::read(&path).expect("raw");
            raw[HEADER_LEN + 10] ^= 1;
            std::fs::write(&path, &raw).expect("tamper");
            let err = file.open().expect("open").read_to_end(&mut Vec::new()).expect_err("modified frame");
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        }

        #[test]
        fn truncation_is_detected() {
            let manager = temp_sealed();
            let (file, path) = sealed_bytes(&manager, &payload(100_000));
            let raw = std::fs::read(&path).expect("raw");
            // Drop the closing frame exactly: everything left is valid frames.
            std::fs::write(&path, &raw[..raw.len() - HEADER_LEN - TAG_LEN]).expect("cut");
            let err = file.open().expect("open").read_to_end(&mut Vec::new()).expect_err("cut file");
            assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
        }

        #[test]
        fn frames_cannot_move_between_files() {
            let manager = temp_sealed();
            let (a, a_path) = sealed_bytes(&manager, b"aaaa");
            let (_b, b_path) = sealed_bytes(&manager, b"bbbb");
            std::fs::copy(&b_path, &a_path).expect("swap");
            let err = a.open().expect("open").read_to_end(&mut Vec::new()).expect_err("foreign frames");
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        }

        #[test]
        fn child_of_encrypted_manager_has_its_own_key() {
            let project = temp_sealed();
            let q1 = project.child(None).expect("child");
            let q2 = project.child(None).expect("child");
            assert!(q1.is_encrypted() && q2.is_encrypted());
            let (_a, a_path) = sealed_bytes(&q1, b"same bytes");
            let (_b, b_path) = sealed_bytes(&q2, b"same bytes");
            assert_ne!(std::fs::read(a_path).expect("a"), std::fs::read(b_path).expect("b"));
            assert!(project.used_bytes() > 0, "children's encrypted bytes count in the project");
        }

        #[test]
        fn managers_use_different_keys() {
            let one = temp_sealed();
            let two = temp_sealed();
            let (_a, a_path) = sealed_bytes(&one, b"same bytes");
            let (_b, b_path) = sealed_bytes(&two, b"same bytes");
            assert_ne!(std::fs::read(a_path).expect("a"), std::fs::read(b_path).expect("b"));
        }
    }
}
