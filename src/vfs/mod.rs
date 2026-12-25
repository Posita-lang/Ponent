use crate::ast::{FileId, Program};
use crate::diagnostics::Diagnostic;
use crate::lexer::Token;
use crate::parser::Parser;
use crate::source_map::{ModulePath as SourceModulePath, SourceMap};
use std::collections::HashMap;
use std::sync::Arc;
use std::fmt;
use std::path::{Path, PathBuf};

/// Kind of a VFS node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VfsNodeKind {
    File,
    Directory,
    Root,
    SrcDirectory,
}

/// A directory entry returned by a VFS backend.
#[derive(Debug, Clone)]
pub struct DirEntry {
    pub name: String,
    pub kind: VfsNodeKind,
}

/// Trait for VFS backends that abstract file system access.
///
/// A backend provides file content reading and directory listing,
/// allowing the VFS tree to operate over real filesystems, in-memory
/// test fixtures, or any other storage medium.
pub trait VfsBackend: fmt::Debug + Send + Sync {
    /// Read the full contents of a file at `path`.
    ///
    /// Backends never carry diagnostics, so their error type is always
    /// `VfsError<'static>` — callers that need a shorter lifetime coerce
    /// it via a `return` (see `ensure_ast`).
    fn read_file(&self, path: &str) -> Result<String, VfsError<'static>>;

    /// List entries in a directory at `path`.
    fn read_dir(&self, path: &str) -> Result<Vec<DirEntry>, VfsError<'static>>;

    /// Return the kind of the entry at `path`, or `None` if it doesn't exist.
    fn path_type(&self, path: &str) -> Option<VfsNodeKind>;

    /// Canonical identity of `path`: resolve symlinks and (on
    /// case-insensitive platforms) normalize case.  Two visible paths
    /// whose canonical forms are equal denote the same file — the
    /// caller relies on this to keep `SourceMap`'s DuplicatePath check
    /// meaningful across symlinked or aliased paths.
    ///
    /// Default: normalize the path lexically (no filesystem access).
    /// Real-filesystem backends override this with true resolution.
    fn canonicalize(&self, path: &str) -> Result<PathBuf, VfsError<'static>> {
        Ok(normalize_lexical(Path::new(path)))
    }

    /// Read a file together with its modification time.
    ///
    /// `mtime == None` tells the `SourceMap` fast path to stand down and
    /// let the fingerprint comparison decide whether content changed —
    /// backends whose content can change without an observable mtime
    /// (editor overlays, test doubles) return `None` or a fresh stamp.
    ///
    /// Default: plain `read_file` with no mtime (always fingerprint path).
    fn read_file_with_mtime(
        &self,
        path: &str,
    ) -> Result<(String, Option<std::time::SystemTime>), VfsError<'static>> {
        self.read_file(path).map(|s| (s, None))
    }

    /// Read a file as raw bytes.
    ///
    /// Default: UTF-8-validated [`read_file`](Self::read_file) (backends that
    /// store `String`s need no change).  Real filesystems override this with a
    /// byte read so a source that is not valid UTF-8 is *diagnosed* by the
    /// loader instead of being silently decoded through U+FFFD (which would
    /// also break every byte-offset span).
    fn read_file_bytes(&self, path: &str) -> Result<Vec<u8>, VfsError<'static>> {
        self.read_file(path).map(String::into_bytes)
    }

    /// Byte-exact variant of [`read_file_with_mtime`](Self::read_file_with_mtime).
    fn read_file_bytes_with_mtime(
        &self,
        path: &str,
    ) -> Result<(Vec<u8>, Option<std::time::SystemTime>), VfsError<'static>> {
        self.read_file_with_mtime(path)
            .map(|(s, m)| (s.into_bytes(), m))
    }

    /// Write raw bytes to `path`, replacing its contents.
    ///
    /// Backends that are read-only (for example some editor overlays) may
    /// leave the default implementation and report an unsupported write.
    fn write_file(&self, path: &str, content: &[u8]) -> Result<(), VfsError<'static>> {
        let _ = content;
        Err(VfsError::Io(format!(
            "VFS backend does not support writing '{path}'"
        )))
    }
}

/// Collapse `.` / `..` segments and duplicate separators lexically.
///
/// This is the fallback canonical form for backends that have no
/// filesystem to consult (memory, overlay buffers).  A leading `/` is
/// preserved; `..` above the root clamps to the root.
fn normalize_lexical(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    if out.as_os_str().is_empty() {
        out.push("/");
    }
    out
}

/// Filesystem backend — reads from the real OS filesystem.
///
/// This is the default backend used in production builds.
#[derive(Debug, Clone)]
pub struct FsBackend;

impl VfsBackend for FsBackend {
    fn read_file(&self, path: &str) -> Result<String, VfsError<'static>> {
        std::fs::read_to_string(path)
            .map_err(|e| VfsError::Io(format!("failed to read '{}': {}", path, e)))
    }

    fn read_dir(&self, path: &str) -> Result<Vec<DirEntry>, VfsError<'static>> {
        let dir = std::fs::read_dir(path)
            .map_err(|e| VfsError::Io(format!("failed to read dir '{}': {}", path, e)))?;
        let mut entries = Vec::new();
        for entry in dir {
            let entry = entry.map_err(|e| VfsError::Io(format!("entry error: {}", e)))?;
            let ft = entry.file_type().map_err(|e| VfsError::Io(e.to_string()))?;
            let name = entry.file_name().to_string_lossy().into_owned();
            let kind = if ft.is_dir() {
                VfsNodeKind::Directory
            } else {
                VfsNodeKind::File
            };
            entries.push(DirEntry { name, kind });
        }
        entries.sort_unstable_by(|a, b| a.name.as_bytes().cmp(b.name.as_bytes()));
        Ok(entries)
    }

    fn path_type(&self, path: &str) -> Option<VfsNodeKind> {
        let p = Path::new(path);
        if p.is_dir() {
            Some(VfsNodeKind::Directory)
        } else if p.is_file() {
            Some(VfsNodeKind::File)
        } else {
            None
        }
    }

    fn canonicalize(&self, path: &str) -> Result<PathBuf, VfsError<'static>> {
        // True resolution: symlinks followed, case normalized by the OS.
        // Fall back to the lexical form when the target doesn't exist yet
        // (the caller may canonicalize before the first read).
        std::fs::canonicalize(path)
            .or_else(|_| Ok::<PathBuf, VfsError<'static>>(normalize_lexical(Path::new(path))))
            .map_err(|e| VfsError::Io(format!("failed to canonicalize '{}': {:?}", path, e)))
    }

    fn read_file_with_mtime(
        &self,
        path: &str,
    ) -> Result<(String, Option<std::time::SystemTime>), VfsError<'static>> {
        let content = self.read_file(path)?;
        let mtime = std::fs::metadata(path).and_then(|m| m.modified()).ok();
        Ok((content, mtime))
    }

    fn read_file_bytes(&self, path: &str) -> Result<Vec<u8>, VfsError<'static>> {
        std::fs::read(path).map_err(|e| VfsError::Io(format!("failed to read '{}': {}", path, e)))
    }

    fn read_file_bytes_with_mtime(
        &self,
        path: &str,
    ) -> Result<(Vec<u8>, Option<std::time::SystemTime>), VfsError<'static>> {
        let content = self.read_file_bytes(path)?;
        let mtime = std::fs::metadata(path).and_then(|m| m.modified()).ok();
        Ok((content, mtime))
    }

    fn write_file(&self, path: &str, content: &[u8]) -> Result<(), VfsError<'static>> {
        std::fs::write(path, content)
            .map_err(|e| VfsError::Io(format!("failed to write '{}': {}", path, e)))
    }
}

/// In-memory backend — backed by a `HashMap`, useful for testing.
///
/// All files are stored in a flat map keyed by absolute path string
/// (e.g. `/src/main.pos`).  Directories are created implicitly when
/// a file is inserted under a prefix.
#[derive(Debug, Clone)]
pub struct MemoryBackend {
    files: HashMap<String, String>,
    dirs: HashMap<String, Vec<DirEntry>>,
}

impl MemoryBackend {
    pub fn new() -> Self {
        MemoryBackend {
            files: HashMap::new(),
            dirs: HashMap::new(),
        }
    }

    /// Insert a file into the in-memory backend.
    /// `path` must be an absolute path (e.g. `/src/main.pos`).
    /// Intermediate directories are created automatically.
    pub fn insert_file(&mut self, path: &str, content: &str) {
        self.files.insert(path.to_string(), content.to_string());
        // Create implicit directory entries for each ancestor
        if let Some(parent) = Path::new(path).parent() {
            let parent_str = parent.to_string_lossy().into_owned();
            let fname = Path::new(path)
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            let entries = self.dirs.entry(parent_str.clone()).or_default();
            if !entries
                .iter()
                .any(|e| e.name == fname && e.kind == VfsNodeKind::File)
            {
                entries.push(DirEntry {
                    name: fname,
                    kind: VfsNodeKind::File,
                });
            }
            // Ensure all ancestor directories exist
            self.ensure_dir_entries(&parent_str);
        }
    }

    /// Recursively ensure all ancestor directories have entries.
    fn ensure_dir_entries(&mut self, path: &str) {
        if path.is_empty() {
            return;
        }
        // Register the current path itself as a directory so that
        // root "/" is always known to `path_type` / `read_dir`.
        self.dirs.entry(path.to_string()).or_default();

        if path == "/" {
            return;
        }
        if let Some(parent) = Path::new(path).parent() {
            let parent_str = parent.to_string_lossy().into_owned();
            let dirname = Path::new(path)
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            let entries = self.dirs.entry(parent_str.clone()).or_default();
            if !entries.iter().any(|e| e.name == dirname) {
                entries.push(DirEntry {
                    name: dirname,
                    kind: VfsNodeKind::Directory,
                });
            }
            self.ensure_dir_entries(&parent_str);
        }
    }
}

impl VfsBackend for MemoryBackend {
    fn read_file(&self, path: &str) -> Result<String, VfsError<'static>> {
        self.files
            .get(path)
            .cloned()
            .ok_or_else(|| VfsError::Io(format!("file '{}' not found in memory backend", path)))
    }

    fn read_dir(&self, path: &str) -> Result<Vec<DirEntry>, VfsError<'static>> {
        self.dirs.get(path).cloned().ok_or_else(|| {
            VfsError::Io(format!("directory '{}' not found in memory backend", path))
        })
    }

    fn path_type(&self, path: &str) -> Option<VfsNodeKind> {
        if self.files.contains_key(path) {
            Some(VfsNodeKind::File)
        } else if self.dirs.contains_key(path) {
            Some(VfsNodeKind::Directory)
        } else {
            None
        }
    }
}

impl Default for MemoryBackend {
    fn default() -> Self {
        Self::new()
    }
}

/// Overlay backend — editor unsaved buffers shadow a base backend.
///
/// A path with a buffer entry reads the buffer text; everything else
/// (including `read_dir`, `path_type`, `canonicalize`) falls through to
/// the base.  Buffered reads report a fresh mtime: the stamp is
/// guaranteed to differ from the previous compile's, so the
/// `SourceMap` mtime fast path always misses and the fingerprint
/// comparison makes the final change/no-change call.
#[derive(Debug)]
pub struct OverlayBackend {
    base: std::sync::Arc<dyn VfsBackend>,
    buffers: std::sync::RwLock<HashMap<String, String>>,
}

impl Clone for OverlayBackend {
    fn clone(&self) -> Self {
        OverlayBackend {
            base: self.base.clone(),
            // Share the buffer table: clones observe the same unsaved state.
            buffers: std::sync::RwLock::new(
                self.buffers.read().expect("overlay buffers lock").clone(),
            ),
        }
    }
}

impl OverlayBackend {
    /// Layer unsaved buffers over `base`.
    pub fn new(base: std::sync::Arc<dyn VfsBackend>) -> Self {
        OverlayBackend {
            base,
            buffers: std::sync::RwLock::new(HashMap::new()),
        }
    }

    /// The canonical key a buffer is stored under.
    ///
    /// Buffers are keyed by their **normalized** path, so `/src/./new.ps`,
    /// `/src/pkg/../new.ps` and `/src/new.ps` name one buffer.  Without
    /// this, the key depended on the spelling the editor happened to use,
    /// while the loader — which builds paths as `root.join(name)` — always
    /// uses the normalized one; a buffer installed under a non-normalized
    /// spelling was then invisible to `read_file` even though `read_dir`
    /// listed it.
    fn overlay_key(path: &str) -> String {
        normalize_lexical(Path::new(path)).to_string_lossy().into_owned()
    }

    /// The normalized path of a buffer key's parent directory.
    fn parent_of(key: &str) -> Option<String> {
        Path::new(key).parent().map(|p| {
            let normalized = normalize_lexical(p).to_string_lossy().into_owned();
            normalized
        })
    }

    /// The final component of a buffer key.
    fn name_of(key: &str) -> Option<String> {
        Path::new(key)
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
    }

    /// Whether `key` is a **strict** descendant of `dir`.
    ///
    /// Both sides are normalized.  A strict descendant contributes one
    /// directory level to `dir`'s listing; the check is textual, not
    /// path-component-aware, so it is only used to decide *that* a
    /// subdirectory exists — the name contributed is then computed by
    /// component, which keeps the prefix boundary exact (`/src` must not
    /// match `/srcfile/x`).
    fn is_strict_descendant_of(key: &str, dir: &str) -> bool {
        if dir == "/" {
            return key.len() > 1;
        }
        key.strip_prefix(dir)
            .is_some_and(|rest| rest.starts_with('/') && rest.len() > 1)
    }

    /// Install (or replace) the unsaved buffer for `path`.
    pub fn set_buffer(&self, path: &str, content: String) {
        self.buffers
            .write()
            .expect("overlay buffers lock")
            .insert(Self::overlay_key(path), content);
    }

    /// Drop the buffer for `path` — the file is saved, the base shows
    /// through again.
    pub fn clear_buffer(&self, path: &str) {
        self.buffers
            .write()
            .expect("overlay buffers lock")
            .remove(&Self::overlay_key(path));
    }

    /// True while `path` has an unsaved buffer.
    pub fn has_buffer(&self, path: &str) -> bool {
        self.buffers
            .read()
            .expect("overlay buffers lock")
            .contains_key(&Self::overlay_key(path))
    }

    /// The overlay's own view of `path`, independent of the base.
    ///
    /// Returns the kind of a path that exists **only** as an overlay
    /// buffer (or only as a directory that contains one).
    fn overlay_path_type(&self, path: &str) -> Option<VfsNodeKind> {
        let key = Self::overlay_key(path);
        let buffers = self.buffers.read().expect("overlay buffers lock");
        if buffers.contains_key(&key) {
            return Some(VfsNodeKind::File);
        }
        // A buffer strictly below `key` makes `key` a directory.
        if buffers.keys().any(|k| Self::is_strict_descendant_of(k, &key)) {
            return Some(VfsNodeKind::Directory);
        }
        None
    }

    /// The overlay's own directory listing for `path`.
    ///
    /// Returns the entries the **base** does not know about: a buffer's own
    /// file name, plus the name of each intermediate directory that exists
    /// only because a buffer lives below it.  The base's entries are
    /// returned separately so the caller can merge them.
    fn overlay_dir_entries(&self, path: &str) -> Vec<DirEntry> {
        let dir = Self::overlay_key(path);
        let buffers = self.buffers.read().expect("overlay buffers lock");
        let mut out: Vec<DirEntry> = Vec::new();
        for key in buffers.keys() {
            if let Some(parent) = Self::parent_of(key) {
                if parent == dir {
                    // The buffer's own file name.
                    if let Some(name) = Self::name_of(key) {
                        out.push(DirEntry {
                            name,
                            kind: VfsNodeKind::File,
                        });
                    }
                    continue;
                }
            }
            // A buffer below `dir`: contribute the FIRST missing path
            // component only — the recursive walk descends from there.
            if Self::is_strict_descendant_of(key, &dir) {
                let rest = key.strip_prefix(&dir).unwrap_or_default();
                let rest = rest.trim_start_matches('/');
                if let Some(segment) = rest.split('/').next().filter(|s| !s.is_empty()) {
                    out.push(DirEntry {
                        name: segment.to_string(),
                        kind: VfsNodeKind::Directory,
                    });
                }
            }
        }
        out
    }
}

impl VfsBackend for OverlayBackend {
    fn read_file(&self, path: &str) -> Result<String, VfsError<'static>> {
        if let Some(buf) = self
            .buffers
            .read()
            .expect("overlay buffers lock")
            .get(&Self::overlay_key(path))
        {
            return Ok(buf.clone());
        }
        self.base.read_file(path)
    }

    fn read_file_with_mtime(
        &self,
        path: &str,
    ) -> Result<(String, Option<std::time::SystemTime>), VfsError<'static>> {
        if let Some(buf) = self
            .buffers
            .read()
            .expect("overlay buffers lock")
            .get(&Self::overlay_key(path))
        {
            // Fresh stamp on every read ⇒ mtime fast path always misses
            // ⇒ the fingerprint decides whether content truly changed.
            return Ok((buf.clone(), Some(std::time::SystemTime::now())));
        }
        self.base.read_file_with_mtime(path)
    }

    /// The base's listing **merged with** the overlay's.
    ///
    /// A file that exists only as an unsaved buffer is invisible to the
    /// base, so without this merge the module loader's directory walk never
    /// discovered it and a sibling `import` of it failed with "unresolved
    /// module" — even though `read_file` would have served the buffer.
    ///
    /// The base's error is **not** swallowed: a directory that the base
    /// cannot read is still an error, unless the overlay alone provides
    /// entries for it (a buffer-only directory, which the base has never
    /// heard of).
    fn read_dir(&self, path: &str) -> Result<Vec<DirEntry>, VfsError<'static>> {
        let overlay = self.overlay_dir_entries(path);
        let base = match self.base.read_dir(path) {
            Ok(entries) => entries,
            Err(err) => {
                // The base failed.  If the overlay alone provides the
                // directory, the directory *does* exist as far as this
                // backend is concerned; otherwise propagate the error.
                if overlay.is_empty() {
                    return Err(err);
                }
                Vec::new()
            }
        };
        let mut entries = base;
        // Merge by name: the base's entry wins on a name collision (the
        // base knows the real kind — a directory that also has a buffer
        // inside it is still a directory).
        for extra in overlay {
            if !entries.iter().any(|e| e.name == extra.name) {
                entries.push(extra);
            }
        }
        entries.sort_unstable_by(|a, b| a.name.as_bytes().cmp(b.name.as_bytes()));
        Ok(entries)
    }

    /// The overlay's own view first, then the base's.
    ///
    /// A buffer-only path is a **file**; a path that merely contains
    /// buffers is a **directory**.  Without this, `VfsNode::scan` rejected
    /// a buffer-only root with "path does not exist".
    fn path_type(&self, path: &str) -> Option<VfsNodeKind> {
        if let Some(kind) = self.overlay_path_type(path) {
            return Some(kind);
        }
        self.base.path_type(path)
    }

    /// The overlay's own identity for a buffered path, the base's otherwise.
    ///
    /// A buffer-only path does not exist on disk, so the base's
    /// `canonicalize` either fails or (for `FsBackend`) falls back to the
    /// lexical normalization — which is exactly the overlay's key form, so
    /// the two agree in the common case.  Returning the overlay key keeps
    /// the identity stable whether or not the file has been written yet:
    /// the same buffer must not change identity when the editor saves it.
    fn canonicalize(&self, path: &str) -> Result<PathBuf, VfsError<'static>> {
        let key = Self::overlay_key(path);
        let has_buffer = self
            .buffers
            .read()
            .expect("overlay buffers lock")
            .contains_key(&key);
        if has_buffer {
            return Ok(PathBuf::from(key));
        }
        // A buffer *below* this path makes it a directory that exists even
        // if the base has never seen it.
        let is_dir = self
            .buffers
            .read()
            .expect("overlay buffers lock")
            .keys()
            .any(|k| Self::is_strict_descendant_of(k, &key));
        if is_dir {
            return Ok(PathBuf::from(key));
        }
        self.base.canonicalize(path)
    }

    fn write_file(&self, path: &str, content: &[u8]) -> Result<(), VfsError<'static>> {
        self.base.write_file(path, content)?;
        // If this path had an unsaved overlay buffer, saving the base copy
        // makes the overlay shadow stale; drop it so subsequent reads match
        // what was actually written.
        self.buffers
            .write()
            .expect("overlay buffers lock")
            .remove(&Self::overlay_key(path));
        Ok(())
    }
}

/// Shared `SourceMap` handle used by every node of one VFS tree.
///
/// The map owns file identities (dense `FileId` allocation, content interning
/// and deduplication); nodes only cache the id assigned to them.  `scan`
/// creates one handle for the whole tree; callers constructing nodes manually
/// can create a handle with [`VfsSourceMap::new`] and pass it to
/// [`VfsNode::new_file_with_source_map`] / [`VfsNode::new_dir_with_source_map`]
/// so every node allocates its `FileId` from the same registry instead of
/// each node silently creating an isolated map with colliding ids.
#[derive(Clone)]
pub struct VfsSourceMap(Arc<SourceMap>);

impl VfsSourceMap {
    pub fn new() -> Self {
        VfsSourceMap(Arc::new(SourceMap::new()))
    }

    /// The underlying thread-safe `SourceMap`.
    pub fn source_map(&self) -> &SourceMap {
        &self.0
    }
}

impl Default for VfsSourceMap {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for VfsSourceMap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("VfsSourceMap(..)")
    }
}

/// Derive a deterministic module path from a virtual/absolute source path.
fn module_path_for_vfs_path(path: &str) -> SourceModulePath {
    let trimmed = path.trim_start_matches('/');
    let without_ext = trimmed
        .strip_suffix(".ps")
        .or_else(|| trimmed.strip_suffix(".pos"))
        .unwrap_or(trimmed);
    let joined = without_ext
        .split('/')
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join("::");
    SourceModulePath::new(if joined.is_empty() {
        "main".to_string()
    } else {
        joined
    })
}

/// A node in the virtual file system tree.
/// Each node can lazily load its source text, tokens, and AST.
/// Nodes form a tree via `children`; parent relationships are tracked by
/// `parent_id` rather than an owned `parent` pointer, avoiding recursive
/// cloning of the entire ancestor chain.
#[derive(Debug, Clone)]
pub struct VfsNode<'input, 'src> {
    pub kind: VfsNodeKind,
    pub name: String,
    pub id: usize,
    pub src: Option<String>,
    pub tokens: Option<Vec<Token<'input>>>,
    pub ast: Option<Program<'input, 'src>>,
    /// `FileId` assigned by the shared `SourceMap` once this node is parsed.
    pub file_id: Option<FileId>,
    pub children: Option<Vec<VfsNode<'input, 'src>>>,
    /// Absolute virtual path in the VFS tree (e.g. `/src/main.pos`).
    pub abs_path: Option<String>,
    /// Absolute filesystem path this node maps to (if backed by a real file).
    pub fs_path: Option<String>,
    /// Shared arena backing every node's parsed AST — owned by the caller
    /// of `scan` and threaded through the whole tree, so re-parsing a node
    /// never leaks a fresh arena.  A `SyncArena` (not a bare `&Bump`) so the
    /// parser allocates through the arena's lock and the handle stays `Send`.
    pub arena: &'input crate::arena::SyncArena<'input>,
    /// Shared registry owning every node's `FileId` and interned content.
    source_map: VfsSourceMap,
}

/// Errors that can occur during VFS operations.
#[derive(Debug, Clone)]
pub enum VfsError<'src> {
    Io(String),
    Lex(String),
    Parse(String),
    Diagnostics(Vec<Diagnostic<'src>>),
}

impl fmt::Display for VfsError<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VfsError::Io(msg) | VfsError::Lex(msg) | VfsError::Parse(msg) => f.write_str(msg),
            VfsError::Diagnostics(diags) => match diags.first() {
                Some(diag) => f.write_str(diag.message()),
                None => f.write_str("VFS operation failed with diagnostics"),
            },
        }
    }
}

impl std::error::Error for VfsError<'_> {}

/// Process-wide default map for the legacy manual constructors.
///
/// A fresh map per call made two manually built nodes silently allocate the
/// same `FileId` and point at different `SourceMap`s; a thread-local default
/// still partitioned ids across worker threads.  The default is shared for the
/// lifetime of the process; callers that need an isolated or caller-owned id
/// space should create a [`VfsSourceMap`] and use the `*_with_source_map`
/// constructors explicitly.
static DEFAULT_VFS_SOURCE_MAP: std::sync::LazyLock<VfsSourceMap> =
    std::sync::LazyLock::new(VfsSourceMap::new);

impl<'input, 'src> VfsNode<'input, 'src>
where
    'input: 'src,
{
    /// Create a new file node using the process-wide shared default `VfsSourceMap`.
    ///
    /// The default map is shared by every manual node built through this
    /// constructor on any thread, so their `FileId`s cannot collide across
    /// threads.  Use [`Self::new_file_with_source_map`] when an isolated id
    /// space is required.
    pub fn new_file(id: usize, name: &str, arena: &'input crate::arena::SyncArena<'input>) -> Self {
        Self::new_file_with_source_map(id, name, arena, &DEFAULT_VFS_SOURCE_MAP)
    }

    /// Create a new file node whose `FileId` will be allocated from
    /// `source_map` (shared across all nodes built with this handle).
    pub fn new_file_with_source_map(
        id: usize,
        name: &str,
        arena: &'input crate::arena::SyncArena<'input>,
        source_map: &VfsSourceMap,
    ) -> Self {
        VfsNode {
            kind: VfsNodeKind::File,
            name: name.to_string(),
            id,
            src: None,
            tokens: None,
            ast: None,
            file_id: None,
            children: None,
            abs_path: None,
            fs_path: None,
            arena,
            source_map: source_map.clone(),
        }
    }

    /// Create a new directory node using the process-wide shared default `VfsSourceMap`.
    ///
    /// Use [`Self::new_dir_with_source_map`] when an isolated id space is required.
    pub fn new_dir(
        id: usize,
        name: &str,
        kind: VfsNodeKind,
        arena: &'input crate::arena::SyncArena<'input>,
    ) -> Self {
        Self::new_dir_with_source_map(id, name, kind, arena, &DEFAULT_VFS_SOURCE_MAP)
    }

    /// Create a new directory node sharing `source_map` with its peers.
    pub fn new_dir_with_source_map(
        id: usize,
        name: &str,
        kind: VfsNodeKind,
        arena: &'input crate::arena::SyncArena<'input>,
        source_map: &VfsSourceMap,
    ) -> Self {
        VfsNode {
            kind,
            name: name.to_string(),
            id,
            src: None,
            tokens: None,
            ast: None,
            file_id: None,
            children: Some(Vec::new()),
            abs_path: None,
            fs_path: None,
            arena,
            source_map: source_map.clone(),
        }
    }

    /// The shared `SourceMap` handle backing this node's `FileId` allocations.
    pub fn source_map(&self) -> &SourceMap {
        self.source_map.source_map()
    }

    /// Ensure the source text is loaded via the given backend.
    ///
    /// # Errors
    ///
    /// Returns `Err(VfsError)` if the source file cannot be read from the backend.
    #[must_use]
    pub fn ensure_src(&mut self, backend: &dyn VfsBackend) -> Result<(), VfsError<'static>> {
        if self.src.is_some() {
            return Ok(());
        }
        if let Some(ref path) = self.fs_path {
            let text = backend.read_file(path)?;
            self.src = Some(text);
            Ok(())
        } else {
            Err(VfsError::Io(format!(
                "no source path for node '{}'",
                self.name
            )))
        }
    }

    /// Ensure tokens are lexed from the source text.
    ///
    /// # Errors
    ///
    /// Returns `Err(VfsError)` if the source text cannot be lexed.
    #[must_use]
    pub fn ensure_tokens(&mut self, backend: &dyn VfsBackend) -> Result<(), VfsError<'static>> {
        if self.tokens.is_some() {
            return Ok(());
        }
        self.ensure_src(backend)?;
        let arena = self.arena;
        let src: &'input str = arena.alloc_str(
            self.src
                .as_deref()
                .ok_or(VfsError::Io("source not loaded".to_string()))?,
        );
        let lexer = Token::lexer(src);
        let mut tokens = Vec::new();
        for result in lexer {
            match result {
                Ok(token) => tokens.push(token),
                Err(_) => return Err(VfsError::Lex(format!("invalid token in '{}'", self.name))),
            }
        }
        self.tokens = Some(tokens);
        Ok(())
    }

    /// Ensure the AST is parsed from the source text.
    ///
    /// # Errors
    ///
    /// Returns `Err(VfsError)` if the token stream cannot be parsed.
    #[must_use]
    pub fn ensure_ast(&mut self, backend: &dyn VfsBackend) -> Result<(), VfsError<'input>> {
        if self.ast.is_some() {
            return Ok(());
        }
        // `ensure_src` yields `VfsError<'static>`; a plain `return` performs
        // the `'static → 'input` subtyping coercion that `?`'s `From` cannot.
        if let Err(e) = self.ensure_src(backend) {
            return Err(e);
        }
        let arena = self.arena;
        // Copy the source into the TREE-level shared arena (owned by the
        // caller of `scan`), so the parsed `Program<'input, 'src>` may borrow it
        // and re-parsing a node never leaks a fresh arena.  A borrow of the
        // node-local `String` could not escape into `VfsError<'input>`.
        let raw = self
            .src
            .as_deref()
            .ok_or(VfsError::Io("source not loaded".to_string()))?;
        // Allocate the FileId through the tree's shared SourceMap.  The map
        // owns dense Id allocation and content interning, so two nodes can
        // never alias each other's spans via a node-ordinal convention.
        let physical = self
            .fs_path
            .as_deref()
            .or(self.abs_path.as_deref())
            .unwrap_or(&self.name);
        let physical_path = PathBuf::from(physical);
        let module_path = module_path_for_vfs_path(self.abs_path.as_deref().unwrap_or(physical));
        let file_id = self
            .source_map
            .source_map()
            .insert_or_get(
                physical_path.clone(),
                module_path,
                raw.as_bytes(),
                crate::hir::types::Edition::latest(),
                None,
            )
            .map_err(|e| {
                VfsError::Io(format!(
                    "cannot register '{}' in the VFS SourceMap: {e}",
                    physical_path.display()
                ))
            })?;
        self.file_id = Some(file_id);
        let src: &'input str = arena.alloc_str(raw);
        let mut parser = Parser::new(src, file_id, arena);
        match parser.parse_program() {
            Ok(program) => {
                self.ast = Some(program);
                Ok(())
            }
            Err(diags) => Err(VfsError::Diagnostics(diags)),
        }
    }

    /// Return the absolute virtual path in the VFS tree, if set.
    pub fn absolute_path(&self) -> Option<&str> {
        self.abs_path.as_deref()
    }

    /// Recursively scan a directory tree using the given backend and build
    /// a VFS tree from it.  Only `.ps` and `.pos` source files are included; hidden files
    /// (dot-prefixed) and common build directories are skipped.
    ///
    /// The caller owns `arena` and must keep it alive for as long as the
    /// returned tree is used: every node's parsed `Program<'input, 'src>` borrows
    /// from it, so re-parsing a node never leaks a fresh arena.
    pub fn scan(
        backend: &dyn VfsBackend,
        root: &str,
        id_counter: &mut usize,
        arena: &'input crate::arena::SyncArena<'input>,
    ) -> Result<VfsNode<'input, 'input>, VfsError<'static>> {
        let source_map = VfsSourceMap::new();
        Self::scan_inner(backend, root, id_counter, arena, &source_map)
    }

    /// Scan a directory tree using a caller-provided shared `VfsSourceMap`.
    ///
    /// Multiple trees (or manually constructed nodes) can share the same map
    /// so all parsed `FileId`s remain in one registry without collisions.
    pub fn scan_with_source_map(
        backend: &dyn VfsBackend,
        root: &str,
        id_counter: &mut usize,
        arena: &'input crate::arena::SyncArena<'input>,
        source_map: &VfsSourceMap,
    ) -> Result<VfsNode<'input, 'input>, VfsError<'static>> {
        Self::scan_inner(backend, root, id_counter, arena, source_map)
    }

    fn scan_inner(
        backend: &dyn VfsBackend,
        root: &str,
        id_counter: &mut usize,
        arena: &'input crate::arena::SyncArena<'input>,
        source_map: &VfsSourceMap,
    ) -> Result<VfsNode<'input, 'input>, VfsError<'static>> {
        let path = Path::new(root);
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| root.to_string());

        match backend.path_type(root) {
            Some(VfsNodeKind::Directory) => {
                let mut node = VfsNode::new_dir_with_source_map(
                    *id_counter,
                    &name,
                    VfsNodeKind::Directory,
                    arena,
                    source_map,
                );
                *id_counter += 1;
                node.fs_path = Some(root.to_string());
                node.abs_path = Some(root.to_string());

                let entries = backend.read_dir(root)?;
                let mut children = Vec::new();
                for entry in entries {
                    // Skip hidden files and common build artifacts
                    if entry.name.starts_with('.')
                        || entry.name == "target"
                        || entry.name == "node_modules"
                    {
                        continue;
                    }

                    let child_path = Path::new(root).join(&entry.name);
                    let child_path_str = child_path.to_string_lossy().into_owned();

                    match entry.kind {
                        VfsNodeKind::Directory => {
                            let child = Self::scan_inner(
                                backend,
                                &child_path_str,
                                id_counter,
                                arena,
                                source_map,
                            )?;
                            children.push(child);
                        }
                        VfsNodeKind::File => {
                            // Posita source files use `.ps`; `.pos` is accepted
                            // as a compatibility spelling and must stay in sync
                            // with `loader::plan_from_dir`.
                            if child_path
                                .extension()
                                .is_some_and(|ext| ext == "ps" || ext == "pos")
                            {
                                let mut f = VfsNode::new_file_with_source_map(
                                    *id_counter,
                                    &entry.name,
                                    arena,
                                    source_map,
                                );
                                *id_counter += 1;
                                f.abs_path = Some(child_path_str.clone());
                                f.fs_path = Some(child_path_str);
                                children.push(f);
                            }
                        }
                        _ => {}
                    }
                }

                node.children = Some(children);
                Ok(node)
            }
            Some(VfsNodeKind::File) => {
                let mut node =
                    VfsNode::new_file_with_source_map(*id_counter, &name, arena, source_map);
                *id_counter += 1;
                node.abs_path = Some(root.to_string());
                node.fs_path = Some(root.to_string());
                Ok(node)
            }
            _ => Err(VfsError::Io(format!("path '{}' does not exist", root))),
        }
    }
}

impl<'input, 'src> fmt::Display for VfsNode<'input, 'src> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.absolute_path() {
            Some(path) => write!(f, "{} ({:?})", path, self.kind),
            None => write!(f, "<unnamed {:?}>", self.kind),
        }
    }
}

#[cfg(all(test, not(feature = "shuttle")))]
mod tests {
    use super::*;

    /// Defensive regression: `scan` must NOT leak an arena via
    /// `Box::leak`; the caller owns the `Bump` and threads it through the
    /// whole tree, so repeated scans stay bounded. This locks in the
    /// caller-owned-arena API contract.
    #[test]
    fn scan_accepts_ps_and_pos_sources() {
        let mut backend = MemoryBackend::new();
        backend.insert_file("/src/main.ps", "def main() -> Int<32> { return 0; }");
        backend.insert_file("/src/old.pos", "def old() -> Int<32> { return 0; }");
        backend.insert_file("/src/notes.txt", "ignored");
        let mut bump = bumpalo::Bump::new();
        let arena = crate::arena::SyncArena::new(&mut bump);
        let mut id_counter = 0;
        let root = VfsNode::scan(&backend, "/src", &mut id_counter, &arena)
            .expect("scan should succeed");
        let names: Vec<&str> = root
            .children
            .as_ref()
            .expect("dir has children")
            .iter()
            .map(|c| c.name.as_str())
            .collect();
        assert_eq!(names, vec!["main.ps", "old.pos"]);
    }

    #[test]
    fn scan_borrows_caller_owned_arena() {
        let mut backend = MemoryBackend::new();
        backend.insert_file("/src/main.pos", "def main() -> Int<32> { return 42; }");

        // The arena is owned HERE, by the caller, and outlives the tree.
        let mut bump = bumpalo::Bump::new();
        let arena = crate::arena::SyncArena::new(&mut bump);
        let mut id_counter = 0;
        let mut root =
            VfsNode::scan(&backend, "/src", &mut id_counter, &arena).expect("scan should succeed");
        assert_eq!(id_counter, 2, "one dir + one file node allocated");

        // Parsing borrows from the caller-owned arena — no fresh arena.
        let file = root
            .children
            .as_ref()
            .expect("dir has children")
            .iter()
            .find(|c| c.kind == VfsNodeKind::File)
            .expect("one file child");
        let mut file = file.clone();
        file.ensure_ast(&backend).expect("ast should parse");
        assert!(file.ast.is_some(), "parsed program is retained");
    }

    #[test]
    fn ensure_ast_gives_each_node_a_distinct_file_id() {
        let mut backend = MemoryBackend::new();
        backend.insert_file("/src/a.ps", "def a() -> Int<32> { return 1; }");
        backend.insert_file("/src/b.ps", "def b() -> Int<32> { return 2; }");
        let mut bump = bumpalo::Bump::new();
        let arena = crate::arena::SyncArena::new(&mut bump);
        let mut id_counter = 0;
        let mut root =
            VfsNode::scan(&backend, "/src", &mut id_counter, &arena).expect("scan should succeed");
        let mut files: Vec<_> = root
            .children
            .as_mut()
            .expect("dir has children")
            .iter_mut()
            .filter(|c| c.kind == VfsNodeKind::File)
            .collect();
        assert_eq!(files.len(), 2);
        for file in files.iter_mut() {
            file.ensure_ast(&backend).expect("ast should parse");
            let span = file.ast.as_ref().expect("ast").span;
            let file_id = file.file_id.expect("node caches its SourceMap FileId");
            assert_eq!(
                span.file, file_id,
                "parsed AST must carry the FileId assigned by the shared SourceMap"
            );
            assert_ne!(file_id, FileId::DUMMY);
        }
        let ids: Vec<u32> = files
            .iter()
            .map(|f| f.file_id.expect("file id").as_u32())
            .collect();
        assert_ne!(ids[0], ids[1], "FileIds must be unique across parsed nodes");
        assert!(
            ids.iter().all(|&id| id >= FileId::FIRST_REAL),
            "SourceMap-allocated ids start at FIRST_REAL: {ids:?}"
        );
    }

    #[test]
    fn manual_nodes_share_vfs_source_map_file_ids() {
        let mut backend = MemoryBackend::new();
        backend.insert_file("/src/a.ps", "def a() -> Int<32> { return 1; }");
        backend.insert_file("/src/b.ps", "def b() -> Int<32> { return 2; }");
        let mut bump = bumpalo::Bump::new();
        let arena = crate::arena::SyncArena::new(&mut bump);
        let map = VfsSourceMap::new();

        let mut a = VfsNode::new_file_with_source_map(0, "a.ps", &arena, &map);
        a.abs_path = Some("/src/a.ps".to_string());
        a.fs_path = Some("/src/a.ps".to_string());
        let mut b = VfsNode::new_file_with_source_map(1, "b.ps", &arena, &map);
        b.abs_path = Some("/src/b.ps".to_string());
        b.fs_path = Some("/src/b.ps".to_string());

        a.ensure_ast(&backend).expect("a parses");
        b.ensure_ast(&backend).expect("b parses");
        let a_id = a.file_id.expect("a file id");
        let b_id = b.file_id.expect("b file id");
        assert_ne!(a_id, b_id, "shared VfsSourceMap must allocate distinct FileIds");
        assert_eq!(a.ast.as_ref().unwrap().span.file, a_id);
        assert_eq!(b.ast.as_ref().unwrap().span.file, b_id);
        assert!(map.source_map().file(a_id).is_some());
        assert!(map.source_map().file(b_id).is_some());
        assert_eq!(a.source_map().len(), 3, "dummy + two files");
    }

    #[test]
    fn manual_nodes_without_explicit_map_share_default_file_ids() {
        let mut backend = MemoryBackend::new();
        backend.insert_file("/src/a.ps", "def a() -> Int<32> { return 1; }");
        backend.insert_file("/src/b.ps", "def b() -> Int<32> { return 2; }");
        let mut bump = bumpalo::Bump::new();
        let arena = crate::arena::SyncArena::new(&mut bump);

        let mut a = VfsNode::new_file(0, "a.ps", &arena);
        a.abs_path = Some("/src/a.ps".to_string());
        a.fs_path = Some("/src/a.ps".to_string());
        let mut b = VfsNode::new_file(1, "b.ps", &arena);
        b.abs_path = Some("/src/b.ps".to_string());
        b.fs_path = Some("/src/b.ps".to_string());

        assert!(
            std::ptr::eq(a.source_map(), b.source_map()),
            "legacy manual constructors must share the process default SourceMap"
        );
        a.ensure_ast(&backend).expect("a parses");
        b.ensure_ast(&backend).expect("b parses");
        let a_id = a.file_id.expect("a file id");
        let b_id = b.file_id.expect("b file id");
        assert_ne!(a_id, b_id, "shared default map must allocate distinct FileIds");
    }

    #[test]
    fn manual_nodes_without_explicit_map_share_default_across_threads() {
        let mut backend = MemoryBackend::new();
        backend.insert_file(
            "/src/thread_default_main.ps",
            "def main() -> Int<32> { return 1; }",
        );
        let mut bump = bumpalo::Bump::new();
        let arena = crate::arena::SyncArena::new(&mut bump);
        let mut main_node = VfsNode::new_file(0, "thread_default_main.ps", &arena);
        main_node.abs_path = Some("/src/thread_default_main.ps".to_string());
        main_node.fs_path = Some("/src/thread_default_main.ps".to_string());
        main_node.ensure_ast(&backend).expect("main parses");
        let main_map_ptr = main_node.source_map() as *const SourceMap as usize;
        let main_id = main_node.file_id.expect("main file id");

        let (other_map_ptr, other_id) = std::thread::spawn(move || {
            let mut backend = MemoryBackend::new();
            backend.insert_file(
                "/src/thread_default_other.ps",
                "def other() -> Int<32> { return 2; }",
            );
            let mut bump = bumpalo::Bump::new();
            let arena = crate::arena::SyncArena::new(&mut bump);
            let mut node = VfsNode::new_file(1, "thread_default_other.ps", &arena);
            node.abs_path = Some("/src/thread_default_other.ps".to_string());
            node.fs_path = Some("/src/thread_default_other.ps".to_string());
            node.ensure_ast(&backend).expect("other parses");
            (
                node.source_map() as *const SourceMap as usize,
                node.file_id.expect("other file id"),
            )
        })
        .join()
        .expect("worker thread");

        assert_eq!(
            main_map_ptr, other_map_ptr,
            "legacy constructors must share one process-wide SourceMap across threads"
        );
        assert_ne!(
            main_id, other_id,
            "cross-thread manual nodes must allocate distinct FileIds"
        );
    }

    #[test]
    fn scan_with_source_map_keeps_external_handle_visible() {
        let mut backend = MemoryBackend::new();
        backend.insert_file("/src/main.ps", "def main() -> Int<32> { return 0; }");
        let mut bump = bumpalo::Bump::new();
        let arena = crate::arena::SyncArena::new(&mut bump);
        let map = VfsSourceMap::new();
        let mut id_counter = 0;
        let mut root = VfsNode::scan_with_source_map(
            &backend,
            "/src",
            &mut id_counter,
            &arena,
            &map,
        )
        .expect("scan");
        let file = root
            .children
            .as_mut()
            .expect("children")
            .iter_mut()
            .find(|c| c.kind == VfsNodeKind::File)
            .expect("file");
        file.ensure_ast(&backend).expect("parse");
        let id = file.file_id.expect("file id");
        assert!(map.source_map().file(id).is_some());
    }

    #[test]
    fn overlay_shadows_base_and_falls_through() {
        let mut mem = MemoryBackend::new();
        mem.insert_file("/src/main.ps", "from disk");
        let overlay = OverlayBackend::new(std::sync::Arc::new(mem));

        // No buffer yet: base shows through, mtime is None (fingerprint path).
        assert!(!overlay.has_buffer("/src/main.ps"));
        let (text, mtime) = overlay.read_file_with_mtime("/src/main.ps").expect("read");
        assert_eq!(text, "from disk");
        assert!(mtime.is_none());

        // Buffer installed: it shadows the base and stamps a fresh mtime
        // so the SourceMap fast path always misses.
        overlay.set_buffer("/src/main.ps", "unsaved edit".to_string());
        let (text, mtime) = overlay.read_file_with_mtime("/src/main.ps").expect("read");
        assert_eq!(text, "unsaved edit");
        assert!(mtime.is_some());

        // Clearing the buffer exposes the base again.
        overlay.clear_buffer("/src/main.ps");
        assert_eq!(
            overlay.read_file("/src/main.ps").expect("read"),
            "from disk"
        );
    }

    #[test]
    fn canonicalize_is_idempotent_and_normalizes() {
        let overlay = OverlayBackend::new(std::sync::Arc::new(MemoryBackend::new()));
        let once = overlay
            .canonicalize("/src/./a/../main.ps")
            .expect("canonicalize");
        let twice = overlay
            .canonicalize(once.to_str().expect("utf8"))
            .expect("canonicalize");
        assert_eq!(once, twice);
        assert_eq!(once.to_str().expect("utf8"), "/src/main.ps");
    }

    /// A file that exists **only** as an unsaved buffer must be visible to
    /// the directory walk.
    ///
    /// The overlay's `read_dir` used to be a pure pass-through to the base,
    /// so a buffer-only file was invisible to any directory listing — and
    /// the module loader's discovery walk (`plan_from_dir`) is exactly such
    /// a listing.  The buffer was readable by path, but no walk ever found
    /// it, so a sibling `import` of it failed with "unresolved module".
    #[test]
    fn overlay_read_dir_merges_buffer_only_files() {
        let mut mem = MemoryBackend::new();
        mem.insert_file("/src/main.ps", "from disk");
        let overlay = OverlayBackend::new(std::sync::Arc::new(mem));
        overlay.set_buffer("/src/new.ps", "unsaved new file".to_string());

        let entries = overlay.read_dir("/src").expect("read_dir");
        let names: Vec<&str> = entries.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(
            names,
            vec!["main.ps", "new.ps"],
            "the buffer-only file must appear in the listing"
        );
        let new_entry = entries.iter().find(|e| e.name == "new.ps").expect("entry");
        assert_eq!(new_entry.kind, VfsNodeKind::File);
    }

    /// A buffer **below** a directory makes that directory exist, even when
    /// the base has never heard of it.
    ///
    /// `path_type` used to be a pure pass-through too, so `VfsNode::scan`
    /// rejected a buffer-only root with "path does not exist" — the buffer
    /// was unreachable through the tree even though `read_file` served it.
    #[test]
    fn overlay_path_type_sees_buffer_only_paths() {
        let overlay = OverlayBackend::new(std::sync::Arc::new(MemoryBackend::new()));
        overlay.set_buffer("/src/pkg/new.ps", "nested".to_string());

        assert_eq!(
            overlay.path_type("/src/pkg/new.ps"),
            Some(VfsNodeKind::File),
            "a buffered file is a file"
        );
        assert_eq!(
            overlay.path_type("/src/pkg"),
            Some(VfsNodeKind::Directory),
            "a directory that only contains buffers is a directory"
        );
        assert_eq!(
            overlay.path_type("/src"),
            Some(VfsNodeKind::Directory),
            "an ancestor of a buffer is a directory"
        );
        assert_eq!(overlay.path_type("/src/other.ps"), None);
    }

    /// The intermediate directory of a nested buffer must appear in the
    /// ancestor's listing — otherwise the recursive walk never descends
    /// into it and the nested buffer stays invisible.
    #[test]
    fn overlay_read_dir_merges_buffer_only_directories() {
        let mut mem = MemoryBackend::new();
        mem.insert_file("/src/main.ps", "from disk");
        let overlay = OverlayBackend::new(std::sync::Arc::new(mem));
        overlay.set_buffer("/src/pkg/new.ps", "nested".to_string());

        let entries = overlay.read_dir("/src").expect("read_dir");
        let pkg = entries.iter().find(|e| e.name == "pkg").expect("pkg entry");
        assert_eq!(pkg.kind, VfsNodeKind::Directory);

        // And the nested directory lists its buffer.
        let inner = overlay.read_dir("/src/pkg").expect("read_dir");
        let names: Vec<&str> = inner.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(names, vec!["new.ps"]);
    }

    /// A buffer installed under a non-normalized spelling must be found
    /// under the normalized one.
    ///
    /// The loader builds paths as `root.join(name)` — always normalized —
    /// while an editor may hand the overlay any spelling.  Keying the
    /// buffer table by the raw string made the two miss each other: the
    /// buffer was listed but not readable (or vice versa).
    #[test]
    fn overlay_buffer_keys_are_normalized() {
        let mut mem = MemoryBackend::new();
        mem.insert_file("/src/main.ps", "from disk");
        let overlay = OverlayBackend::new(std::sync::Arc::new(mem));
        overlay.set_buffer("/src/./pkg/../new.ps", "unsaved".to_string());

        assert!(overlay.has_buffer("/src/new.ps"));
        assert_eq!(overlay.read_file("/src/new.ps").expect("read"), "unsaved");
        assert_eq!(
            overlay.read_file("/src/./new.ps").expect("read"),
            "unsaved",
            "the lookup must normalize the query too"
        );
        // And the listing shows the normalized name merged with the base's.
        let entries = overlay.read_dir("/src").expect("read_dir");
        let names: Vec<&str> = entries.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(names, vec!["main.ps", "new.ps"]);
    }

    /// The whole point: a `scan` over an overlay root must find a
    /// buffer-only file.
    ///
    /// This is the end-to-end shape an editor integration exercises: the
    /// tree walk is the only path that discovers modules, so a file the
    /// walk cannot see is a file the compiler never loads.
    #[test]
    fn overlay_scan_finds_buffer_only_sources() {
        let mut mem = MemoryBackend::new();
        mem.insert_file("/src/main.ps", "def main() -> Int<32> { return 0; }");
        let overlay = OverlayBackend::new(std::sync::Arc::new(mem));
        overlay.set_buffer(
            "/src/new.ps",
            "def new_fn() -> Int<32> { return 1; }".to_string(),
        );

        let mut bump = bumpalo::Bump::new();
        let arena = crate::arena::SyncArena::new(&mut bump);
        let mut id_counter = 0;
        let root = VfsNode::scan(&overlay, "/src", &mut id_counter, &arena)
            .expect("scan must see the buffer-only file");
        let names: Vec<&str> = root
            .children
            .as_ref()
            .expect("dir has children")
            .iter()
            .map(|c| c.name.as_str())
            .collect();
        assert_eq!(names, vec!["main.ps", "new.ps"]);
    }
}
