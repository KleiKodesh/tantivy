use std::io::{self, Write};
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, Mutex};

use common::file_slice::FileHandle;
use common::HasLen;

use super::error::{DeleteError, OpenReadError, OpenWriteError};
use super::{
    AntiCallToken, Directory, OwnedBytes, RamDirectory, TerminatingWrite, WatchCallback,
    WatchHandle, WritePtr,
};

/// A directory in memory whose reads and writes fail when told to, with the
/// kind of I/O error given (`None`: they work). Files open already fail too.
#[derive(Clone, Debug, Default)]
pub(crate) struct FailingDirectory {
    inner: RamDirectory,
    pub reads: Arc<Mutex<Option<io::ErrorKind>>>,
    pub writes: Arc<Mutex<Option<io::ErrorKind>>>,
}

fn check(kind: &Mutex<Option<io::ErrorKind>>) -> io::Result<()> {
    match *kind.lock().unwrap() {
        Some(kind) => Err(io::Error::new(kind, "told to fail")),
        None => Ok(()),
    }
}

#[derive(Debug)]
struct FailingFile {
    inner: Arc<dyn FileHandle>,
    reads: Arc<Mutex<Option<io::ErrorKind>>>,
}

impl HasLen for FailingFile {
    fn len(&self) -> usize {
        self.inner.len()
    }
}

impl FileHandle for FailingFile {
    fn read_bytes(&self, range: Range<usize>) -> io::Result<OwnedBytes> {
        check(&self.reads)?;
        self.inner.read_bytes(range)
    }
}

struct FailingWriter {
    inner: WritePtr,
    writes: Arc<Mutex<Option<io::ErrorKind>>>,
}

impl Write for FailingWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        check(&self.writes)?;
        self.inner.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        check(&self.writes)?;
        self.inner.flush()
    }
}

impl TerminatingWrite for FailingWriter {
    fn terminate_ref(&mut self, token: AntiCallToken) -> io::Result<()> {
        check(&self.writes)?;
        self.inner.terminate_ref(token)
    }
}

impl Directory for FailingDirectory {
    fn get_file_handle(&self, path: &Path) -> Result<Arc<dyn FileHandle>, OpenReadError> {
        Ok(Arc::new(FailingFile {
            inner: self.inner.get_file_handle(path)?,
            reads: self.reads.clone(),
        }))
    }

    fn delete(&self, path: &Path) -> Result<(), DeleteError> {
        self.inner.delete(path)
    }

    fn exists(&self, path: &Path) -> Result<bool, OpenReadError> {
        self.inner.exists(path)
    }

    fn open_write(&self, path: &Path) -> Result<WritePtr, OpenWriteError> {
        Ok(WritePtr::new(Box::new(FailingWriter {
            inner: self.inner.open_write(path)?,
            writes: self.writes.clone(),
        })))
    }

    fn atomic_read(&self, path: &Path) -> Result<Vec<u8>, OpenReadError> {
        self.inner.atomic_read(path)
    }

    fn atomic_write(&self, path: &Path, data: &[u8]) -> io::Result<()> {
        self.inner.atomic_write(path, data)
    }

    fn sync_directory(&self) -> io::Result<()> {
        self.inner.sync_directory()
    }

    fn watch(&self, watch_callback: WatchCallback) -> crate::Result<WatchHandle> {
        self.inner.watch(watch_callback)
    }
}
