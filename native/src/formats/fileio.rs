//! Positioned file reads, Python-compatible file identity (`os.stat`,
//! `Path.resolve`), file hashes and the atomic publish that the caches use.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use sha2::{Digest, Sha256};

use super::error::{Error, Result};
use super::pyjson::Value;

pub const READ_BLOCK: usize = 4 * 1024 * 1024;

/// Read up to `buffer.len()` bytes at `offset`. Returns the count read,
/// which is short only at the end of the file.
pub fn read_at(file: &File, mut offset: u64, buffer: &mut [u8]) -> io::Result<usize> {
    let mut done = 0usize;
    while done < buffer.len() {
        #[cfg(unix)]
        let count = {
            use std::os::unix::fs::FileExt;
            file.read_at(&mut buffer[done..], offset)
        };
        #[cfg(windows)]
        let count = {
            use std::os::windows::fs::FileExt;
            file.seek_read(&mut buffer[done..], offset)
        };
        match count {
            Ok(0) => break,
            Ok(count) => {
                done += count;
                offset += count as u64;
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(done)
}

/// Read exactly what the file has at `offset`, up to `length` bytes.
pub fn read_vec(file: &File, offset: u64, length: usize) -> io::Result<Vec<u8>> {
    let mut buffer = vec![0u8; length];
    let count = read_at(file, offset, &mut buffer)?;
    buffer.truncate(count);
    Ok(buffer)
}

pub fn hex(digest: &[u8]) -> String {
    let mut text = String::with_capacity(digest.len() * 2);
    for byte in digest {
        text.push_str(&format!("{byte:02x}"));
    }
    text
}

pub fn sha256_hex(data: &[u8]) -> String {
    hex(&Sha256::digest(data))
}

/// SHA-256 of a whole file, read in bounded blocks.
pub fn sha256_file(path: &Path) -> Result<String> {
    let mut file = File::open(path).map_err(|error| Error::io(&error, path))?;
    let mut digest = Sha256::new();
    let mut buffer = vec![0u8; READ_BLOCK];
    loop {
        let count = file.read(&mut buffer).map_err(|error| Error::io(&error, path))?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    Ok(hex(&digest.finalize()))
}

/// The fields of `os.stat` that the packed reader and the caches compare.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Observation {
    pub device: u128,
    pub inode: u128,
    pub size: u64,
    pub mtime_ns: i128,
    pub ctime_ns: i128,
}

impl Observation {
    pub fn to_json(&self) -> Vec<(&'static str, Value)> {
        vec![
            ("device", Value::uint(self.device)),
            ("inode", Value::uint(self.inode)),
            ("size", Value::uint(self.size as u128)),
            ("mtime_ns", Value::int(self.mtime_ns)),
            ("ctime_ns", Value::int(self.ctime_ns)),
        ]
    }

    pub fn from_json(value: &Value) -> Result<Observation> {
        let field = |name: &str| -> Result<i128> {
            value
                .get(name.as_bytes())
                .ok_or_else(|| Error::value(format!("missing observation field {name}")))?
                .py_int()
        };
        Ok(Observation {
            device: field("device")? as u128,
            inode: field("inode")? as u128,
            size: field("size")? as u64,
            mtime_ns: field("mtime_ns")?,
            ctime_ns: field("ctime_ns")?,
        })
    }
}

/// `os.stat(path)` as CPython 3.13 reports these fields.
#[cfg(unix)]
pub fn stat(path: &Path) -> Result<Observation> {
    use std::os::unix::fs::MetadataExt;
    let metadata = fs::metadata(path).map_err(|error| Error::io(&error, path))?;
    Ok(Observation {
        device: metadata.dev() as u128,
        inode: metadata.ino() as u128,
        size: metadata.size(),
        mtime_ns: metadata.mtime() as i128 * 1_000_000_000 + metadata.mtime_nsec() as i128,
        ctime_ns: metadata.ctime() as i128 * 1_000_000_000 + metadata.ctime_nsec() as i128,
    })
}

/// `os.stat(path)` as CPython 3.13 reports these fields on Windows:
/// `st_dev` is the 64-bit volume serial number and `st_ino` the 128-bit file
/// ID (`FILE_ID_INFO`), `st_mtime_ns` the last write time, and `st_ctime_ns`
/// the creation time (CPython keeps the legacy value).
#[cfg(windows)]
pub fn stat(path: &Path) -> Result<Observation> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_BASIC_INFO, FILE_ID_INFO, FileBasicInfo, FileIdInfo, GetFileInformationByHandleEx,
    };
    let file = OpenOptions::new()
        .read(true)
        .custom_flags_backup()
        .open(path)
        .map_err(|error| Error::io(&error, path))?;
    let metadata = file.metadata().map_err(|error| Error::io(&error, path))?;
    let handle = file.as_raw_handle();
    let mut basic: FILE_BASIC_INFO = unsafe { std::mem::zeroed() };
    let mut ids: FILE_ID_INFO = unsafe { std::mem::zeroed() };
    let basic_ok = unsafe {
        GetFileInformationByHandleEx(
            handle as _,
            FileBasicInfo,
            &mut basic as *mut _ as *mut _,
            std::mem::size_of::<FILE_BASIC_INFO>() as u32,
        )
    } != 0;
    let ids_ok = unsafe {
        GetFileInformationByHandleEx(
            handle as _,
            FileIdInfo,
            &mut ids as *mut _ as *mut _,
            std::mem::size_of::<FILE_ID_INFO>() as u32,
        )
    } != 0;
    if !basic_ok || !ids_ok {
        let error = io::Error::last_os_error();
        return Err(Error::io(&error, path));
    }
    let to_ns = |filetime: i64| -> i128 {
        const SECS_BETWEEN_EPOCHS: i64 = 11_644_473_600;
        let seconds = filetime / 10_000_000 - SECS_BETWEEN_EPOCHS;
        let nanoseconds = (filetime % 10_000_000) * 100;
        seconds as i128 * 1_000_000_000 + nanoseconds as i128
    };
    let id = u128::from_le_bytes(ids.FileId.Identifier);
    Ok(Observation {
        device: ids.VolumeSerialNumber as u128,
        inode: id,
        size: metadata.len(),
        mtime_ns: to_ns(basic.LastWriteTime),
        ctime_ns: to_ns(basic.CreationTime),
    })
}

#[cfg(windows)]
trait BackupSemantics {
    fn custom_flags_backup(&mut self) -> &mut Self;
}

#[cfg(windows)]
impl BackupSemantics for OpenOptions {
    fn custom_flags_backup(&mut self) -> &mut Self {
        use std::os::windows::fs::OpenOptionsExt;
        // FILE_FLAG_BACKUP_SEMANTICS, as CPython opens the file for stat.
        self.custom_flags(0x0200_0000).access_mode(0x80)
    }
}

/// `Path(path).resolve()` (CPython 3.13 `posixpath.realpath`, `strict=False`).
#[cfg(unix)]
pub fn resolve(path: &Path) -> Result<PathBuf> {
    use std::collections::HashMap;
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;
    let text = path.as_os_str().as_bytes();
    let split = |bytes: &[u8]| -> Vec<Vec<u8>> { bytes.split(|byte| *byte == b'/').map(<[u8]>::to_vec).collect() };
    let mut rest: Vec<Option<Vec<u8>>> = split(text).into_iter().rev().map(Some).collect();
    let mut part_count = rest.len();
    let mut resolved: Vec<u8> = if text.starts_with(b"/") {
        b"/".to_vec()
    } else {
        std::env::current_dir()
            .map_err(|error| Error::io_plain(&error))?
            .as_os_str()
            .as_bytes()
            .to_vec()
    };
    let mut seen: HashMap<Vec<u8>, Option<Vec<u8>>> = HashMap::new();
    while part_count > 0 {
        let Some(name) = rest.pop() else { break };
        let Some(name) = name else {
            if let Some(Some(link)) = rest.pop() {
                seen.insert(link, Some(resolved.clone()));
            }
            continue;
        };
        part_count -= 1;
        if name.is_empty() || name == b"." {
            continue;
        }
        if name == b".." {
            resolved = match resolved.iter().rposition(|byte| *byte == b'/') {
                Some(0) | None => b"/".to_vec(),
                Some(index) => resolved[..index].to_vec(),
            };
            continue;
        }
        let mut new_path = resolved.clone();
        if new_path != b"/" {
            new_path.push(b'/');
        }
        new_path.extend_from_slice(&name);
        let os_path = Path::new(OsStr::from_bytes(&new_path));
        match fs::symlink_metadata(os_path) {
            Ok(metadata) if !metadata.file_type().is_symlink() => {
                resolved = new_path;
                continue;
            }
            Ok(_) => {
                if let Some(known) = seen.get(&new_path) {
                    resolved = known.clone().unwrap_or(new_path);
                    continue;
                }
                match fs::read_link(os_path) {
                    Ok(target) => {
                        let target = target.as_os_str().as_bytes().to_vec();
                        if target.starts_with(b"/") {
                            resolved = b"/".to_vec();
                        }
                        seen.insert(new_path.clone(), None);
                        rest.push(Some(new_path));
                        rest.push(None);
                        let parts = split(&target);
                        part_count += parts.len();
                        for part in parts.into_iter().rev() {
                            rest.push(Some(part));
                        }
                    }
                    Err(_) => resolved = new_path,
                }
            }
            Err(_) => resolved = new_path,
        }
    }
    Ok(PathBuf::from(OsStr::from_bytes(&resolved)))
}

/// `Path(path).resolve()` on Windows: the final path name of an existing
/// file, without the `\\?\` prefix (as `ntpath.realpath`).
#[cfg(windows)]
pub fn resolve(path: &Path) -> Result<PathBuf> {
    match fs::canonicalize(path) {
        Ok(found) => {
            let text = found.to_string_lossy().into_owned();
            if let Some(rest) = text.strip_prefix(r"\\?\UNC\") {
                return Ok(PathBuf::from(format!(r"\\{rest}")));
            }
            if let Some(rest) = text.strip_prefix(r"\\?\") {
                return Ok(PathBuf::from(rest));
            }
            Ok(found)
        }
        Err(_) => {
            let absolute = std::path::absolute(path).map_err(|error| Error::io_plain(&error))?;
            Ok(absolute)
        }
    }
}

static COUNTER: AtomicU64 = AtomicU64::new(0);

/// A random 32-digit hex name, as `uuid.uuid4().hex` gives for temporary
/// files. Only uniqueness matters here.
pub fn unique_hex() -> String {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|time| time.as_nanos())
        .unwrap_or(0);
    let count = COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut parts = [0u64; 2];
    for (index, part) in parts.iter_mut().enumerate() {
        let mut hasher = RandomState::new().build_hasher();
        hasher.write_u128(now);
        hasher.write_u64(count);
        hasher.write_u32(std::process::id());
        hasher.write_usize(index);
        *part = hasher.finish();
    }
    format!("{:016x}{:016x}", parts[0], parts[1])
}

/// The time now in nanoseconds, as `time.time_ns()`.
pub fn time_ns() -> i128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|time| time.as_nanos() as i128)
        .unwrap_or(0)
}

/// Write `data` to `target` atomically, as the Python caches do: a new
/// temporary file (`O_EXCL`, mode 0600) beside it, `fsync`, `os.replace`,
/// then `fsync` of the folder where the system allows it.
pub fn publish(target: &Path, data: &[u8]) -> Result<()> {
    let parent = target.parent().map(Path::to_path_buf).unwrap_or_else(|| PathBuf::from("."));
    fs::create_dir_all(&parent).map_err(|error| Error::io(&error, &parent))?;
    let name = target
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    let temporary = parent.join(format!(".{name}.{}.tmp", unique_hex()));
    let result = (|| -> Result<()> {
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options.open(&temporary).map_err(|error| Error::io(&error, &temporary))?;
        file.write_all(data).map_err(|error| Error::io(&error, &temporary))?;
        file.flush().map_err(|error| Error::io(&error, &temporary))?;
        file.sync_all().map_err(|error| Error::io(&error, &temporary))?;
        drop(file);
        fs::rename(&temporary, target).map_err(|error| Error::io(&error, target))?;
        #[cfg(unix)]
        if let Ok(directory) = File::open(&parent) {
            let _ = directory.sync_all();
        }
        Ok(())
    })();
    let _ = fs::remove_file(&temporary);
    result
}
