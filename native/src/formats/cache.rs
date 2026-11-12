//! `member_cache.PackedTiffMemberCache` and
//! `verification_cache.VerificationReceiptStore`: the same keys, files and
//! JSON bytes as the Python reference, so caches written by either one are
//! read by the other.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use super::error::{Error, Kind, Result};
use super::fileio::{self, Observation};
use super::packed::State;
use super::paths;
use super::pyjson::{self, Value};

static LOCKS: OnceLock<Mutex<HashMap<String, Arc<Mutex<()>>>>> = OnceLock::new();

/// One lock per cache file, shared by all threads, as the class-level locks
/// of the Python reference.
fn lock_for(key: &str) -> Arc<Mutex<()>> {
    let locks = LOCKS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = locks.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    guard.entry(key.to_string()).or_insert_with(|| Arc::new(Mutex::new(()))).clone()
}

/// `Path(root).expanduser().resolve()`.
pub fn cache_root(root: &Path) -> Result<PathBuf> {
    fileio::resolve(&expand_user(root))
}

fn expand_user(path: &Path) -> PathBuf {
    let text = paths::os_to_wtf8(path);
    if text == b"~" || text.starts_with(b"~/") || (cfg!(windows) && text.starts_with(b"~\\")) {
        let home = if cfg!(windows) {
            std::env::var_os("USERPROFILE")
        } else {
            std::env::var_os("HOME")
        };
        if let Some(home) = home {
            let mut output = PathBuf::from(home);
            if text.len() > 2 {
                output.push(paths::wtf8_to_os(&text[2..]));
            }
            return output;
        }
    }
    path.to_path_buf()
}

// ---------------------------------------------------------------- members

struct MemberSpec {
    name: Vec<u8>,
    digest: String,
    size: u64,
    prefetched: Option<Vec<u8>>,
}

/// `member_cache._validated_digest`.
fn validated_digest(value: Option<&Value>) -> Result<String> {
    let invalid = || Error::value("the packed TIFF member has no valid SHA-256 hash");
    let Some(Value::Str(text)) = value else {
        return Err(invalid());
    };
    let points: Vec<u32> = pyjson::code_points(text).collect();
    if points.len() != 64 {
        return Err(invalid());
    }
    let mut output = String::with_capacity(64);
    for point in points {
        let character = char::from_u32(point).ok_or_else(invalid)?.to_ascii_lowercase();
        if !character.is_ascii_hexdigit() {
            return Err(invalid());
        }
        output.push(character);
    }
    Ok(output)
}

fn member_spec(state: &State, name: &[u8]) -> Result<MemberSpec> {
    let (normalized, size, prefetched) = match state.member_size(name) {
        Some(size) => (name.to_vec(), size, None),
        None => {
            let data = state.read_member(name, true)?;
            let normalized: Vec<u8> = name.iter().map(|byte| if *byte == b'\\' { b'/' } else { *byte }).collect();
            let size = state
                .member_size(&normalized)
                .ok_or_else(|| Error::key(Value::Str(normalized.clone())))?;
            (normalized, size, Some(data))
        }
    };
    let hashes = match &state.hashes {
        Value::Object(_) => &state.hashes,
        _ => return Err(Error::value("the packed TIFF member has no SHA-256 hash")),
    };
    let Some(digest) = hashes.get(&normalized) else {
        return Err(Error::value("the packed TIFF member has no SHA-256 hash"));
    };
    Ok(MemberSpec {
        name: normalized,
        digest: validated_digest(Some(digest))?,
        size,
        prefetched,
    })
}

fn member_target(root: &Path, state: &State, spec: &MemberSpec) -> PathBuf {
    let key_data = Value::object(vec![
        ("file", state.identity.clone()),
        ("member_sha256", Value::from_str(&spec.digest)),
    ]);
    let key = fileio::sha256_hex(&pyjson::dumps_compact_sorted(&key_data));
    root.join(&key[..2]).join(format!("{key}.member"))
}

/// `PackedTiffMemberCache.target_path`.
pub fn target_path(root: &Path, state: &State, name: &[u8]) -> Result<PathBuf> {
    state.assert_unchanged()?;
    let spec = member_spec(state, name)?;
    Ok(member_target(root, state, &spec))
}

fn matches(path: &Path, spec: &MemberSpec) -> bool {
    match fs::metadata(path) {
        Ok(metadata) if metadata.len() == spec.size => {
            fileio::sha256_file(path).is_ok_and(|digest| digest == spec.digest)
        }
        _ => false,
    }
}

/// `PackedTiffMemberCache.materialize`: one complete, hash-checked member
/// as a local file.
pub fn materialize(root: &Path, state: &State, name: &[u8]) -> Result<PathBuf> {
    state.assert_unchanged()?;
    let spec = member_spec(state, name)?;
    let target = target_path(root, state, &spec.name)?;
    let lock = lock_for(&paths::display(&target));
    let _guard = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    state.assert_unchanged()?;
    if matches(&target, &spec) {
        state.assert_unchanged()?;
        return Ok(target);
    }
    let data = match spec.prefetched {
        Some(data) => data,
        None => state.read_member(&spec.name, true)?,
    };
    if data.len() as u64 != spec.size || fileio::sha256_hex(&data) != spec.digest {
        return Err(Error::value(format!(
            "packed TIFF data hash mismatch: {}",
            pyjson::wtf8_lossy(&spec.name)
        )));
    }
    state.assert_unchanged()?;
    fileio::publish(&target, &data)?;
    Ok(target)
}

// ---------------------------------------------------------------- receipts

pub const RECEIPT_FORMAT: &str = "nkcolor-verification-receipt-v1";
pub const MAX_RECEIPT_BYTES: u64 = 1024 * 1024;

/// `verification_cache.FileObservation`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileObservation {
    pub path: Vec<u8>,
    pub stat: Observation,
}

impl FileObservation {
    /// `FileObservation.capture`.
    pub fn capture(path: &Path) -> Result<FileObservation> {
        let expanded = expand_user(path);
        let resolved = fileio::resolve(&expanded)?;
        let metadata = fs::metadata(&resolved).map_err(|error| Error::io(&error, &resolved))?;
        if !metadata.is_file() {
            let mut error = Error::new(Kind::FileNotFound, paths::display(&resolved));
            error.path_argument = Some(paths::display(&resolved));
            return Err(error);
        }
        Ok(FileObservation {
            path: paths::os_to_wtf8(&resolved),
            stat: fileio::stat(&resolved)?,
        })
    }

    pub fn to_value(&self) -> Value {
        let mut fields = vec![("path", Value::Str(self.path.clone()))];
        fields.extend(self.stat.to_json());
        Value::object(fields)
    }
}

/// `verification_cache._integer`: None when Python raises.
fn receipt_integer(value: Option<&Value>) -> Option<i128> {
    let result = match value? {
        Value::Bool(_) => return None,
        Value::Float(number) => {
            if !number.is_finite() || number.fract() != 0.0 {
                return None;
            }
            *number as i128
        }
        Value::Int(text) => text.parse::<i128>().ok()?,
        Value::Str(_) => value?.py_int().ok()?,
        _ => return None,
    };
    if result < 0 { None } else { Some(result) }
}

/// `verification_cache._content_id`.
pub fn content_id(value: &Value) -> Result<String> {
    let Value::Str(text) = value else {
        return Err(Error::type_error("declared content ID must be a string"));
    };
    let text = pyjson::wtf8_lossy(text);
    let trimmed = text.trim_matches(|character: char| character.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&character));
    if trimmed.is_empty() {
        return Err(Error::value("declared content ID must not be empty"));
    }
    if trimmed.chars().count() > 1024 {
        return Err(Error::value("declared content ID is too long"));
    }
    Ok(trimmed.to_string())
}

fn finite_json(value: &Value) -> bool {
    match value {
        Value::Float(number) => number.is_finite(),
        Value::Array(items) => items.iter().all(finite_json),
        Value::Object(fields) => fields.iter().all(|(_, item)| finite_json(item)),
        _ => true,
    }
}

pub struct Receipt {
    pub observation: FileObservation,
    pub content_id: String,
    pub verified_at_ns: i128,
    pub details: Value,
}

impl Receipt {
    /// `VerificationReceipt.to_mapping`.
    pub fn to_value(&self) -> Value {
        Value::object(vec![
            ("format", Value::from_str(RECEIPT_FORMAT)),
            ("observation", self.observation.to_value()),
            ("declared_content_id", Value::from_str(&self.content_id)),
            ("verified_at_ns", Value::int(self.verified_at_ns)),
            ("details", self.details.clone()),
        ])
    }

    /// `VerificationReceipt.from_mapping`: None where Python raises.
    fn from_value(value: &Value) -> Option<Receipt> {
        value.as_object()?;
        if value.get(b"format")?.as_text() != Some(RECEIPT_FORMAT) {
            return None;
        }
        let observation = value.get(b"observation")?;
        let declared = value.get(b"declared_content_id")?;
        let verified_at_ns = receipt_integer(value.get(b"verified_at_ns"))?;
        let details = match value.get(b"details") {
            None => Value::Object(Vec::new()),
            Some(details @ Value::Object(_)) => details.clone(),
            Some(_) => return None,
        };
        if !finite_json(&details) {
            return None;
        }
        observation.as_object()?;
        for name in ["path", "device", "inode", "size", "mtime_ns", "ctime_ns"] {
            observation.get(name.as_bytes())?;
        }
        let path = match observation.get(b"path")? {
            Value::Str(text) if !text.is_empty() => text.clone(),
            _ => return None,
        };
        let field = |name: &str| receipt_integer(observation.get(name.as_bytes()));
        let stat = Observation {
            device: field("device")? as u128,
            inode: field("inode")? as u128,
            size: field("size")? as u64,
            mtime_ns: field("mtime_ns")?,
            ctime_ns: field("ctime_ns")?,
        };
        let content_id = content_id(declared).ok()?;
        Some(Receipt {
            observation: FileObservation { path, stat },
            content_id,
            verified_at_ns,
            details,
        })
    }
}

fn receipt_key(observation: &FileObservation, content_id: &str) -> String {
    let identity = Value::object(vec![
        ("observation", observation.to_value()),
        ("declared_content_id", Value::from_str(content_id)),
    ]);
    fileio::sha256_hex(&pyjson::dumps_compact_sorted(&identity))
}

fn receipt_file(root: &Path, observation: &FileObservation, content_id: &str) -> PathBuf {
    let key = receipt_key(observation, content_id);
    root.join(&key[..2]).join(format!("{key}.json"))
}

/// `VerificationReceiptStore.receipt_path`.
pub fn receipt_path(root: &Path, path: &Path, declared: &Value) -> Result<PathBuf> {
    let observation = FileObservation::capture(path)?;
    let content = content_id(declared)?;
    Ok(receipt_file(root, &observation, &content))
}

fn invalidate(path: &Path) {
    let _ = fs::remove_file(path);
}

/// `VerificationReceiptStore._lookup_observation`.
fn lookup_observation(root: &Path, observation: &FileObservation, content: &str) -> Option<Receipt> {
    let path = receipt_file(root, observation, content);
    let metadata = match fs::metadata(&path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return None,
        Err(_) => {
            invalidate(&path);
            return None;
        }
    };
    if metadata.len() > MAX_RECEIPT_BYTES {
        invalidate(&path);
        return None;
    }
    let data = match fs::read(&path) {
        Ok(data) => data,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return None,
        Err(_) => {
            invalidate(&path);
            return None;
        }
    };
    let receipt = pyjson::loads(&data, pyjson::Source::Utf8Text)
        .ok()
        .and_then(|value| Receipt::from_value(&value));
    let Some(receipt) = receipt else {
        invalidate(&path);
        return None;
    };
    if receipt.observation != *observation || receipt.content_id != content {
        invalidate(&path);
        return None;
    }
    Some(receipt)
}

/// `VerificationReceiptStore.lookup`.
pub fn lookup(root: &Path, path: &Path, declared: &Value) -> Result<Option<Receipt>> {
    let content = content_id(declared)?;
    let observation = FileObservation::capture(path)?;
    Ok(lookup_observation(root, &observation, &content))
}

/// The start of `VerificationReceiptStore.verify`: the content ID, the
/// observation and the receipt file, which names the lock.
pub fn locate(root: &Path, path: &Path, declared: &Value) -> Result<(FileObservation, String, PathBuf)> {
    let content = content_id(declared)?;
    let observation = FileObservation::capture(path)?;
    let target = receipt_file(root, &observation, &content);
    Ok((observation, content, target))
}

/// `VerificationReceiptStore._lookup_observation`.
pub fn find(root: &Path, observation: &FileObservation, content: &str) -> Option<Receipt> {
    lookup_observation(root, observation, content)
}

/// The end of `VerificationReceiptStore.verify`: check that the file did not
/// change, then publish the receipt.
pub fn finish(
    root: &Path,
    path: &Path,
    observation: FileObservation,
    content: String,
    details: Value,
) -> Result<Receipt> {
    if details.as_object().is_none() {
        return Err(Error::type_error("verification details must be an object"));
    }
    if !finite_json(&details) {
        return Err(Error::value("verification details must contain finite numbers"));
    }
    let current = FileObservation::capture(path)?;
    if current != observation {
        return Err(Error::runtime("the file changed during verification"));
    }
    let receipt = Receipt {
        observation,
        content_id: content,
        verified_at_ns: fileio::time_ns(),
        details,
    };
    let target = receipt_file(root, &receipt.observation, &receipt.content_id);
    let encoded = pyjson::member_json(&receipt.to_value());
    if encoded.len() as u64 > MAX_RECEIPT_BYTES {
        return Err(Error::value("verification receipt is too large"));
    }
    fileio::publish(&target, &encoded)?;
    Ok(receipt)
}

/// `VerificationReceiptStore.verify` with `PackedTiffReader.verify_all` as
/// the verifier, as `CaptureBundle.verify` runs it.
/// Returns the receipt, and true when this call ran the full check (false
/// when it found a receipt).
pub fn verify_packed(root: &Path, path: &Path, declared: &Value, state: &State, force: bool) -> Result<(Receipt, bool)> {
    let content = content_id(declared)?;
    let observation = FileObservation::capture(path)?;
    let receipt_target = receipt_file(root, &observation, &content);
    let lock = lock_for(&paths::display(&receipt_target));
    let _guard = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if !force {
        if let Some(found) = lookup_observation(root, &observation, &content) {
            return Ok((found, false));
        }
    }
    state.verify_all(true)?;
    let details = Value::object(vec![
        ("members", Value::uint(state.members.len() as u128)),
        ("pixels", Value::Bool(true)),
    ]);
    Ok((finish(root, path, observation, content, details)?, true))
}
