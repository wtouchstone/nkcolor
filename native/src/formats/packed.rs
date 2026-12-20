//! The nkcolor packed TIFF: open and verify (`packed_reader`), write, pack a
//! capture and reduce a copy (`packed_tiff`), with the Python reference's
//! checks in the reference's order.

use std::fs::{self, File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use super::error::{Error, Kind, Result};
use super::fileio::{self, Observation};
use super::paths;
use super::pyjson::{self, Value};
use super::tiff::{self, PageInfo, Tiff};
use super::zipfmt::{self, Region};

pub const PACKED_TAG: u16 = 65000;
pub const MAGIC: &[u8] = b"NKCOLOR-PACKED-TIFF\0\x01";
pub const FORMAT_V1: &[u8] = b"nkcolor-packed-tiff-v1";
pub const FORMAT_V2: &[u8] = b"nkcolor-packed-tiff-v2";
const MANIFEST: &[u8] = b"nikon-metadata/manifest.json";
const DESCRIPTOR: &[u8] = b"packed.json";
const INCOMPLETE: &str = "the packed TIFF metadata is incomplete";
const CHANGED_AFTER: &str = "the packed TIFF changed after it was opened";

// ---------------------------------------------------------------- names

/// `packed_tiff._safe_name`: a relative POSIX path without `..`, drive
/// parts or an empty name, normalized as `PurePosixPath` does.
pub fn safe_name(name: &[u8]) -> Result<Vec<u8>> {
    let replaced: Vec<u8> = name.iter().map(|byte| if *byte == b'\\' { b'/' } else { *byte }).collect();
    let unsafe_error = || {
        Error::value(format!(
            "unsafe packed TIFF path: {}",
            pyjson::wtf8_lossy(name)
        ))
    };
    if replaced.starts_with(b"/") {
        return Err(unsafe_error());
    }
    let parts: Vec<&[u8]> = replaced
        .split(|byte| *byte == b'/')
        .filter(|part| !part.is_empty() && *part != b".")
        .collect();
    if parts.is_empty() || parts.iter().any(|part| *part == b".." || part.ends_with(b":")) {
        return Err(unsafe_error());
    }
    Ok(parts.join(&b'/'))
}

fn convert_paths(value: &Value, map: &[(Vec<u8>, Vec<u8>)]) -> Value {
    match value {
        Value::Object(fields) => Value::Object(
            fields
                .iter()
                .map(|(key, item)| (key.clone(), convert_paths(item, map)))
                .collect(),
        ),
        Value::Array(items) => Value::Array(items.iter().map(|item| convert_paths(item, map)).collect()),
        Value::Str(text) => match map.iter().find(|(name, _)| name == text) {
            Some((_, portable)) => Value::Str(portable.clone()),
            None => value.clone(),
        },
        other => other.clone(),
    }
}

/// `packed_tiff._portable_manifest`: the manifest with ZIP path separators,
/// and the map from each stored name to its portable name.
pub fn portable_manifest(manifest: &Value) -> Result<(Value, Vec<(Vec<u8>, Vec<u8>)>)> {
    let hashes = match manifest.get(b"sha256") {
        Some(Value::Object(fields)) => fields,
        _ => return Err(Error::value("capture manifest has no file hashes")),
    };
    let mut map: Vec<(Vec<u8>, Vec<u8>)> = Vec::with_capacity(hashes.len());
    for (name, _) in hashes {
        map.push((name.clone(), safe_name(name)?));
    }
    let mut portable_names: Vec<&Vec<u8>> = map.iter().map(|(_, portable)| portable).collect();
    portable_names.sort();
    portable_names.dedup();
    if portable_names.len() != map.len() {
        return Err(Error::value("capture manifest contains duplicate portable paths"));
    }
    let mut portable = convert_paths(manifest, &map);
    let renamed = Value::Object(
        hashes
            .iter()
            .zip(&map)
            .map(|((_, digest), (_, portable_name))| (portable_name.clone(), digest.clone()))
            .collect(),
    );
    portable.insert(b"sha256", renamed);
    Ok((portable, map))
}

/// `packed_tiff._portable_hashes`.
pub fn portable_hashes(value: Option<&Value>) -> Result<Value> {
    let Some(Value::Object(fields)) = value else {
        return Err(Error::value("the packed TIFF has no file hashes"));
    };
    let mut output: Vec<(Vec<u8>, Value)> = Vec::with_capacity(fields.len());
    for (raw, digest) in fields {
        let name = safe_name(raw)?;
        if output.iter().any(|(known, _)| *known == name) {
            return Err(Error::value(format!(
                "the packed TIFF manifest contains a duplicate path: {}",
                pyjson::wtf8_lossy(&name)
            )));
        }
        output.push((name, digest.clone()));
    }
    Ok(Value::Object(output))
}

fn sorted_repr(names: &mut Vec<Vec<u8>>) -> String {
    names.sort();
    let parts: Vec<String> = names.iter().map(|name| pyjson::str_repr(name)).collect();
    format!("[{}]", parts.join(", "))
}

// ---------------------------------------------------------------- open

pub struct Member {
    pub name: Vec<u8>,
    pub archive_name: Vec<u8>,
    pub size: u64,
    pub compressed_size: u64,
    pub compression: u16,
    pub crc32: u32,
}

pub struct Identity {
    pub path: PathBuf,
    pub observation: Observation,
    pub tag_offset: u64,
    pub tag_size: u64,
    pub descriptor_sha256: String,
    pub pixel_sha256: Option<String>,
}

impl Identity {
    /// `dataclasses.asdict(PackedTiffIdentity)`, in field order.
    pub fn to_value(&self) -> Value {
        Value::object(vec![
            ("path", paths::path_value(&self.path)),
            ("device", Value::uint(self.observation.device)),
            ("inode", Value::uint(self.observation.inode)),
            ("size", Value::uint(self.observation.size as u128)),
            ("modified_ns", Value::int(self.observation.mtime_ns)),
            ("changed_ns", Value::int(self.observation.ctime_ns)),
            ("tag_offset", Value::uint(self.tag_offset as u128)),
            ("tag_size", Value::uint(self.tag_size as u128)),
            ("descriptor_sha256", Value::from_str(&self.descriptor_sha256)),
            (
                "pixel_sha256",
                match &self.pixel_sha256 {
                    Some(text) => Value::Str(text.as_bytes().to_vec()),
                    None => Value::Null,
                },
            ),
        ])
    }
}

/// An open packed TIFF: what `PackedTiffReader.open` holds.
pub struct Reader {
    pub path: PathBuf,
    pub tag_offset: u64,
    pub tag_size: u64,
    pub descriptor: Value,
    pub capture_manifest: Value,
    pub members: Vec<Member>,
    pub identity: Identity,
}

fn open_file(path: &Path) -> Result<File> {
    File::open(path).map_err(|error| Error::io(&error, path))
}

fn read_member_bytes(region: &Region, entry: &zipfmt::Entry) -> Result<Vec<u8>> {
    let mut output = Vec::with_capacity(entry.file_size.min(1 << 30) as usize);
    zipfmt::read_entry(region, entry, &mut |block| {
        output.extend_from_slice(block);
        Ok(())
    })?;
    Ok(output)
}

fn format_value(value: Option<&Value>) -> Result<Option<&[u8]>> {
    match value {
        Some(Value::Array(_)) => Err(Error::type_error("unhashable type: 'list'")),
        Some(Value::Object(_)) => Err(Error::type_error("unhashable type: 'dict'")),
        Some(Value::Str(text)) if text == FORMAT_V1 || text == FORMAT_V2 => Ok(Some(text)),
        _ => Ok(None),
    }
}

/// `PackedTiffReader.open`.
pub fn open(path: &Path) -> Result<Reader> {
    let before = fileio::stat(path)?;
    let file = open_file(path)?;
    let tiff = Tiff::open(&file)?;
    if tiff.page_count()? != 1 {
        return Err(Error::value("an nkcolor packed TIFF must contain exactly one image"));
    }
    let info = tiff.page_info()?;
    let samples = info.samples;
    let extrasamples = info.extrasamples.clone();
    if info.bits != Some(16) || !info.photometric_is_rgb()? || !(samples == 3 || samples == 4) {
        return Err(Error::value(
            "an nkcolor packed TIFF must contain one 16-bit RGB or RGBI image",
        ));
    }
    let page = tiff.page.as_ref().expect("page");
    let Some(tag) = page.tag(PACKED_TAG) else {
        return Err(Error::value("the TIFF has no nkcolor packed data"));
    };
    let tag_offset = tag.value_offset;
    let tag_size = tag.count;
    let header = fileio::read_vec(&file, tag_offset, MAGIC.len()).map_err(|error| Error::io_plain(&error))?;
    if header != MAGIC {
        return Err(Error::value("invalid nkcolor packed TIFF header"));
    }
    drop(file);
    if tag_size < MAGIC.len() as u64 {
        return Err(Error::value("invalid nkcolor packed TIFF header"));
    }
    let zip_file = open_file(path)?;
    let region = Region {
        file: &zip_file,
        offset: tag_offset + MAGIC.len() as u64,
        size: tag_size - MAGIC.len() as u64,
    };
    let archive = zipfmt::open(&region)?;
    let mut entries: Vec<(Vec<u8>, &zipfmt::Entry)> = Vec::new();
    for entry in &archive.entries {
        if zipfmt::is_dir(&entry.filename) {
            continue;
        }
        entries.push((safe_name(&entry.filename)?, entry));
    }
    let mut names: Vec<&Vec<u8>> = entries.iter().map(|(name, _)| name).collect();
    names.sort();
    let unique = {
        let mut copy = names.clone();
        copy.dedup();
        copy.len()
    };
    if unique != names.len() {
        return Err(Error::value("the packed TIFF contains duplicate paths"));
    }
    let find = |wanted: &[u8]| entries.iter().find(|(name, _)| name == wanted).map(|(_, entry)| *entry);
    let descriptor_entry = find(DESCRIPTOR).ok_or_else(|| Error::value(INCOMPLETE))?;
    let descriptor_bytes = read_member_bytes(&region, descriptor_entry)?;
    let manifest_entry = find(MANIFEST).ok_or_else(|| Error::value(INCOMPLETE))?;
    let manifest_bytes = read_member_bytes(&region, manifest_entry)?;
    drop(zip_file);

    let parse = |bytes: &[u8]| -> Result<Value> {
        match pyjson::loads(bytes, pyjson::Source::Bytes) {
            Ok(value @ Value::Object(_)) => Ok(value),
            Ok(_) => Err(Error::value(INCOMPLETE)),
            Err(error) if error.kind == Kind::Recursion => Err(error),
            Err(_) => Err(Error::value(INCOMPLETE)),
        }
    };
    let descriptor_raw = parse(&descriptor_bytes)?;
    let manifest_raw = parse(&manifest_bytes)?;
    let format = format_value(descriptor_raw.get(b"format"))?;
    let Some(format) = format else {
        return Err(Error::value("unsupported nkcolor packed TIFF format"));
    };
    if format == FORMAT_V1 && (samples != 3 || !extrasamples.is_empty()) {
        return Err(Error::value(
            "an old nkcolor packed TIFF must contain one plain 16-bit RGB image",
        ));
    }
    if format == FORMAT_V2
        && ((samples == 3 && !extrasamples.is_empty()) || (samples == 4 && extrasamples != [0]))
    {
        return Err(Error::value(
            "an nkcolor RGBI TIFF must mark infrared as an unspecified fourth sample",
        ));
    }
    let expected_channels: &[u8] = if samples == 4 { b"RGBI" } else { b"RGB" };
    if format == FORMAT_V2 {
        match descriptor_raw.get(b"pixel_channels") {
            None | Some(Value::Null) => {}
            Some(Value::Str(text)) if text == expected_channels => {}
            Some(_) => {
                return Err(Error::value(
                    "the packed TIFF channel description does not match its pixels",
                ));
            }
        }
    }
    let (capture_manifest, _map) = portable_manifest(&manifest_raw)?;
    let expected_files = portable_hashes(descriptor_raw.get(b"sha256"))?;
    let mut descriptor = descriptor_raw.clone();
    descriptor.insert(b"sha256", expected_files.clone());
    let expected_names: Vec<Vec<u8>> = expected_files
        .as_object()
        .map(|fields| fields.iter().map(|(name, _)| name.clone()).collect())
        .unwrap_or_default();
    let mut actual: Vec<Vec<u8>> = entries
        .iter()
        .map(|(name, _)| name.clone())
        .filter(|name| name != DESCRIPTOR)
        .collect();
    actual.sort();
    actual.dedup();
    let mut expected_sorted = expected_names.clone();
    expected_sorted.sort();
    expected_sorted.dedup();
    if actual != expected_sorted {
        let mut missing: Vec<Vec<u8>> = expected_sorted.iter().filter(|name| !actual.contains(name)).cloned().collect();
        let mut unexpected: Vec<Vec<u8>> = actual.iter().filter(|name| !expected_sorted.contains(name)).cloned().collect();
        return Err(Error::value(format!(
            "the packed TIFF file list does not match its manifest; missing={}; unexpected={}",
            sorted_repr(&mut missing),
            sorted_repr(&mut unexpected)
        )));
    }
    let members: Vec<Member> = entries
        .iter()
        .filter(|(name, _)| name != DESCRIPTOR)
        .map(|(name, entry)| Member {
            name: name.clone(),
            archive_name: entry.filename.clone(),
            size: entry.file_size,
            compressed_size: entry.compress_size,
            compression: entry.compress_type,
            crc32: entry.crc,
        })
        .collect();
    let after = fileio::stat(path)?;
    if before != after {
        return Err(Error::value("the packed TIFF changed while it was opened"));
    }
    let pixel_sha256 = match descriptor.get(b"pixel_sha256") {
        None | Some(Value::Null) => None,
        Some(value) => Some(value.py_str()),
    };
    let identity = Identity {
        path: fileio::resolve(path)?,
        observation: after,
        tag_offset,
        tag_size,
        descriptor_sha256: fileio::sha256_hex(&descriptor_bytes),
        pixel_sha256,
    };
    Ok(Reader {
        path: path.to_path_buf(),
        tag_offset,
        tag_size,
        descriptor,
        capture_manifest,
        members,
        identity,
    })
}

/// What later calls need from an open reader. Python keeps it as JSON text
/// (`PackedTiffReader._native_state`) and passes it back on each call.
pub struct State {
    pub path: PathBuf,
    pub tag_offset: u64,
    pub tag_size: u64,
    pub observation: Observation,
    /// (normalized name, archive name, size), in archive order.
    pub members: Vec<(Vec<u8>, Vec<u8>, u64)>,
    pub hashes: Value,
    pub pixel_sha256: Value,
    pub identity: Value,
}

impl Reader {
    pub fn state_value(&self) -> Value {
        Value::object(vec![
            ("path", paths::path_value(&self.path)),
            ("tag_offset", Value::uint(self.tag_offset as u128)),
            ("tag_size", Value::uint(self.tag_size as u128)),
            ("observation", Value::object(self.identity.observation.to_json())),
            (
                "members",
                Value::Array(
                    self.members
                        .iter()
                        .map(|member| {
                            Value::Array(vec![
                                Value::Str(member.name.clone()),
                                Value::Str(member.archive_name.clone()),
                                Value::uint(member.size as u128),
                            ])
                        })
                        .collect(),
                ),
            ),
            ("hashes", self.descriptor.get(b"sha256").cloned().unwrap_or(Value::Null)),
            (
                "pixel_sha256",
                self.descriptor.get(b"pixel_sha256").cloned().unwrap_or(Value::Null),
            ),
            ("identity", self.identity.to_value()),
        ])
    }
}

impl State {
    pub fn from_value(value: &Value) -> Result<State> {
        let field = |name: &str| -> Result<&Value> {
            value
                .get(name.as_bytes())
                .ok_or_else(|| Error::type_error(format!("the packed reader state has no {name}")))
        };
        let mut members = Vec::new();
        for item in field("members")?.as_array().cloned().unwrap_or_default() {
            let parts = item.as_array().cloned().unwrap_or_default();
            if parts.len() != 3 {
                return Err(Error::type_error("invalid packed reader state"));
            }
            members.push((
                parts[0].as_str_bytes().unwrap_or_default().to_vec(),
                parts[1].as_str_bytes().unwrap_or_default().to_vec(),
                parts[2].py_int()? as u64,
            ));
        }
        Ok(State {
            path: paths::value_to_path(field("path")?)?,
            tag_offset: field("tag_offset")?.py_int()? as u64,
            tag_size: field("tag_size")?.py_int()? as u64,
            observation: Observation::from_json(field("observation")?)?,
            members,
            hashes: field("hashes")?.clone(),
            pixel_sha256: field("pixel_sha256")?.clone(),
            identity: field("identity")?.clone(),
        })
    }

    /// `PackedTiffReader._assert_unchanged`.
    pub fn assert_unchanged(&self) -> Result<()> {
        if fileio::stat(&self.path)? != self.observation {
            return Err(Error::value(CHANGED_AFTER));
        }
        Ok(())
    }

    fn member(&self, name: &[u8]) -> Option<&(Vec<u8>, Vec<u8>, u64)> {
        self.members.iter().find(|(known, _, _)| known == name)
    }

    pub fn member_size(&self, name: &[u8]) -> Option<u64> {
        self.member(name).map(|(_, _, size)| *size)
    }

    /// `PackedTiffReader._archive`: run `work` on a freshly opened archive,
    /// checking the file before and after.
    fn with_archive<T>(&self, work: impl FnOnce(&Region, &zipfmt::Archive) -> Result<T>) -> Result<T> {
        self.assert_unchanged()?;
        let file = open_file(&self.path)?;
        let region = Region {
            file: &file,
            offset: self.tag_offset + MAGIC.len() as u64,
            size: self.tag_size.saturating_sub(MAGIC.len() as u64),
        };
        let archive = zipfmt::open(&region)?;
        let result = work(&region, &archive)?;
        drop(file);
        self.assert_unchanged()?;
        Ok(result)
    }

    fn entry<'a>(&self, archive: &'a zipfmt::Archive, name: &[u8]) -> Result<&'a zipfmt::Entry> {
        let archive_name = &self.member(name).expect("known member").1;
        archive.find(archive_name).ok_or_else(|| Error::value(CHANGED_AFTER))
    }

    /// `PackedTiffReader.read_member`.
    pub fn read_member(&self, name: &[u8], verify: bool) -> Result<Vec<u8>> {
        let normalized = safe_name(name)?;
        if self.member(&normalized).is_none() {
            return Err(Error::key(Value::Str(normalized)));
        }
        let data = self.with_archive(|region, archive| {
            let entry = self.entry(archive, &normalized)?;
            read_member_bytes(region, entry)
        })?;
        if verify {
            self.check_digest(&normalized, &fileio::sha256_hex(&data))?;
        }
        Ok(data)
    }

    fn check_digest(&self, name: &[u8], digest: &str) -> Result<()> {
        let expected = self.hashes.index(name)?;
        if expected.as_str_bytes() != Some(digest.as_bytes()) {
            return Err(Error::value(format!(
                "packed TIFF data hash mismatch: {}",
                pyjson::wtf8_lossy(name)
            )));
        }
        Ok(())
    }

    /// `read_packed_tiff`: every member, in archive order, and then the
    /// pixel check when `verify` is set.
    pub fn read_all(&self, verify: bool) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
        let mut files = Vec::with_capacity(self.members.len());
        for (name, _, _) in &self.members {
            files.push((name.clone(), self.read_member(name, verify)?));
        }
        if verify {
            self.verify_pixels()?;
        }
        Ok(files)
    }

    /// `PackedTiffReader.verify_all`.
    pub fn verify_all(&self, include_pixels: bool) -> Result<()> {
        self.with_archive(|region, archive| {
            for (name, _, _) in &self.members {
                let entry = self.entry(archive, name)?;
                let mut digest = Sha256::new();
                zipfmt::read_entry(region, entry, &mut |block| {
                    digest.update(block);
                    Ok(())
                })?;
                self.check_digest(name, &fileio::hex(&digest.finalize()))?;
            }
            Ok(())
        })?;
        if include_pixels {
            self.verify_pixels()?;
        }
        Ok(())
    }

    /// `PackedTiffReader.verify_pixels`.
    pub fn verify_pixels(&self) -> Result<()> {
        let digest = pixel_hash_file(&self.path)?;
        if self.pixel_sha256.as_str_bytes() != Some(digest.as_bytes()) {
            return Err(Error::value("packed TIFF pixel hash mismatch"));
        }
        self.assert_unchanged()
    }
}

// ---------------------------------------------------------------- pixels

fn pixel_digest_start(dtype: &str, shape: &[u64]) -> Sha256 {
    let mut digest = Sha256::new();
    digest.update(dtype.as_bytes());
    for value in shape {
        digest.update(value.to_le_bytes());
    }
    digest
}

/// `packed_reader._pixel_hash`: SHA-256 of the dtype name, the shape as
/// little-endian 64-bit integers, and the pixel bytes of the first page as
/// `asarray(out="memmap")` gives them.
pub fn pixel_hash_file(path: &Path) -> Result<String> {
    let file = open_file(path)?;
    let tiff = Tiff::open(&file)?;
    if tiff.page.is_none() {
        return Err(Error::new(Kind::Index, "index out of range"));
    }
    let info = tiff.page_info()?;
    let source = tiff.pixel_source(&info)?;
    let mut digest = pixel_digest_start(&source.dtype, &source.shape);
    tiff.stream_pixels(&info, &source, &mut |block| {
        digest.update(block);
        Ok(())
    })?;
    Ok(fileio::hex(&digest.finalize()))
}

/// `packed_tiff.is_packed_tiff`.
pub fn is_packed(path: &Path) -> bool {
    (|| -> Result<bool> {
        let file = open_file(path)?;
        let tiff = Tiff::open(&file)?;
        let Some(page) = tiff.page.as_ref() else {
            return Ok(false);
        };
        let Some(tag) = page.tag(PACKED_TAG) else {
            return Ok(false);
        };
        if tag.count < MAGIC.len() as u64 {
            return Ok(false);
        }
        let header = fileio::read_vec(&file, tag.value_offset, MAGIC.len()).map_err(|error| Error::io_plain(&error))?;
        Ok(header == MAGIC)
    })()
    .unwrap_or(false)
}

// ---------------------------------------------------------------- writing

/// Produces the pixel rows of a new packed TIFF, in order.
pub trait RowSource {
    fn height(&self) -> u64;
    fn width(&self) -> u64;
    fn channels(&self) -> u64;
    /// Fill `output` with `rows` rows starting at `start`, as little-endian
    /// 16-bit samples.
    fn rows(&mut self, start: u64, rows: u64, output: &mut [u8]) -> Result<()>;
}

pub struct MemoryRows {
    pub height: u64,
    pub width: u64,
    pub channels: u64,
    pub data: Vec<u8>,
}

impl RowSource for MemoryRows {
    fn height(&self) -> u64 {
        self.height
    }
    fn width(&self) -> u64 {
        self.width
    }
    fn channels(&self) -> u64 {
        self.channels
    }
    fn rows(&mut self, start: u64, rows: u64, output: &mut [u8]) -> Result<()> {
        let row_bytes = (self.width * self.channels * 2) as usize;
        let begin = start as usize * row_bytes;
        output.copy_from_slice(&self.data[begin..begin + rows as usize * row_bytes]);
        Ok(())
    }
}

/// `tifffile.imwrite`'s resolution for the packed TIFF: `(float(dpi),
/// float(dpi))` with unit INCH when `scan_dpi` is truthy.
fn resolution(scan_dpi: Option<&Value>) -> Result<Option<(u32, u32)>> {
    match scan_dpi {
        Some(value) if value.truthy() => Ok(Some(tiff::rational(value.py_float()?)?)),
        _ => Ok(None),
    }
}

/// The ZIP payload for these entries plus `packed.json`, and the names
/// check of `_write_packed_pixels`.
fn payload(entries: &[(Vec<u8>, Vec<u8>)], descriptor: &Value, check: bool) -> Result<Vec<u8>> {
    let descriptor_bytes = pyjson::member_json(descriptor);
    let mut archive: Vec<(Vec<u8>, &[u8])> = entries
        .iter()
        .filter(|(name, _)| name != DESCRIPTOR)
        .map(|(name, data)| (name.clone(), data.as_slice()))
        .collect();
    archive.push((DESCRIPTOR.to_vec(), descriptor_bytes.as_slice()));
    archive.sort_by(|a, b| a.0.cmp(&b.0));
    let mut zip_entries = Vec::with_capacity(archive.len());
    for (name, data) in &archive {
        zip_entries.push((safe_name(name)?, *data));
    }
    let zip = zipfmt::write_payload(&zip_entries)?;
    if check {
        let names: Vec<Vec<u8>> = zip_entries.iter().map(|(name, _)| name.clone()).collect();
        let mut read_back = Vec::new();
        for name in zipfmt::names_read_back(&names) {
            read_back.push(safe_name(&name)?);
        }
        let mut expected: Vec<Vec<u8>> = archive.iter().map(|(name, _)| name.clone()).collect();
        expected.sort();
        let mut found = read_back.clone();
        found.sort();
        let mut unique = found.clone();
        unique.dedup();
        let mut expected_unique = expected.clone();
        expected_unique.dedup();
        if unique.len() != found.len() || unique != expected_unique {
            let mut missing: Vec<Vec<u8>> = expected_unique.iter().filter(|name| !unique.contains(name)).cloned().collect();
            let mut unexpected: Vec<Vec<u8>> = unique.iter().filter(|name| !expected_unique.contains(name)).cloned().collect();
            return Err(Error::value(format!(
                "packed TIFF assembly changed its file list; missing={}; unexpected={}",
                sorted_repr(&mut missing),
                sorted_repr(&mut unexpected)
            )));
        }
    }
    let mut output = Vec::with_capacity(MAGIC.len() + zip.len());
    output.extend_from_slice(MAGIC);
    output.extend_from_slice(&zip);
    Ok(output)
}

/// The placeholder pixel hash: the descriptor has the same length with it.
const PLACEHOLDER: &str = "0000000000000000000000000000000000000000000000000000000000000000";

fn stream_rows(
    file: &mut File,
    path: &Path,
    pixels: &mut dyn RowSource,
    digest: &mut Sha256,
    write: bool,
    progress: &mut dyn FnMut(f64),
) -> Result<()> {
    let height = pixels.height();
    let row_bytes = (pixels.width() * pixels.channels() * 2).max(1);
    let block_rows = ((16 * 1024 * 1024) / row_bytes).max(1);
    let cap = (block_rows.min(height.max(1)) * row_bytes) as usize;
    if height <= block_rows {
        // Small scan: single block, no thread overhead.
        let mut buffer = vec![0u8; cap];
        if height > 0 {
            pixels.rows(0, height, &mut buffer)?;
            if write {
                let mut write_result: Result<()> = Ok(());
                let slice: &[u8] = &buffer;
                std::thread::scope(|s| {
                    let h = s.spawn(|| {
                        digest.update(slice);
                    });
                    write_result = file.write_all(slice).map_err(|error| Error::io(&error, path));
                    let _ = h.join();
                });
                write_result?;
            } else {
                digest.update(&buffer);
            }
        }
        progress(1.0);
        return Ok(());
    }
    // Large scan: overlap reading/interleaving block N+1 on the calling thread
    // with parallel SHA-256 + disk write of block N on background threads.
    // Two 16 MB ping-pong buffers keep peak extra memory bounded to ~32 MB.
    let (to_consumer, from_producer) = std::sync::mpsc::sync_channel::<(Vec<u8>, usize)>(1);
    let (to_producer, from_consumer) = std::sync::mpsc::sync_channel::<Vec<u8>>(2);
    let _ = to_producer.send(vec![0u8; cap]);
    let _ = to_producer.send(vec![0u8; cap]);

    let mut producer_result: Result<()> = Ok(());
    let mut consumer_result: Result<()> = Ok(());

    std::thread::scope(|scope| {
        let consumer = scope.spawn(|| -> Result<()> {
            for (buf, len) in from_producer {
                let slice = &buf[..len];
                if write {
                    let mut write_res: Result<()> = Ok(());
                    std::thread::scope(|inner| {
                        let h = inner.spawn(|| {
                            digest.update(slice);
                        });
                        write_res = file.write_all(slice).map_err(|error| Error::io(&error, path));
                        let _ = h.join();
                    });
                    write_res?;
                } else {
                    digest.update(slice);
                }
                if to_producer.send(buf).is_err() {
                    break;
                }
            }
            Ok(())
        });

        let mut start = 0u64;
        while start < height {
            let Ok(mut buf) = from_consumer.recv() else {
                break;
            };
            let rows = block_rows.min(height - start);
            let len = (rows * row_bytes) as usize;
            if let Err(err) = pixels.rows(start, rows, &mut buf[..len]) {
                producer_result = Err(err);
                break;
            }
            start += rows;
            progress(start as f64 / height.max(1) as f64);
            if to_consumer.send((buf, len)).is_err() {
                break;
            }
        }
        drop(to_consumer);
        consumer_result = consumer
            .join()
            .unwrap_or_else(|_| Err(Error::runtime("packed TIFF writer thread panicked")));
    });

    producer_result?;
    consumer_result?;
    Ok(())
}

fn create(path: &Path) -> Result<File> {
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|error| Error::io(&error, path))
}

/// Write one packed TIFF in one pass over the pixels: the pixels go to their
/// final place while they are hashed, and then the header, IFD and payload
/// (which hold the hash) are written in front of them. `descriptor` gets
/// `pixel_sha256` set to the hash. Returns the hash.
pub fn write_packed(
    path: &Path,
    pixels: &mut dyn RowSource,
    entries: &[(Vec<u8>, Vec<u8>)],
    descriptor: &mut Value,
    scan_dpi: Option<&Value>,
    progress: &mut dyn FnMut(f64),
) -> Result<String> {
    let height = pixels.height();
    let width = pixels.width();
    let channels = pixels.channels();
    let shape = [height, width, channels];
    descriptor.insert(b"pixel_sha256", Value::from_str(PLACEHOLDER));
    let placeholder = payload(entries, descriptor, false);
    let nbytes = height * width * channels * 2;
    let placeholder_length = placeholder.as_ref().map(Vec::len).unwrap_or(0) as u64;
    let big = nbytes + placeholder_length > 4_000_000_000;
    let resolution_value = resolution(scan_dpi);
    let layout = match (&placeholder, &resolution_value) {
        (Ok(payload), Ok(resolution)) => Some(tiff::layout(height, width, channels, *resolution, payload, big)?),
        _ => None,
    };
    let mut digest = pixel_digest_start("uint16", &shape);
    let mut file = create(path)?;
    if let Some(layout) = &layout {
        // Do not call set_len(data_offset + nbytes): on Windows exFAT/SMB/USB
        // volumes SetEndOfFile synchronously zero-fills the entire 144-689 MB
        // file before stream_rows writes it a second time.
        file.seek(SeekFrom::Start(layout.data_offset))
            .map_err(|error| Error::io(&error, path))?;
    }
    stream_rows(&mut file, path, pixels, &mut digest, layout.is_some(), progress)?;
    let hash = fileio::hex(&digest.finalize());
    descriptor.insert(b"pixel_sha256", Value::from_str(&hash));
    // Raise what the reference raises after its hash: the payload names,
    // then the resolution.
    let payload = payload(entries, descriptor, true)?;
    let resolution = resolution_value?;
    let layout = layout.ok_or_else(|| Error::runtime("the packed TIFF has no layout"))?;
    let final_layout = tiff::layout(height, width, channels, resolution, &payload, big)?;
    if final_layout.data_offset != layout.data_offset {
        return Err(Error::runtime("the packed TIFF layout changed with its pixel hash"));
    }
    file.seek(SeekFrom::Start(0)).map_err(|error| Error::io(&error, path))?;
    file.write_all(&final_layout.header).map_err(|error| Error::io(&error, path))?;
    file.flush().map_err(|error| Error::io(&error, path))?;
    Ok(hash)
}

/// `packed_tiff._write_packed_pixels`: write `descriptor` as it is.
pub fn write_packed_fixed(
    path: &Path,
    pixels: &mut dyn RowSource,
    entries: &[(Vec<u8>, Vec<u8>)],
    descriptor: &mut Value,
    scan_dpi: Option<&Value>,
) -> Result<String> {
    let height = pixels.height();
    let width = pixels.width();
    let channels = pixels.channels();
    let payload = payload(entries, descriptor, true)?;
    let resolution = resolution(scan_dpi)?;
    let nbytes = height * width * channels * 2;
    let big = nbytes + payload.len() as u64 > 4_000_000_000;
    let layout = tiff::layout(height, width, channels, resolution, &payload, big)?;
    let mut file = create(path)?;
    file.write_all(&layout.header).map_err(|error| Error::io(&error, path))?;
    let mut digest = pixel_digest_start("uint16", &[height, width, channels]);
    stream_rows(&mut file, path, pixels, &mut digest, true, &mut |_| {})?;
    file.flush().map_err(|error| Error::io(&error, path))?;
    Ok(fileio::hex(&digest.finalize()))
}

/// A temporary name beside `destination`, as the reference builds it.
pub fn temporary_beside(destination: &Path) -> PathBuf {
    let name = paths::file_name(destination);
    let parent = destination.parent().map(Path::to_path_buf).unwrap_or_default();
    let mut text = b".".to_vec();
    text.extend_from_slice(&name);
    text.extend_from_slice(format!(".{}.tmp", fileio::unique_hex()).as_bytes());
    parent.join(paths::wtf8_to_os(&text))
}

// ---------------------------------------------------------------- source scans

/// The raw scan or infrared scan that `pack_capture_tiff` reads with
/// `tifffile.memmap` (or `tifffile.imread` when it cannot be mapped).
pub struct ScanSource<'a> {
    pub tiff: Tiff<'a>,
    pub info: PageInfo,
    pub shape: Vec<u64>,
    cache: Option<(usize, Vec<u8>)>,
}

impl<'a> ScanSource<'a> {
    pub fn open(file: &'a File) -> Result<ScanSource<'a>> {
        let tiff = Tiff::open(file)?;
        if tiff.page.is_none() {
            return Err(Error::value("the TIFF has no image"));
        }
        let info = tiff.page_info()?;
        let mut shape = info.shape();
        if tiff.page_count()? > 1 && tiff.second_page_matches(&info)? {
            // tifffile reads both pages as one series with a page axis.
            shape.insert(0, 2);
        }
        Ok(ScanSource {
            tiff,
            info,
            shape,
            cache: None,
        })
    }

    /// True when the samples are native 16-bit unsigned integers, as
    /// `image.dtype == np.uint16` requires: a mapped big-endian file is
    /// `>u2`.
    pub fn is_native_uint16(&self) -> bool {
        if !self.info.is_uint16() {
            return false;
        }
        if self.tiff.format.order == tiff::ByteOrder::Big {
            let mappable = self.info.is_contiguous(true)
                && self.info.fillorder == 1
                && self.info.predictor == 1
                && self.info.offsets.first().is_some_and(|offset| offset % 2 == 0);
            return !mappable;
        }
        true
    }

    /// Rows `start .. start + rows` as little-endian samples.
    pub fn read_rows(&mut self, start: u64, rows: u64, output: &mut [u8]) -> Result<()> {
        let info = &self.info;
        if info.planar != 1 || info.tiled {
            return Err(Error::value("the raw scan must be one 16-bit RGB image"));
        }
        let row_bytes = (info.width * info.samples * 2) as usize;
        let swap = self.tiff.format.order == tiff::ByteOrder::Big;
        if info.compression == 1 && info.predictor == 1 && info.is_contiguous(true) {
            let offset = info.offsets[0] + start * row_bytes as u64;
            let count = fileio::read_at(self.tiff.file, offset, output).map_err(|error| Error::io_plain(&error))?;
            if count != output.len() {
                return Err(Error::value("mmap length is greater than file size"));
            }
            if swap {
                for pair in output.chunks_exact_mut(2) {
                    pair.swap(0, 1);
                }
            }
            return Ok(());
        }
        let rows_per_strip = info.rows_per_strip.max(1);
        let mut row = start;
        let mut written = 0usize;
        while row < start + rows {
            let strip = (row / rows_per_strip) as usize;
            if self.cache.as_ref().is_none_or(|(index, _)| *index != strip) {
                let data = self.tiff.decode_strip(&self.info, strip)?;
                self.cache = Some((strip, data));
            }
            let (_, data) = self.cache.as_ref().expect("strip");
            let strip_start = strip as u64 * rows_per_strip;
            let first = (row - strip_start) as usize;
            let available = (data.len() / row_bytes).saturating_sub(first);
            let take = available.min((start + rows - row) as usize);
            if take == 0 {
                return Err(Error::value("the TIFF strip is shorter than its rows"));
            }
            let begin = first * row_bytes;
            output[written..written + take * row_bytes].copy_from_slice(&data[begin..begin + take * row_bytes]);
            written += take * row_bytes;
            row += take as u64;
        }
        Ok(())
    }
}

/// The RGB scan with its infrared scan interleaved as a fourth sample.
pub struct CaptureRows<'a, 'b> {
    pub rgb: &'b mut ScanSource<'a>,
    pub infrared: Option<&'b mut ScanSource<'a>>,
    rgb_buffer: Vec<u8>,
    infrared_buffer: Vec<u8>,
}

impl<'a, 'b> CaptureRows<'a, 'b> {
    pub fn new(rgb: &'b mut ScanSource<'a>, infrared: Option<&'b mut ScanSource<'a>>) -> Self {
        CaptureRows {
            rgb,
            infrared,
            rgb_buffer: Vec::new(),
            infrared_buffer: Vec::new(),
        }
    }
}

impl RowSource for CaptureRows<'_, '_> {
    fn height(&self) -> u64 {
        self.rgb.shape[0]
    }
    fn width(&self) -> u64 {
        self.rgb.shape[1]
    }
    fn channels(&self) -> u64 {
        if self.infrared.is_some() { 4 } else { 3 }
    }
    fn rows(&mut self, start: u64, rows: u64, output: &mut [u8]) -> Result<()> {
        let Some(infrared) = self.infrared.as_mut() else {
            return self.rgb.read_rows(start, rows, output);
        };
        let width = self.rgb.shape[1] as usize;
        let pixels = width * rows as usize;
        self.rgb_buffer.resize(pixels * 6, 0);
        self.infrared_buffer.resize(pixels * 2, 0);
        self.rgb.read_rows(start, rows, &mut self.rgb_buffer)?;
        infrared.read_rows(start, rows, &mut self.infrared_buffer)?;
        for ((target, rgb), ir) in output
            .chunks_exact_mut(8)
            .zip(self.rgb_buffer.chunks_exact(6))
            .zip(self.infrared_buffer.chunks_exact(2))
        {
            target[..6].copy_from_slice(rgb);
            target[6..].copy_from_slice(ir);
        }
        Ok(())
    }
}

/// `os.replace`.
pub fn replace(source: &Path, target: &Path) -> Result<()> {
    fs::rename(source, target).map_err(|error| Error::io(&error, source))
}
