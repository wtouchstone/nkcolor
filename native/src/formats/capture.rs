//! `packed_tiff.pack_capture_tiff`, `packed_tiff.reduce_packed_tiff` and the
//! file-hash check of `CaptureBundle.verify`, in the reference's order.

use std::fs::{self, File};
use std::path::{Path, PathBuf};

use super::error::{Error, Kind, Result};
use super::fileio;
use super::packed::{self, CaptureRows, MemoryRows, ScanSource, FORMAT_V2};
use super::paths;
use super::pyjson::{self, Value};
use super::tiff::Tiff;

const MANIFEST: &[u8] = b"nikon-metadata/manifest.json";

fn read_file(path: &Path) -> Result<Vec<u8>> {
    fs::read(path).map_err(|error| Error::io(&error, path))
}

/// The inputs of `pack_capture_tiff` after the Python boundary has verified
/// the capture and resolved its file paths.
pub struct PackRequest {
    pub destination: PathBuf,
    /// The bundle manifest (`json.loads(json.dumps(bundle.manifest))`).
    pub manifest: Value,
    /// `bundle.path(name)` for each name in `manifest["sha256"]`.
    pub paths: Vec<(Vec<u8>, PathBuf)>,
    /// `bundle.path(scan["file"])`.
    pub source: PathBuf,
    /// `bundle.path(str(infrared_name))` when the scan has an infrared file.
    pub infrared: Option<PathBuf>,
    /// The application-data folder whose `edits.json` and `autocrop.json`
    /// travel with the scan.
    pub app_metadata: Option<PathBuf>,
}

pub struct Packed {
    pub descriptor: Value,
    pub manifest: Value,
    pub entries: Vec<(Vec<u8>, Vec<u8>)>,
}

fn path_for<'a>(request: &'a PackRequest, name: &[u8]) -> Result<&'a Path> {
    request
        .paths
        .iter()
        .find(|(known, _)| known == name)
        .map(|(_, path)| path.as_path())
        .ok_or_else(|| Error::key(Value::Str(name.to_vec())))
}

fn set_entry(entries: &mut Vec<(Vec<u8>, Vec<u8>)>, name: Vec<u8>, data: Vec<u8>) {
    if let Some(slot) = entries.iter_mut().find(|(known, _)| *known == name) {
        slot.1 = data;
    } else {
        entries.push((name, data));
    }
}

fn shape_value(values: &[u64]) -> Value {
    Value::Array(values.iter().map(|value| Value::uint(*value as u128)).collect())
}

pub fn pack(request: &PackRequest, report: &mut dyn FnMut(f64, &str) -> Result<()>) -> Result<Packed> {
    let destination = &request.destination;
    if fs::metadata(destination).is_ok() {
        return Err(Error::file_exists_path(&paths::display(destination)));
    }
    if let Some(parent) = destination.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|error| Error::io(&error, parent))?;
        }
    }
    let original = &request.manifest;
    let scan = original.index(b"scan")?;
    let scan_file = scan.index(b"file")?.clone();

    let mut manifest = original.clone();
    let infrared_name = manifest.index(b"scan")?.get(b"infrared_file").cloned();
    let infrared_name = infrared_name.filter(Value::truthy);
    {
        let stored_scan = manifest.index_mut(b"scan")?;
        if stored_scan.as_object().is_none() {
            return Err(Error::new(Kind::Attribute, format!(
                "'{}' object has no attribute 'get'",
                stored_scan.type_name()
            )));
        }
        if infrared_name.is_some() {
            stored_scan.remove(b"infrared_file");
            stored_scan.insert(b"infrared_channel", Value::int(3));
            stored_scan.insert(
                b"channels",
                Value::Array(["red", "green", "blue", "infrared"].iter().map(|name| Value::from_str(name)).collect()),
            );
        } else {
            stored_scan.remove(b"infrared_channel");
            stored_scan.insert(
                b"channels",
                Value::Array(["red", "green", "blue"].iter().map(|name| Value::from_str(name)).collect()),
            );
        }
    }
    if let Some(name) = &infrared_name {
        let key = name.py_str();
        manifest.index_mut(b"sha256")?.remove(key.as_bytes());
        let evidence: Vec<Value> = match manifest.get(b"evidence") {
            Some(Value::Array(items)) => items.iter().filter(|item| !item.py_eq(name)).cloned().collect(),
            Some(Value::Object(fields)) => fields
                .iter()
                .map(|(key, _)| Value::Str(key.clone()))
                .filter(|item| !item.py_eq(name))
                .collect(),
            Some(Value::Str(text)) => pyjson::code_points(text)
                .map(|point| {
                    let mut bytes = Vec::new();
                    pyjson::push_code_point(&mut bytes, point);
                    Value::Str(bytes)
                })
                .filter(|item| !item.py_eq(name))
                .collect(),
            None => Vec::new(),
            Some(other) => {
                return Err(Error::type_error(format!(
                    "'{}' object is not iterable",
                    other.type_name()
                )));
            }
        };
        manifest.insert(b"evidence", Value::Array(evidence));
    }

    let (mut stored_manifest, path_map) = packed::portable_manifest(&manifest)?;
    let mut entries: Vec<(Vec<u8>, Vec<u8>)> = vec![(MANIFEST.to_vec(), pyjson::member_json(&stored_manifest))];
    let names: Vec<Vec<u8>> = manifest
        .index(b"sha256")?
        .as_object()
        .map(|fields| fields.iter().map(|(name, _)| name.clone()).collect())
        .unwrap_or_default();
    for relative in names {
        if Value::Str(relative.clone()).py_eq(&scan_file) {
            continue;
        }
        let portable = &path_map
            .iter()
            .find(|(name, _)| *name == relative)
            .expect("portable name")
            .1;
        let mut name = b"nikon-metadata/".to_vec();
        name.extend_from_slice(portable);
        let data = read_file(path_for(request, &relative)?)?;
        set_entry(&mut entries, name, data);
    }
    if let Some(app) = &request.app_metadata {
        if app.is_dir() {
            for name in ["edits.json", "autocrop.json"] {
                let source = app.join(name);
                if source.is_file() {
                    let data = read_file(&source)?;
                    set_entry(&mut entries, format!("nkcolor/{name}").into_bytes(), data);
                }
            }
        }
    }
    report(0.25, "loaded evidence")?;

    let rgb_file = File::open(&request.source).map_err(|error| Error::io(&error, &request.source))?;
    let mut rgb = ScanSource::open(&rgb_file)?;
    if rgb.shape.len() != 3 || rgb.shape[2] != 3 || !rgb.is_native_uint16() {
        return Err(Error::value("the raw scan must be one 16-bit RGB image"));
    }
    let infrared_file = match (&infrared_name, &request.infrared) {
        (Some(_), Some(path)) => Some(File::open(path).map_err(|error| Error::io(&error, path))?),
        (Some(_), None) => return Err(Error::runtime("the infrared scan has no path")),
        _ => None,
    };
    let mut infrared = match &infrared_file {
        Some(file) => {
            let mut source = ScanSource::open(file)?;
            if source.shape.len() == 3 && source.shape[2] == 1 {
                source.shape.pop();
            }
            if !source.is_native_uint16() || source.shape != rgb.shape[..2] {
                return Err(Error::value("the infrared scan must match the 16-bit RGB scan"));
            }
            Some(source)
        }
        None => None,
    };
    let channels: u64 = if infrared.is_some() { 4 } else { 3 };
    let pixel_shape = [rgb.shape[0], rgb.shape[1], channels];
    stored_manifest
        .index_mut(b"scan")?
        .insert(b"shape", shape_value(&pixel_shape));
    set_entry(&mut entries, MANIFEST.to_vec(), pyjson::member_json(&stored_manifest));

    let source_name = paths::file_name(&request.source);
    let original_hashes = original.index(b"sha256")?;
    let source_scan_sha256 = match &scan_file {
        Value::Str(name) => original_hashes.index(name)?.clone(),
        other => return Err(Error::key(other.clone())),
    };
    let mut descriptor = Value::object(vec![
        ("format", Value::Str(FORMAT_V2.to_vec())),
        ("pixel_sha256", Value::Null),
        ("pixel_shape", shape_value(&pixel_shape)),
        ("pixel_dtype", Value::from_str("uint16")),
        ("pixel_channels", Value::from_str(if channels == 4 { "RGBI" } else { "RGB" })),
        ("source_scan_name", Value::Str(source_name)),
        ("source_scan_sha256", source_scan_sha256),
        (
            "sha256",
            Value::Object(
                entries
                    .iter()
                    .map(|(name, data)| (name.clone(), Value::from_str(&fileio::sha256_hex(data))))
                    .collect(),
            ),
        ),
    ]);
    if let Some(name) = &infrared_name {
        let key = name.py_str();
        descriptor.insert(
            b"source_infrared_sha256",
            original_hashes.index(key.as_bytes())?.clone(),
        );
    }
    let scan_dpi = stored_manifest.index(b"scan")?.get(b"dpi").cloned();
    let temporary = packed::temporary_beside(destination);
    let result = (|| -> Result<()> {
        if infrared.is_some() {
            report(0.30, "interleaving infrared")?;
        }
        let mut rows = CaptureRows::new(&mut rgb, infrared.as_mut());
        let mut last_percent: u32 = 0;
        let mut write_progress = |fraction: f64| {
            if fraction <= 0.0 || fraction >= 1.0 {
                return;
            }
            let percent = (fraction * 100.0).clamp(1.0, 99.0) as u32;
            if percent >= last_percent + 5 {
                last_percent = percent;
                let _ = report(0.30 + fraction * 0.14, "writing packed TIFF");
            }
        };
        packed::write_packed(
            &temporary,
            &mut rows,
            &entries,
            &mut descriptor,
            scan_dpi.as_ref(),
            &mut write_progress,
        )?;
        if infrared.is_some() {
            report(0.45, "interleaved infrared")?;
        }
        report(0.46, "hashing scan pixels")?;
        report(0.58, "hashed scan pixels")?;
        report(0.65, "assembled evidence")?;
        report(0.66, "writing packed TIFF")?;
        report(0.95, "wrote packed TIFF")?;
        report(0.96, "publishing packed TIFF")?;
        packed::replace(&temporary, destination)
    })();
    let _ = fs::remove_file(&temporary);
    result?;
    if !packed::is_packed(destination) {
        return Err(Error::value(format!(
            "packed TIFF validation failed: {}",
            paths::display(destination)
        )));
    }
    report(1.0, "published packed TIFF")?;
    Ok(Packed {
        descriptor,
        manifest: stored_manifest,
        entries,
    })
}

/// `packed_tiff._block_mean` of the first page: each output pixel is the
/// rounded mean of a `factor` by `factor` block.
fn block_mean(path: &Path, factor: u64) -> Result<MemoryRows> {
    let file = File::open(path).map_err(|error| Error::io(&error, path))?;
    let tiff = Tiff::open(&file)?;
    if tiff.page.is_none() {
        return Err(Error::new(Kind::Index, "index out of range"));
    }
    let info = tiff.page_info()?;
    let source = tiff.pixel_source(&info)?;
    let shape = source.shape.clone();
    if shape.len() != 3 || info.planar != 1 {
        return Err(Error::value("the packed TIFF pixels must be one interleaved image"));
    }
    let (height, width, channels) = (shape[0] / factor, shape[1] / factor, shape[2]);
    if height < 1 || width < 1 {
        return Err(Error::value("the scan is smaller than one reduced pixel"));
    }
    let big_endian_mapped = source.dtype.starts_with('>');
    let source_row = (shape[1] * channels * 2) as usize;
    let used_rows = height * factor;
    let count = factor * factor;
    let mut totals = vec![0u64; (width * channels) as usize];
    let mut output = Vec::with_capacity((height * width * channels * 2) as usize);
    let mut pending: Vec<u8> = Vec::with_capacity(source_row * 2);
    let mut row = 0u64;
    tiff.stream_pixels(&info, &source, &mut |block| {
        let mut block = block;
        while !block.is_empty() && row < used_rows {
            let need = source_row - pending.len();
            let take = need.min(block.len());
            pending.extend_from_slice(&block[..take]);
            block = &block[take..];
            if pending.len() == source_row {
                for column in 0..(width * factor) as usize {
                    let base = column * channels as usize;
                    let target = (column / factor as usize) * channels as usize;
                    for channel in 0..channels as usize {
                        let at = 2 * (base + channel);
                        let value = if big_endian_mapped {
                            u16::from_be_bytes([pending[at], pending[at + 1]])
                        } else {
                            u16::from_le_bytes([pending[at], pending[at + 1]])
                        };
                        totals[target + channel] += value as u64;
                    }
                }
                pending.clear();
                row += 1;
                if row % factor == 0 {
                    for total in totals.iter_mut() {
                        let mean = (*total + count / 2) / count;
                        output.extend_from_slice(&(mean as u16).to_le_bytes());
                        *total = 0;
                    }
                }
            }
        }
        Ok(())
    })?;
    Ok(MemoryRows {
        height,
        width,
        channels,
        data: output,
    })
}

/// `reduce_packed_tiff`, up to the final `read_packed_tiff`, which the
/// Python boundary runs.
pub fn reduce(source: &Path, destination: &Path, factor: i128) -> Result<()> {
    if factor < 2 {
        return Err(Error::value("the reduction factor must be 2 or more"));
    }
    if fs::metadata(destination).is_ok() {
        return Err(Error::file_exists_path(&paths::display(destination)));
    }
    let reader = packed::open(source)?;
    let state = reader.state_value();
    let state = packed::State::from_value(&state)?;
    let files = state.read_all(true)?;
    let manifest_bytes = files
        .iter()
        .find(|(name, _)| name == MANIFEST)
        .map(|(_, data)| data.clone())
        .ok_or_else(|| Error::key(Value::Str(MANIFEST.to_vec())))?;
    let mut stored_manifest = pyjson::loads(&manifest_bytes, pyjson::Source::Bytes)?;
    stored_manifest.index(b"scan")?;
    let factor = factor as u64;
    let mut pixels = block_mean(source, factor)?;
    let pixel_shape = [pixels.height, pixels.width, pixels.channels];
    let mut digest_descriptor = Value::Object(Vec::new());
    let scan = stored_manifest.index(b"scan")?.clone();
    let mut source_shape = Vec::new();
    match scan.index(b"shape")? {
        Value::Array(items) => {
            for item in items {
                source_shape.push(Value::int(item.py_int()?));
            }
        }
        Value::Str(text) => {
            for point in pyjson::code_points(text) {
                let mut bytes = Vec::new();
                pyjson::push_code_point(&mut bytes, point);
                source_shape.push(Value::int(Value::Str(bytes).py_int()?));
            }
        }
        Value::Object(fields) => {
            for (key, _) in fields {
                source_shape.push(Value::int(Value::Str(key.clone()).py_int()?));
            }
        }
        other => {
            return Err(Error::type_error(format!(
                "'{}' object is not iterable",
                other.type_name()
            )));
        }
    }
    // The hash of the reduced pixels; the writer hashes them again as it
    // writes them, the same bytes in the same order.
    let pixel_sha256 = {
        use sha2::{Digest, Sha256};
        let mut digest = Sha256::new();
        digest.update(b"uint16");
        for value in pixel_shape {
            digest.update(value.to_le_bytes());
        }
        digest.update(&pixels.data);
        fileio::hex(&digest.finalize())
    };
    {
        let scan_mut = stored_manifest.index_mut(b"scan")?;
        scan_mut.insert(b"shape", shape_value(&pixel_shape));
        if let Some(dpi) = scan_mut.get(b"dpi").cloned() {
            if dpi.truthy() {
                let reduced = (dpi.py_float()? / factor as f64).round_ties_even();
                if reduced.is_nan() {
                    return Err(Error::value("cannot convert float NaN to integer"));
                }
                if !reduced.is_finite() {
                    return Err(Error::new(Kind::Overflow, "cannot convert float infinity to integer"));
                }
                scan_mut.insert(b"dpi", Value::int((reduced as i128).max(1)));
            }
        }
    }
    let scan_file = stored_manifest.index(b"scan")?.index(b"file")?.clone();
    let Value::Str(scan_file) = scan_file else {
        return Err(Error::key(scan_file));
    };
    let source_scan_sha256 = stored_manifest.index(b"sha256")?.index(&scan_file)?.py_str();
    stored_manifest
        .index_mut(b"sha256")?
        .insert(&scan_file, Value::from_str(&pixel_sha256));

    let mut entries = files;
    if let Some(slot) = entries.iter_mut().find(|(name, _)| name == MANIFEST) {
        slot.1 = pyjson::member_json(&stored_manifest);
    } else {
        entries.push((MANIFEST.to_vec(), pyjson::member_json(&stored_manifest)));
    }
    let source_descriptor = reader.descriptor;
    let mut descriptor = Value::Object(
        source_descriptor
            .as_object()
            .map(|fields| {
                fields
                    .iter()
                    .filter(|(key, _)| key != b"sha256" && key != b"source_infrared_sha256")
                    .cloned()
                    .collect()
            })
            .unwrap_or_default(),
    );
    descriptor.insert(b"pixel_sha256", Value::from_str(&pixel_sha256));
    descriptor.insert(b"pixel_shape", shape_value(&pixel_shape));
    descriptor.insert(b"pixel_dtype", Value::from_str("uint16"));
    descriptor.insert(b"source_scan_sha256", Value::from_str(&pixel_sha256));
    descriptor.insert(
        b"sha256",
        Value::Object(
            entries
                .iter()
                .map(|(name, data)| (name.clone(), Value::from_str(&fileio::sha256_hex(data))))
                .collect(),
        ),
    );
    let source_pixel = match source_descriptor.get(b"pixel_sha256") {
        Some(value) => value.py_str(),
        None => String::new(),
    };
    descriptor.insert(
        b"reduced_from",
        Value::object(vec![
            ("factor", Value::int(factor as i128)),
            ("pixel_shape", Value::Array(source_shape)),
            ("source_scan_sha256", Value::from_str(&source_scan_sha256)),
            ("pixel_sha256", Value::from_str(&source_pixel)),
        ]),
    );
    let _ = &mut digest_descriptor;
    if let Some(parent) = destination.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|error| Error::io(&error, parent))?;
        }
    }
    let dpi = stored_manifest.index(b"scan")?.get(b"dpi").cloned();
    let temporary = packed::temporary_beside(destination);
    let result = (|| -> Result<()> {
        let written = packed::write_packed(
            &temporary,
            &mut pixels,
            &entries,
            &mut descriptor,
            dpi.as_ref(),
            &mut |_fraction| {},
        )?;
        if written != pixel_sha256 {
            return Err(Error::runtime("the reduced pixels changed while they were written"));
        }
        packed::replace(&temporary, destination)
    })();
    let _ = fs::remove_file(&temporary);
    result
}

/// One file of `CaptureBundle.verify` for a capture folder.
pub struct FolderItem {
    pub relative: Value,
    pub expected: Value,
    /// The file, or None where `bundle.path(relative)` raised; Python keeps
    /// that error and raises it when this item is reached.
    pub path: Option<PathBuf>,
    /// True for the packed scan, whose hash the bundle already holds.
    pub scan_source: bool,
    /// Precomputed SHA-256 hex digest for an external source file already
    /// hashed during packaging (e.g. external scan or infrared TIFF).
    pub prehashed: Option<Value>,
}

/// The hash loop of `CaptureBundle.verify` for a folder capture.
pub fn verify_folder(items: &[FolderItem], scan_source_sha256: &Value) -> Result<()> {
    if items.is_empty() {
        return Err(Error::value("capture manifest has no file hashes"));
    }
    for (index, item) in items.iter().enumerate() {
        let Some(path) = &item.path else {
            let mut error = Error::new(Kind::Deferred, "the capture path raised an error");
            error.errno = Some(index as i32);
            return Err(error);
        };
        if !path.is_file() {
            let mut error = Error::new(Kind::FileNotFound, paths::display(path));
            error.path_argument = Some(paths::display(path));
            return Err(error);
        }
        let mismatch = || Error::value(format!("capture file hash mismatch: {}", item.relative.py_str()));
        if let Some(prehashed) = &item.prehashed {
            if !prehashed.py_eq(&item.expected) {
                return Err(mismatch());
            }
            continue;
        }
        if item.scan_source {
            if !scan_source_sha256.py_eq(&item.expected) {
                return Err(mismatch());
            }
            continue;
        }
        let actual = fileio::sha256_file(path)?;
        if !Value::from_str(&actual).py_eq(&item.expected) {
            return Err(mismatch());
        }
    }
    Ok(())
}

