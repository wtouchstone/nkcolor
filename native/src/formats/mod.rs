//! The packed TIFF file format, its member cache and its verification
//! receipts (2026-11-11). The Python modules `packed_tiff`, `packed_reader`,
//! `member_cache` and `verification_cache` call these through one C entry
//! point, `nkcolor_formats_call`; their `*_reference` twins keep the Python
//! reference.
//!
//! A request and an answer are framed the same way: a little-endian 64-bit
//! length, that many bytes of JSON, and then any binary data that the JSON
//! points into with `[offset, length]` pairs.

mod cache;
mod capture;
pub mod error;
pub(crate) mod fileio;
mod packed;
mod paths;
pub mod pyjson;
pub(crate) mod tiff;
mod zipfmt;

use std::ffi::c_void;
use std::path::PathBuf;
use std::slice;

use error::{Error, Kind, Result};
use pyjson::Value;

/// The version of this interface. `nkcolor.native_formats` refuses another.
pub const VERSION: u32 = 1;

#[repr(C)]
pub struct Buffer {
    pub data: *mut u8,
    pub length: usize,
    pub capacity: usize,
}

/// Called with `context`, the progress value and its text; a non-zero
/// return stops the operation.
type ProgressCallback = Option<unsafe extern "C" fn(*mut c_void, f64, *const u8, usize) -> i32>;

struct Request<'a> {
    json: Value,
    blob: &'a [u8],
}

struct Answer {
    json: Value,
    blob: Vec<u8>,
}

impl Answer {
    fn json(json: Value) -> Answer {
        Answer { json, blob: Vec::new() }
    }

    fn empty() -> Answer {
        Answer::json(Value::Object(Vec::new()))
    }

    fn frame(&self) -> Vec<u8> {
        let json = pyjson::dumps_ordered(&self.json);
        let mut output = Vec::with_capacity(8 + json.len() + self.blob.len());
        output.extend_from_slice(&(json.len() as u64).to_le_bytes());
        output.extend_from_slice(&json);
        output.extend_from_slice(&self.blob);
        output
    }
}

fn parse_request(data: &[u8]) -> Result<Request<'_>> {
    if data.len() < 8 {
        return Err(Error::value("the native format request is too short"));
    }
    let length = u64::from_le_bytes(data[..8].try_into().expect("8 bytes")) as usize;
    if data.len() < 8 + length {
        return Err(Error::value("the native format request is truncated"));
    }
    let json = pyjson::loads(&data[8..8 + length], pyjson::Source::Bytes)?;
    Ok(Request {
        json,
        blob: &data[8 + length..],
    })
}

impl Request<'_> {
    fn field(&self, name: &str) -> Result<&Value> {
        self.json
            .get(name.as_bytes())
            .ok_or_else(|| Error::type_error(format!("the native format request has no {name}")))
    }

    fn optional(&self, name: &str) -> Option<&Value> {
        self.json.get(name.as_bytes()).filter(|value| !value.is_null())
    }

    fn path(&self, name: &str) -> Result<PathBuf> {
        paths::value_to_path(self.field(name)?)
    }

    fn flag(&self, name: &str) -> bool {
        self.optional(name).is_some_and(Value::truthy)
    }

    fn bytes(&self, name: &str) -> Result<&[u8]> {
        self.field(name)?
            .as_str_bytes()
            .ok_or_else(|| Error::type_error(format!("{name} must be a string")))
    }

    fn state(&self) -> Result<packed::State> {
        let text = self.bytes("state")?;
        let value = pyjson::loads(text, pyjson::Source::Bytes)?;
        packed::State::from_value(&value)
    }

    /// A `[offset, length]` slice of the request's binary data.
    fn slice(&self, value: &Value) -> Result<&[u8]> {
        let parts = value
            .as_array()
            .filter(|parts| parts.len() == 2)
            .ok_or_else(|| Error::type_error("a binary slice is [offset, length]"))?;
        let offset = parts[0].py_int()? as usize;
        let length = parts[1].py_int()? as usize;
        self.blob
            .get(offset..offset.saturating_add(length))
            .ok_or_else(|| Error::value("a binary slice is outside the request"))
    }
}

fn files_answer(files: &[(Vec<u8>, Vec<u8>)]) -> (Value, Vec<u8>) {
    let mut blob = Vec::with_capacity(files.iter().map(|(_, data)| data.len()).sum());
    let mut list = Vec::with_capacity(files.len());
    for (name, data) in files {
        list.push(Value::Array(vec![
            Value::Str(name.clone()),
            Value::uint(blob.len() as u128),
            Value::uint(data.len() as u128),
        ]));
        blob.extend_from_slice(data);
    }
    (Value::Array(list), blob)
}

fn observation_from(value: &Value) -> Result<cache::FileObservation> {
    Ok(cache::FileObservation {
        path: value
            .get(b"path")
            .and_then(Value::as_str_bytes)
            .unwrap_or_default()
            .to_vec(),
        stat: fileio::Observation::from_json(value)?,
    })
}

fn receipt_answer(receipt: Option<cache::Receipt>) -> Answer {
    Answer::json(Value::object(vec![(
        "receipt",
        receipt.map(|item| item.to_value()).unwrap_or(Value::Null),
    )]))
}

fn dispatch(op: &str, request: &Request, progress: &mut dyn FnMut(f64, &str) -> Result<()>) -> Result<Answer> {
    match op {
        "open" => {
            let reader = packed::open(&request.path("path")?)?;
            let members = Value::Array(
                reader
                    .members
                    .iter()
                    .map(|member| {
                        Value::Array(vec![
                            Value::Str(member.name.clone()),
                            Value::uint(member.size as u128),
                            Value::uint(member.compressed_size as u128),
                            Value::uint(member.compression as u128),
                            Value::uint(member.crc32 as u128),
                            Value::Str(member.archive_name.clone()),
                        ])
                    })
                    .collect(),
            );
            Ok(Answer::json(Value::object(vec![
                ("tag_offset", Value::uint(reader.tag_offset as u128)),
                ("tag_size", Value::uint(reader.tag_size as u128)),
                ("descriptor", reader.descriptor.clone()),
                ("capture_manifest", reader.capture_manifest.clone()),
                ("members", members),
                ("identity", reader.identity.to_value()),
            ])))
        }
        "read_member" => {
            let state = request.state()?;
            let data = state.read_member(request.bytes("name")?, request.flag("verify"))?;
            Ok(Answer {
                json: Value::Object(Vec::new()),
                blob: data,
            })
        }
        "read_all" => {
            let state = request.state()?;
            let files = state.read_all(request.flag("verify"))?;
            let (list, blob) = files_answer(&files);
            Ok(Answer {
                json: Value::object(vec![("files", list)]),
                blob,
            })
        }
        "verify_all" => {
            request.state()?.verify_all(request.flag("include_pixels"))?;
            Ok(Answer::empty())
        }
        "verify_pixels" => {
            request.state()?.verify_pixels()?;
            Ok(Answer::empty())
        }
        "assert_unchanged" => {
            request.state()?.assert_unchanged()?;
            Ok(Answer::empty())
        }
        "is_packed" => Ok(Answer::json(Value::object(vec![(
            "result",
            Value::Bool(packed::is_packed(&request.path("path")?)),
        )]))),
        "pixel_hash" => Ok(Answer::json(Value::object(vec![(
            "digest",
            Value::from_str(&packed::pixel_hash_file(&request.path("path")?)?),
        )]))),
        "safe_name" => Ok(Answer::json(Value::object(vec![(
            "name",
            Value::Str(packed::safe_name(request.bytes("name")?)?),
        )]))),
        "write_packed" => {
            let height = request.field("height")?.py_int()? as u64;
            let width = request.field("width")?.py_int()? as u64;
            let channels = request.field("channels")?.py_int()? as u64;
            let pixels = request.slice(request.field("pixels")?)?.to_vec();
            if pixels.len() as u64 != height * width * channels * 2 {
                return Err(Error::value("the pixel data does not match its shape"));
            }
            let mut entries = Vec::new();
            for item in request.field("entries")?.as_array().cloned().unwrap_or_default() {
                let parts = item.as_array().cloned().unwrap_or_default();
                if parts.len() != 2 {
                    return Err(Error::type_error("an entry is [name, [offset, length]]"));
                }
                let name = parts[0].as_str_bytes().unwrap_or_default().to_vec();
                entries.push((name, request.slice(&parts[1])?.to_vec()));
            }
            let mut descriptor = request.field("descriptor")?.clone();
            let mut rows = packed::MemoryRows {
                height,
                width,
                channels,
                data: pixels,
            };
            let digest = packed::write_packed_fixed(
                &request.path("path")?,
                &mut rows,
                &entries,
                &mut descriptor,
                request.optional("scan_dpi"),
            )?;
            Ok(Answer::json(Value::object(vec![("pixel_sha256", Value::from_str(&digest))])))
        }
        "pack" => {
            let mut paths_list = Vec::new();
            if let Some(Value::Object(fields)) = request.optional("paths") {
                for (name, path) in fields {
                    paths_list.push((name.clone(), paths::value_to_path(path)?));
                }
            }
            let pack_request = capture::PackRequest {
                destination: request.path("destination")?,
                manifest: request.field("manifest")?.clone(),
                paths: paths_list,
                source: request.path("source")?,
                infrared: request.optional("infrared").map(paths::value_to_path).transpose()?,
                app_metadata: request.optional("app_metadata").map(paths::value_to_path).transpose()?,
            };
            let packed = capture::pack(&pack_request, progress)?;
            let (list, blob) = files_answer(&packed.entries);
            Ok(Answer {
                json: Value::object(vec![
                    ("descriptor", packed.descriptor),
                    ("manifest", packed.manifest),
                    ("files", list),
                ]),
                blob,
            })
        }
        "reduce" => {
            capture::reduce(
                &request.path("source")?,
                &request.path("destination")?,
                request.field("factor")?.py_int()?,
            )?;
            Ok(Answer::empty())
        }
        "verify_folder" => {
            let mut items = Vec::new();
            for item in request.field("items")?.as_array().cloned().unwrap_or_default() {
                let path = match item.get(b"path") {
                    Some(value) if !value.is_null() => Some(paths::value_to_path(value)?),
                    _ => None,
                };
                let prehashed = item
                    .get(b"prehashed")
                    .filter(|value| !value.is_null())
                    .cloned();
                items.push(capture::FolderItem {
                    relative: item.get(b"relative").cloned().unwrap_or(Value::Null),
                    expected: item.get(b"expected").cloned().unwrap_or(Value::Null),
                    path,
                    scan_source: item.get(b"scan_source").is_some_and(Value::truthy),
                    prehashed,
                });
            }
            let scan_hash = request.optional("scan_source_sha256").cloned().unwrap_or(Value::Null);
            capture::verify_folder(&items, &scan_hash)?;
            Ok(Answer::empty())
        }
        "cache_root" => Ok(Answer::json(Value::object(vec![(
            "path",
            paths::path_value(&cache::cache_root(&request.path("root")?)?),
        )]))),
        "member_target" => {
            let state = request.state()?;
            let target = cache::target_path(&request.path("root")?, &state, request.bytes("name")?)?;
            Ok(Answer::json(Value::object(vec![("path", paths::path_value(&target))])))
        }
        "materialize" => {
            let state = request.state()?;
            let target = cache::materialize(&request.path("root")?, &state, request.bytes("name")?)?;
            Ok(Answer::json(Value::object(vec![("path", paths::path_value(&target))])))
        }
        "observation" => Ok(Answer::json(
            cache::FileObservation::capture(&request.path("path")?)?.to_value(),
        )),
        "receipt_path" => Ok(Answer::json(Value::object(vec![(
            "path",
            paths::path_value(&cache::receipt_path(
                &request.path("root")?,
                &request.path("path")?,
                request.field("content_id")?,
            )?),
        )]))),
        "receipt_lookup" => Ok(receipt_answer(cache::lookup(
            &request.path("root")?,
            &request.path("path")?,
            request.field("content_id")?,
        )?)),
        "receipt_locate" => {
            let (observation, content, target) = cache::locate(
                &request.path("root")?,
                &request.path("path")?,
                request.field("content_id")?,
            )?;
            Ok(Answer::json(Value::object(vec![
                ("observation", observation.to_value()),
                ("content_id", Value::from_str(&content)),
                ("path", paths::path_value(&target)),
            ])))
        }
        "receipt_find" => {
            let observation = observation_from(request.field("observation")?)?;
            let content = pyjson::wtf8_lossy(request.bytes("content_id")?);
            Ok(receipt_answer(cache::find(&request.path("root")?, &observation, &content)))
        }
        "receipt_finish" => {
            let observation = observation_from(request.field("observation")?)?;
            let content = pyjson::wtf8_lossy(request.bytes("content_id")?);
            let receipt = cache::finish(
                &request.path("root")?,
                &request.path("path")?,
                observation,
                content,
                request.field("details")?.clone(),
            )?;
            Ok(receipt_answer(Some(receipt)))
        }
        "verify_packed_receipt" => {
            let state = request.state()?;
            let (receipt, verified) = cache::verify_packed(
                &request.path("root")?,
                &request.path("path")?,
                request.field("content_id")?,
                &state,
                request.flag("force"),
            )?;
            Ok(Answer::json(Value::object(vec![
                ("receipt", receipt.to_value()),
                ("verified", Value::Bool(verified)),
            ])))
        }
        _ => Err(Error::new(Kind::Value, format!("unknown native format operation: {op}"))),
    }
}

fn into_buffer(data: Vec<u8>, out: *mut Buffer) {
    let mut data = std::mem::ManuallyDrop::new(data);
    unsafe {
        *out = Buffer {
            data: data.as_mut_ptr(),
            length: data.len(),
            capacity: data.capacity(),
        };
    }
}

/// Run one file-format operation.
///
/// Returns 0 with the framed answer in `out`, 1 with a framed JSON error
/// (`kind`, `message`, and `errno`, `filename`, `key` where they apply), or
/// 2 for an invalid pointer. Free `out` with `nkcolor_formats_free`.
///
/// # Safety
///
/// `op` and `request` must address `op_length` and `request_length` bytes;
/// `out` must be writable. `progress`, when set, is called with `context`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_formats_call(
    op: *const u8,
    op_length: usize,
    request: *const u8,
    request_length: usize,
    progress: ProgressCallback,
    context: *mut c_void,
    out: *mut Buffer,
) -> i32 {
    if op.is_null() || request.is_null() || out.is_null() {
        return 2;
    }
    let op = unsafe { slice::from_raw_parts(op, op_length) };
    let request = unsafe { slice::from_raw_parts(request, request_length) };
    let mut report = |value: f64, detail: &str| -> Result<()> {
        if let Some(callback) = progress {
            if unsafe { callback(context, value, detail.as_ptr(), detail.len()) } != 0 {
                let mut error = Error::new(Kind::Deferred, "the progress callback raised an error");
                error.errno = Some(-1);
                return Err(error);
            }
        }
        Ok(())
    };
    let result = std::str::from_utf8(op)
        .map_err(|_| Error::value("the native format operation is not text"))
        .and_then(|op| {
            let parsed = parse_request(request)?;
            dispatch(op, &parsed, &mut report)
        });
    match result {
        Ok(answer) => {
            into_buffer(answer.frame(), out);
            0
        }
        Err(error) => {
            into_buffer(Answer::json(error.to_json()).frame(), out);
            1
        }
    }
}

/// Free an answer of `nkcolor_formats_call`.
///
/// # Safety
///
/// `buffer` must come from `nkcolor_formats_call` and be freed once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_formats_free(buffer: Buffer) {
    if !buffer.data.is_null() {
        drop(unsafe { Vec::from_raw_parts(buffer.data, buffer.length, buffer.capacity) });
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nkcolor_formats_version() -> u32 {
    VERSION
}
