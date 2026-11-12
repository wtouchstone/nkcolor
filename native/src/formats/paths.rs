//! Paths between Python `str` (as JSON text, lone surrogates included) and
//! the operating system, as Python converts them: `surrogateescape` bytes on
//! POSIX and UTF-16 code units on Windows.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use super::error::{Error, Result};
use super::pyjson::{code_points, push_code_point, Value};

/// The path that a JSON string names.
pub fn value_to_path(value: &Value) -> Result<PathBuf> {
    let Some(bytes) = value.as_str_bytes() else {
        return Err(Error::type_error(format!(
            "expected str, bytes or os.PathLike object, not {}",
            value.type_name()
        )));
    };
    Ok(PathBuf::from(wtf8_to_os(bytes)))
}

#[cfg(unix)]
pub fn wtf8_to_os(bytes: &[u8]) -> OsString {
    use std::os::unix::ffi::OsStringExt;
    let mut output = Vec::with_capacity(bytes.len());
    for point in code_points(bytes) {
        if (0xDC80..=0xDCFF).contains(&point) {
            output.push((point - 0xDC00) as u8);
        } else {
            push_code_point(&mut output, point);
        }
    }
    OsString::from_vec(output)
}

#[cfg(windows)]
pub fn wtf8_to_os(bytes: &[u8]) -> OsString {
    use std::os::windows::ffi::OsStringExt;
    let mut units: Vec<u16> = Vec::with_capacity(bytes.len());
    for point in code_points(bytes) {
        if point >= 0x10000 {
            let value = point - 0x10000;
            units.push((0xD800 | (value >> 10)) as u16);
            units.push((0xDC00 | (value & 0x3FF)) as u16);
        } else {
            units.push(point as u16);
        }
    }
    OsString::from_wide(&units)
}

/// The Python `str` of a path, as WTF-8.
#[cfg(unix)]
pub fn os_to_wtf8(path: &Path) -> Vec<u8> {
    use std::os::unix::ffi::OsStrExt;
    let bytes = path.as_os_str().as_bytes();
    let mut output = Vec::with_capacity(bytes.len());
    let mut index = 0usize;
    while index < bytes.len() {
        match std::str::from_utf8(&bytes[index..]) {
            Ok(text) => {
                output.extend_from_slice(text.as_bytes());
                break;
            }
            Err(error) => {
                let valid = error.valid_up_to();
                output.extend_from_slice(&bytes[index..index + valid]);
                index += valid;
                let bad = error.error_len().unwrap_or(bytes.len() - index);
                for byte in &bytes[index..index + bad] {
                    push_code_point(&mut output, 0xDC00 + *byte as u32);
                }
                index += bad;
            }
        }
    }
    output
}

#[cfg(windows)]
pub fn os_to_wtf8(path: &Path) -> Vec<u8> {
    use std::os::windows::ffi::OsStrExt;
    let units: Vec<u16> = path.as_os_str().encode_wide().collect();
    let mut output = Vec::with_capacity(units.len());
    let mut index = 0usize;
    while index < units.len() {
        let unit = units[index] as u32;
        if (0xD800..0xDC00).contains(&unit)
            && index + 1 < units.len()
            && (0xDC00..0xE000).contains(&(units[index + 1] as u32))
        {
            let low = units[index + 1] as u32;
            push_code_point(&mut output, 0x10000 + ((unit - 0xD800) << 10) + (low - 0xDC00));
            index += 2;
        } else {
            push_code_point(&mut output, unit);
            index += 1;
        }
    }
    output
}

pub fn path_value(path: &Path) -> Value {
    Value::Str(os_to_wtf8(path))
}

/// Python's `str(path)` for messages.
pub fn display(path: &Path) -> String {
    super::pyjson::wtf8_lossy(&os_to_wtf8(path))
}

/// `PurePath.name`: the last component.
pub fn file_name(path: &Path) -> Vec<u8> {
    match path.file_name() {
        Some(name) => os_to_wtf8(Path::new(name)),
        None => Vec::new(),
    }
}
