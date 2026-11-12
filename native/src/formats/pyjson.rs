//! JSON with the semantics of Python's `json` module (CPython 3.13, C
//! scanner), so the Rust port reads and writes the same bytes as the Python
//! reference:
//!
//! - `loads` accepts what `json.loads` accepts: `NaN`, `Infinity`,
//!   `-Infinity`, lone UTF-16 surrogates, duplicate keys (the last value
//!   wins, at the first key's place), and bytes in UTF-8, UTF-16 or UTF-32
//!   (`json.detect_encoding`).
//! - `dumps_compact_sorted` writes what `json.dumps(value, sort_keys=True,
//!   separators=(",", ":"))` writes, with `ensure_ascii` and Python's float
//!   `repr`.
//!
//! Strings are held as WTF-8 bytes, so a lone surrogate survives a round
//! trip and byte order is code-point order (Python's key sort order).

use std::fmt::Write as _;

use super::error::{Error, Kind, Result};

#[derive(Clone, Debug)]
pub enum Value {
    Null,
    Bool(bool),
    /// An integer of any size, as canonical decimal text.
    Int(String),
    Float(f64),
    /// WTF-8 bytes.
    Str(Vec<u8>),
    Array(Vec<Value>),
    /// Insertion order, unique keys (WTF-8).
    Object(Vec<(Vec<u8>, Value)>),
}

const MAX_DEPTH: usize = 900;

impl Value {
    pub fn from_str(text: &str) -> Value {
        Value::Str(text.as_bytes().to_vec())
    }

    pub fn int(value: i128) -> Value {
        Value::Int(value.to_string())
    }

    pub fn uint(value: u128) -> Value {
        Value::Int(value.to_string())
    }

    pub fn object(fields: Vec<(&str, Value)>) -> Value {
        let mut object = Value::Object(Vec::new());
        for (key, value) in fields {
            object.insert(key.as_bytes(), value);
        }
        object
    }

    pub fn as_str_bytes(&self) -> Option<&[u8]> {
        match self {
            Value::Str(bytes) => Some(bytes),
            _ => None,
        }
    }

    /// The string as Rust text, when it holds no lone surrogate.
    pub fn as_text(&self) -> Option<&str> {
        self.as_str_bytes().and_then(|bytes| std::str::from_utf8(bytes).ok())
    }

    pub fn as_object(&self) -> Option<&Vec<(Vec<u8>, Value)>> {
        match self {
            Value::Object(fields) => Some(fields),
            _ => None,
        }
    }

    pub fn as_object_mut(&mut self) -> Option<&mut Vec<(Vec<u8>, Value)>> {
        match self {
            Value::Object(fields) => Some(fields),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&Vec<Value>> {
        match self {
            Value::Array(items) => Some(items),
            _ => None,
        }
    }

    pub fn is_null(&self) -> bool {
        matches!(self, Value::Null)
    }

    /// `dict.get(key)`.
    pub fn get(&self, key: &[u8]) -> Option<&Value> {
        self.as_object()
            .and_then(|fields| fields.iter().find(|(name, _)| name == key).map(|(_, value)| value))
    }

    pub fn get_mut(&mut self, key: &[u8]) -> Option<&mut Value> {
        self.as_object_mut().and_then(|fields| {
            fields
                .iter_mut()
                .find(|(name, _)| name == key)
                .map(|(_, value)| value)
        })
    }

    /// `dict[key] = value`: an existing key keeps its place.
    pub fn insert(&mut self, key: &[u8], value: Value) {
        if let Value::Object(fields) = self {
            if let Some(slot) = fields.iter_mut().find(|(name, _)| name == key) {
                slot.1 = value;
            } else {
                fields.push((key.to_vec(), value));
            }
        }
    }

    /// `dict.pop(key, None)`.
    pub fn remove(&mut self, key: &[u8]) -> Option<Value> {
        if let Value::Object(fields) = self {
            if let Some(index) = fields.iter().position(|(name, _)| name == key) {
                return Some(fields.remove(index).1);
            }
        }
        None
    }

    /// `dict[key]`, with Python's errors: a `KeyError` for a missing key and
    /// a `TypeError` when the value is not a dictionary.
    pub fn index(&self, key: &[u8]) -> Result<&Value> {
        match self {
            Value::Object(_) => self
                .get(key)
                .ok_or_else(|| Error::key(Value::Str(key.to_vec()))),
            Value::Array(_) => Err(Error::type_error(
                "list indices must be integers or slices, not str",
            )),
            Value::Str(_) => Err(Error::type_error(
                "string indices must be integers, not 'str'",
            )),
            other => Err(Error::type_error(format!(
                "'{}' object is not subscriptable",
                other.type_name()
            ))),
        }
    }

    pub fn index_mut(&mut self, key: &[u8]) -> Result<&mut Value> {
        match self {
            Value::Object(_) => {
                let missing = Error::key(Value::Str(key.to_vec()));
                self.get_mut(key).ok_or(missing)
            }
            other => Err(Error::type_error(format!(
                "'{}' object does not support item assignment",
                other.type_name()
            ))),
        }
    }

    /// The Python type name of the value.
    pub fn type_name(&self) -> &'static str {
        match self {
            Value::Null => "NoneType",
            Value::Bool(_) => "bool",
            Value::Int(_) => "int",
            Value::Float(_) => "float",
            Value::Str(_) => "str",
            Value::Array(_) => "list",
            Value::Object(_) => "dict",
        }
    }

    /// Python truth value.
    pub fn truthy(&self) -> bool {
        match self {
            Value::Null => false,
            Value::Bool(value) => *value,
            Value::Int(text) => text != "0",
            Value::Float(value) => *value != 0.0,
            Value::Str(bytes) => !bytes.is_empty(),
            Value::Array(items) => !items.is_empty(),
            Value::Object(fields) => !fields.is_empty(),
        }
    }

    /// The value as a Python number (`bool` counts as an integer), or None.
    fn number(&self) -> Option<Number> {
        match self {
            Value::Bool(value) => Some(Number::Int(*value as i128)),
            Value::Int(text) => text.parse::<i128>().ok().map(Number::Int).or(Some(Number::BigInt)),
            Value::Float(value) => Some(Number::Float(*value)),
            _ => None,
        }
    }

    /// Python `==` between two JSON values.
    pub fn py_eq(&self, other: &Value) -> bool {
        match (self, other) {
            (Value::Null, Value::Null) => true,
            (Value::Str(a), Value::Str(b)) => a == b,
            (Value::Int(a), Value::Int(b)) => a == b,
            (Value::Array(a), Value::Array(b)) => {
                a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.py_eq(y))
            }
            (Value::Object(a), Value::Object(b)) => {
                a.len() == b.len()
                    && a.iter().all(|(key, value)| {
                        b.iter()
                            .find(|(other_key, _)| other_key == key)
                            .is_some_and(|(_, other_value)| value.py_eq(other_value))
                    })
            }
            _ => match (self.number(), other.number()) {
                (Some(a), Some(b)) => a.eq(&b),
                _ => false,
            },
        }
    }

    /// Python `int(value)` for the JSON types the reference passes to it.
    pub fn py_int(&self) -> Result<i128> {
        match self {
            Value::Bool(value) => Ok(*value as i128),
            Value::Int(text) => text
                .parse::<i128>()
                .map_err(|_| Error::new(Kind::Overflow, "the integer is too large")),
            Value::Float(value) => {
                if value.is_nan() {
                    Err(Error::value("cannot convert float NaN to integer"))
                } else if value.is_infinite() {
                    Err(Error::new(
                        Kind::Overflow,
                        "cannot convert float infinity to integer",
                    ))
                } else {
                    Ok(value.trunc() as i128)
                }
            }
            Value::Str(bytes) => {
                let text = String::from_utf8_lossy(bytes);
                let trimmed = text.trim().replace('_', "");
                trimmed.parse::<i128>().map_err(|_| {
                    Error::value(format!(
                        "invalid literal for int() with base 10: {}",
                        self.py_repr()
                    ))
                })
            }
            other => Err(Error::type_error(format!(
                "int() argument must be a string, a bytes-like object or a real number, not '{}'",
                other.type_name()
            ))),
        }
    }

    /// Python `float(value)` for the JSON types the reference passes to it.
    pub fn py_float(&self) -> Result<f64> {
        match self {
            Value::Bool(value) => Ok(*value as i32 as f64),
            Value::Int(text) => text
                .parse::<f64>()
                .map_err(|_| Error::new(Kind::Overflow, "int too large to convert to float")),
            Value::Float(value) => Ok(*value),
            Value::Str(bytes) => {
                let text = String::from_utf8_lossy(bytes);
                let trimmed = text.trim().replace('_', "");
                let lower = trimmed.to_ascii_lowercase();
                let parsed = match lower.as_str() {
                    "inf" | "+inf" | "infinity" | "+infinity" => Some(f64::INFINITY),
                    "-inf" | "-infinity" => Some(f64::NEG_INFINITY),
                    "nan" | "+nan" | "-nan" => Some(f64::NAN),
                    _ => trimmed.parse::<f64>().ok(),
                };
                parsed.ok_or_else(|| {
                    Error::value(format!(
                        "could not convert string to float: {}",
                        self.py_repr()
                    ))
                })
            }
            other => Err(Error::type_error(format!(
                "float() argument must be a string or a real number, not '{}'",
                other.type_name()
            ))),
        }
    }

    /// Python `str(value)`.
    pub fn py_str(&self) -> String {
        match self {
            Value::Str(bytes) => wtf8_lossy(bytes),
            other => other.py_repr(),
        }
    }

    /// Python `repr(value)`. Exact for ASCII text; other printable text is
    /// kept as it is.
    pub fn py_repr(&self) -> String {
        match self {
            Value::Null => "None".to_string(),
            Value::Bool(true) => "True".to_string(),
            Value::Bool(false) => "False".to_string(),
            Value::Int(text) => text.clone(),
            Value::Float(value) => float_repr(*value),
            Value::Str(bytes) => str_repr(bytes),
            Value::Array(items) => {
                let parts: Vec<String> = items.iter().map(Value::py_repr).collect();
                format!("[{}]", parts.join(", "))
            }
            Value::Object(fields) => {
                let parts: Vec<String> = fields
                    .iter()
                    .map(|(key, value)| format!("{}: {}", str_repr(key), value.py_repr()))
                    .collect();
                format!("{{{}}}", parts.join(", "))
            }
        }
    }
}

enum Number {
    Int(i128),
    BigInt,
    Float(f64),
}

impl Number {
    fn eq(&self, other: &Number) -> bool {
        match (self, other) {
            (Number::Int(a), Number::Int(b)) => a == b,
            (Number::Float(a), Number::Float(b)) => a == b,
            (Number::Int(i), Number::Float(f)) | (Number::Float(f), Number::Int(i)) => {
                f.is_finite() && f.fract() == 0.0 && f.abs() < 1.7e38 && (*f as i128) == *i
            }
            _ => false,
        }
    }
}

// ---------------------------------------------------------------- WTF-8

/// Append one code point (a lone surrogate included) as WTF-8.
pub fn push_code_point(output: &mut Vec<u8>, point: u32) {
    if point < 0x80 {
        output.push(point as u8);
    } else if point < 0x800 {
        output.push(0xC0 | (point >> 6) as u8);
        output.push(0x80 | (point & 0x3F) as u8);
    } else if point < 0x10000 {
        output.push(0xE0 | (point >> 12) as u8);
        output.push(0x80 | ((point >> 6) & 0x3F) as u8);
        output.push(0x80 | (point & 0x3F) as u8);
    } else {
        output.push(0xF0 | (point >> 18) as u8);
        output.push(0x80 | ((point >> 12) & 0x3F) as u8);
        output.push(0x80 | ((point >> 6) & 0x3F) as u8);
        output.push(0x80 | (point & 0x3F) as u8);
    }
}

/// The code points of WTF-8 bytes. The bytes are always well formed here:
/// they come from `push_code_point` or from Rust text.
pub fn code_points(bytes: &[u8]) -> impl Iterator<Item = u32> + '_ {
    let mut index = 0usize;
    std::iter::from_fn(move || {
        if index >= bytes.len() {
            return None;
        }
        let first = bytes[index] as u32;
        let (length, initial) = if first < 0x80 {
            (1, first)
        } else if first < 0xE0 {
            (2, first & 0x1F)
        } else if first < 0xF0 {
            (3, first & 0x0F)
        } else {
            (4, first & 0x07)
        };
        let mut point = initial;
        for offset in 1..length {
            point = (point << 6) | (bytes.get(index + offset).copied().unwrap_or(0x80) as u32 & 0x3F);
        }
        index += length;
        Some(point)
    })
}

/// WTF-8 as Rust text; a lone surrogate becomes U+FFFD.
pub fn wtf8_lossy(bytes: &[u8]) -> String {
    match std::str::from_utf8(bytes) {
        Ok(text) => text.to_string(),
        Err(_) => code_points(bytes)
            .map(|point| char::from_u32(point).unwrap_or('\u{FFFD}'))
            .collect(),
    }
}

/// Python's `repr` of a string. ASCII is exact; other characters are kept,
/// except C1 controls and lone surrogates, which are escaped.
pub fn str_repr(bytes: &[u8]) -> String {
    let points: Vec<u32> = code_points(bytes).collect();
    let has_single = points.contains(&('\'' as u32));
    let has_double = points.contains(&('"' as u32));
    let quote = if has_single && !has_double { '"' } else { '\'' };
    let mut output = String::new();
    output.push(quote);
    for point in points {
        match point {
            0x5C => output.push_str("\\\\"),
            0x0A => output.push_str("\\n"),
            0x0D => output.push_str("\\r"),
            0x09 => output.push_str("\\t"),
            _ if point == quote as u32 => {
                output.push('\\');
                output.push(quote);
            }
            0x20..=0x7E => output.push(point as u8 as char),
            0x00..=0x1F | 0x7F..=0xA0 | 0xAD => {
                let _ = write!(output, "\\x{point:02x}");
            }
            0xD800..=0xDFFF => {
                let _ = write!(output, "\\u{point:04x}");
            }
            _ => output.push(char::from_u32(point).unwrap_or('\u{FFFD}')),
        }
    }
    output.push(quote);
    output
}

// ---------------------------------------------------------------- decoding

/// The input text form, which decides how Python decodes it first.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Source {
    /// `json.loads(bytes)`: `detect_encoding`, then `surrogatepass`.
    Bytes,
    /// `json.loads(path.read_text(encoding="utf-8"))`: strict UTF-8 text.
    Utf8Text,
}

fn decode_error(message: &str) -> Error {
    // UnicodeDecodeError and JSONDecodeError are both ValueError.
    Error::value(message)
}

fn detect_encoding(data: &[u8]) -> &'static str {
    if data.starts_with(&[0x00, 0x00, 0xFE, 0xFF]) || data.starts_with(&[0xFF, 0xFE, 0x00, 0x00]) {
        return "utf-32";
    }
    if data.starts_with(&[0xFE, 0xFF]) || data.starts_with(&[0xFF, 0xFE]) {
        return "utf-16";
    }
    if data.starts_with(&[0xEF, 0xBB, 0xBF]) {
        return "utf-8-sig";
    }
    if data.len() >= 4 {
        if data[0] == 0 {
            return if data[1] != 0 { "utf-16-be" } else { "utf-32-be" };
        }
        if data[1] == 0 {
            return if data[2] != 0 || data[3] != 0 {
                "utf-16-le"
            } else {
                "utf-32-le"
            };
        }
    } else if data.len() == 2 {
        if data[0] == 0 {
            return "utf-16-be";
        }
        if data[1] == 0 {
            return "utf-16-le";
        }
    }
    "utf-8"
}

/// Decode UTF-8. `surrogates` allows encoded surrogates (`surrogatepass`).
fn decode_utf8(data: &[u8], surrogates: bool) -> Result<Vec<u32>> {
    let mut output = Vec::with_capacity(data.len());
    let mut index = 0usize;
    let invalid = || decode_error("'utf-8' codec can't decode bytes: invalid data");
    while index < data.len() {
        let first = data[index];
        if first < 0x80 {
            output.push(first as u32);
            index += 1;
            continue;
        }
        let (length, minimum, initial) = match first {
            0xC2..=0xDF => (2, 0x80, (first & 0x1F) as u32),
            0xE0..=0xEF => (3, 0x800, (first & 0x0F) as u32),
            0xF0..=0xF4 => (4, 0x10000, (first & 0x07) as u32),
            _ => return Err(invalid()),
        };
        if index + length > data.len() {
            return Err(invalid());
        }
        let mut point = initial;
        for offset in 1..length {
            let byte = data[index + offset];
            if byte & 0xC0 != 0x80 {
                return Err(invalid());
            }
            point = (point << 6) | (byte & 0x3F) as u32;
        }
        if point < minimum || point > 0x10FFFF {
            return Err(invalid());
        }
        if (0xD800..=0xDFFF).contains(&point) && !surrogates {
            return Err(invalid());
        }
        output.push(point);
        index += length;
    }
    Ok(output)
}

fn decode_utf16(data: &[u8], big_endian: bool) -> Result<Vec<u32>> {
    if data.len() % 2 != 0 {
        return Err(decode_error("'utf-16' codec can't decode byte: truncated data"));
    }
    let units: Vec<u32> = data
        .chunks_exact(2)
        .map(|pair| {
            if big_endian {
                u16::from_be_bytes([pair[0], pair[1]]) as u32
            } else {
                u16::from_le_bytes([pair[0], pair[1]]) as u32
            }
        })
        .collect();
    let mut output = Vec::with_capacity(units.len());
    let mut index = 0usize;
    while index < units.len() {
        let unit = units[index];
        if (0xD800..0xDC00).contains(&unit)
            && index + 1 < units.len()
            && (0xDC00..0xE000).contains(&units[index + 1])
        {
            output.push(0x10000 + ((unit - 0xD800) << 10) + (units[index + 1] - 0xDC00));
            index += 2;
        } else {
            output.push(unit);
            index += 1;
        }
    }
    Ok(output)
}

fn decode_utf32(data: &[u8], big_endian: bool) -> Result<Vec<u32>> {
    if data.len() % 4 != 0 {
        return Err(decode_error("'utf-32' codec can't decode bytes: truncated data"));
    }
    data.chunks_exact(4)
        .map(|quad| {
            let point = if big_endian {
                u32::from_be_bytes([quad[0], quad[1], quad[2], quad[3]])
            } else {
                u32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]])
            };
            if point > 0x10FFFF {
                Err(decode_error("'utf-32' codec can't decode bytes: code point not in range"))
            } else {
                Ok(point)
            }
        })
        .collect()
}

fn decode(data: &[u8], source: Source) -> Result<Vec<u32>> {
    if source == Source::Utf8Text {
        let text = decode_utf8(data, false)?;
        if text.first() == Some(&0xFEFF) {
            return Err(decode_error("Unexpected UTF-8 BOM (decode using utf-8-sig)"));
        }
        return Ok(text);
    }
    match detect_encoding(data) {
        "utf-32" => {
            let big = data.starts_with(&[0x00, 0x00, 0xFE, 0xFF]);
            decode_utf32(&data[4..], big)
        }
        "utf-16" => {
            let big = data.starts_with(&[0xFE, 0xFF]);
            decode_utf16(&data[2..], big)
        }
        "utf-8-sig" => decode_utf8(&data[3..], true),
        "utf-16-be" => decode_utf16(data, true),
        "utf-16-le" => decode_utf16(data, false),
        "utf-32-be" => decode_utf32(data, true),
        "utf-32-le" => decode_utf32(data, false),
        _ => decode_utf8(data, true),
    }
}

// ---------------------------------------------------------------- parsing

struct Parser<'a> {
    text: &'a [u32],
    depth: usize,
}

fn syntax(message: &str, position: usize) -> Error {
    decode_error(&format!("{message}: char {position}"))
}

fn is_ws(point: u32) -> bool {
    matches!(point, 0x20 | 0x09 | 0x0A | 0x0D)
}

fn is_digit(point: u32) -> bool {
    (0x30..=0x39).contains(&point)
}

impl Parser<'_> {
    fn at(&self, index: usize) -> Option<u32> {
        self.text.get(index).copied()
    }

    fn skip_ws(&self, mut index: usize) -> usize {
        while self.at(index).is_some_and(is_ws) {
            index += 1;
        }
        index
    }

    fn matches(&self, index: usize, word: &str) -> bool {
        word.bytes()
            .enumerate()
            .all(|(offset, byte)| self.at(index + offset) == Some(byte as u32))
    }

    fn value(&mut self, index: usize) -> Result<(Value, usize)> {
        let Some(first) = self.at(index) else {
            return Err(syntax("Expecting value", index));
        };
        match first {
            0x22 => {
                let (text, end) = self.string(index + 1)?;
                Ok((Value::Str(text), end))
            }
            0x7B => self.nested(index, true),
            0x5B => self.nested(index, false),
            0x6E if self.matches(index, "null") => Ok((Value::Null, index + 4)),
            0x74 if self.matches(index, "true") => Ok((Value::Bool(true), index + 4)),
            0x66 if self.matches(index, "false") => Ok((Value::Bool(false), index + 5)),
            0x4E if self.matches(index, "NaN") => Ok((Value::Float(f64::NAN), index + 3)),
            0x49 if self.matches(index, "Infinity") => {
                Ok((Value::Float(f64::INFINITY), index + 8))
            }
            0x2D if self.matches(index, "-Infinity") => {
                Ok((Value::Float(f64::NEG_INFINITY), index + 9))
            }
            _ => self.number(index),
        }
    }

    fn nested(&mut self, index: usize, object: bool) -> Result<(Value, usize)> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(Error::new(
                Kind::Recursion,
                "maximum recursion depth exceeded while decoding a JSON object from a unicode string",
            ));
        }
        let result = if object {
            self.object(index + 1)
        } else {
            self.array(index + 1)
        };
        self.depth -= 1;
        result
    }

    fn number(&self, start: usize) -> Result<(Value, usize)> {
        let mut index = start;
        if self.at(index) == Some(0x2D) {
            index += 1;
        }
        match self.at(index) {
            Some(point) if (0x31..=0x39).contains(&point) => {
                index += 1;
                while self.at(index).is_some_and(is_digit) {
                    index += 1;
                }
            }
            Some(0x30) => index += 1,
            _ => return Err(syntax("Expecting value", start)),
        }
        let mut is_float = false;
        if self.at(index) == Some(0x2E) && self.at(index + 1).is_some_and(is_digit) {
            is_float = true;
            index += 2;
            while self.at(index).is_some_and(is_digit) {
                index += 1;
            }
        }
        if matches!(self.at(index), Some(0x65) | Some(0x45)) {
            let exponent_start = index;
            index += 1;
            if matches!(self.at(index), Some(0x2D) | Some(0x2B)) {
                index += 1;
            }
            let digits_start = index;
            while self.at(index).is_some_and(is_digit) {
                index += 1;
            }
            if index > digits_start {
                is_float = true;
            } else {
                index = exponent_start;
            }
        }
        let literal: String = self.text[start..index]
            .iter()
            .map(|point| *point as u8 as char)
            .collect();
        if is_float {
            let value = literal
                .parse::<f64>()
                .map_err(|_| syntax("Expecting value", start))?;
            Ok((Value::Float(value), index))
        } else if literal == "-0" {
            Ok((Value::Int("0".to_string()), index))
        } else {
            Ok((Value::Int(literal), index))
        }
    }

    fn hex4(&self, index: usize) -> Option<u32> {
        let mut value = 0u32;
        for offset in 0..4 {
            let point = self.at(index + offset)?;
            let digit = char::from_u32(point)?.to_digit(16)?;
            value = value * 16 + digit;
        }
        Some(value)
    }

    fn string(&self, start: usize) -> Result<(Vec<u8>, usize)> {
        let mut output = Vec::new();
        let mut index = start;
        loop {
            let Some(point) = self.at(index) else {
                return Err(syntax("Unterminated string starting at", start - 1));
            };
            match point {
                0x22 => return Ok((output, index + 1)),
                0x5C => {
                    let Some(escape) = self.at(index + 1) else {
                        return Err(syntax("Unterminated string starting at", start - 1));
                    };
                    index += 2;
                    let decoded = match escape {
                        0x22 => 0x22,
                        0x5C => 0x5C,
                        0x2F => 0x2F,
                        0x62 => 0x08,
                        0x66 => 0x0C,
                        0x6E => 0x0A,
                        0x72 => 0x0D,
                        0x74 => 0x09,
                        0x75 => {
                            let Some(mut unit) = self.hex4(index) else {
                                return Err(syntax("Invalid \\uXXXX escape", index - 1));
                            };
                            index += 4;
                            if (0xD800..0xDC00).contains(&unit)
                                && self.at(index) == Some(0x5C)
                                && self.at(index + 1) == Some(0x75)
                            {
                                if let Some(low) = self.hex4(index + 2) {
                                    if (0xDC00..0xE000).contains(&low) {
                                        unit = 0x10000 + ((unit - 0xD800) << 10) + (low - 0xDC00);
                                        index += 6;
                                    }
                                }
                            }
                            unit
                        }
                        _ => return Err(syntax("Invalid \\escape", index - 2)),
                    };
                    push_code_point(&mut output, decoded);
                }
                point if point < 0x20 => {
                    return Err(syntax("Invalid control character at", index));
                }
                point => {
                    push_code_point(&mut output, point);
                    index += 1;
                }
            }
        }
    }

    fn object(&mut self, start: usize) -> Result<(Value, usize)> {
        let mut fields: Vec<(Vec<u8>, Value)> = Vec::new();
        let mut index = self.skip_ws(start);
        if self.at(index) == Some(0x7D) {
            return Ok((Value::Object(fields), index + 1));
        }
        loop {
            if self.at(index) != Some(0x22) {
                return Err(syntax(
                    "Expecting property name enclosed in double quotes",
                    index,
                ));
            }
            let (key, after_key) = self.string(index + 1)?;
            index = self.skip_ws(after_key);
            if self.at(index) != Some(0x3A) {
                return Err(syntax("Expecting ':' delimiter", index));
            }
            index = self.skip_ws(index + 1);
            let (value, after_value) = self.value(index)?;
            if let Some(slot) = fields.iter_mut().find(|(name, _)| *name == key) {
                slot.1 = value;
            } else {
                fields.push((key, value));
            }
            index = self.skip_ws(after_value);
            match self.at(index) {
                Some(0x7D) => return Ok((Value::Object(fields), index + 1)),
                Some(0x2C) => {}
                _ => return Err(syntax("Expecting ',' delimiter", index)),
            }
            let comma = index;
            index = self.skip_ws(index + 1);
            if self.at(index) == Some(0x7D) {
                return Err(syntax("Illegal trailing comma before end of object", comma));
            }
        }
    }

    fn array(&mut self, start: usize) -> Result<(Value, usize)> {
        let mut items = Vec::new();
        let mut index = self.skip_ws(start);
        if self.at(index) == Some(0x5D) {
            return Ok((Value::Array(items), index + 1));
        }
        loop {
            let (value, after_value) = self.value(index)?;
            items.push(value);
            index = self.skip_ws(after_value);
            match self.at(index) {
                Some(0x5D) => return Ok((Value::Array(items), index + 1)),
                Some(0x2C) => {}
                _ => return Err(syntax("Expecting ',' delimiter", index)),
            }
            let comma = index;
            index = self.skip_ws(index + 1);
            if self.at(index) == Some(0x5D) {
                return Err(syntax("Illegal trailing comma before end of array", comma));
            }
        }
    }
}

/// `json.loads` on bytes (or on UTF-8 text, see `Source`).
pub fn loads(data: &[u8], source: Source) -> Result<Value> {
    let text = decode(data, source)?;
    let mut parser = Parser { text: &text, depth: 0 };
    let start = parser.skip_ws(0);
    let (value, end) = parser.value(start)?;
    let end = parser.skip_ws(end);
    if end != text.len() {
        return Err(syntax("Extra data", end));
    }
    Ok(value)
}

// ---------------------------------------------------------------- writing

/// Python's `float.__repr__`.
pub fn float_repr(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_string();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf" } else { "-inf" }.to_string();
    }
    if value == 0.0 {
        return if value.is_sign_negative() { "-0.0" } else { "0.0" }.to_string();
    }
    // Rust's `{:e}` gives the shortest round-trip digits, as Python's repr.
    let scientific = format!("{:e}", value.abs());
    let (mantissa, exponent) = scientific.split_once('e').expect("exponent");
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    let exponent: i32 = exponent.parse().expect("exponent digits");
    let decimal_point = exponent + 1;
    let mut output = String::new();
    if value < 0.0 {
        output.push('-');
    }
    if !(-4 < decimal_point && decimal_point <= 16) {
        output.push_str(&digits[..1]);
        if digits.len() > 1 {
            output.push('.');
            output.push_str(&digits[1..]);
        }
        let sign = if exponent < 0 { '-' } else { '+' };
        let _ = write!(output, "e{sign}{:02}", exponent.abs());
    } else if decimal_point <= 0 {
        output.push_str("0.");
        for _ in 0..(-decimal_point) {
            output.push('0');
        }
        output.push_str(&digits);
    } else if decimal_point as usize >= digits.len() {
        output.push_str(&digits);
        for _ in 0..(decimal_point as usize - digits.len()) {
            output.push('0');
        }
        output.push_str(".0");
    } else {
        output.push_str(&digits[..decimal_point as usize]);
        output.push('.');
        output.push_str(&digits[decimal_point as usize..]);
    }
    output
}

fn json_float(value: f64) -> String {
    if value.is_nan() {
        "NaN".to_string()
    } else if value.is_infinite() {
        if value > 0.0 { "Infinity" } else { "-Infinity" }.to_string()
    } else {
        float_repr(value)
    }
}

/// `ensure_ascii` string encoding.
fn write_string(output: &mut Vec<u8>, bytes: &[u8]) {
    output.push(b'"');
    for point in code_points(bytes) {
        match point {
            0x22 => output.extend_from_slice(b"\\\""),
            0x5C => output.extend_from_slice(b"\\\\"),
            0x0A => output.extend_from_slice(b"\\n"),
            0x0D => output.extend_from_slice(b"\\r"),
            0x09 => output.extend_from_slice(b"\\t"),
            0x08 => output.extend_from_slice(b"\\b"),
            0x0C => output.extend_from_slice(b"\\f"),
            0x20..=0x7E => output.push(point as u8),
            point if point >= 0x10000 => {
                let value = point - 0x10000;
                let high = 0xD800 | (value >> 10);
                let low = 0xDC00 | (value & 0x3FF);
                output.extend_from_slice(format!("\\u{high:04x}\\u{low:04x}").as_bytes());
            }
            point => output.extend_from_slice(format!("\\u{point:04x}").as_bytes()),
        }
    }
    output.push(b'"');
}

fn write_value(output: &mut Vec<u8>, value: &Value, sort_keys: bool) {
    match value {
        Value::Null => output.extend_from_slice(b"null"),
        Value::Bool(true) => output.extend_from_slice(b"true"),
        Value::Bool(false) => output.extend_from_slice(b"false"),
        Value::Int(text) => output.extend_from_slice(text.as_bytes()),
        Value::Float(number) => output.extend_from_slice(json_float(*number).as_bytes()),
        Value::Str(bytes) => write_string(output, bytes),
        Value::Array(items) => {
            output.push(b'[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    output.push(b',');
                }
                write_value(output, item, sort_keys);
            }
            output.push(b']');
        }
        Value::Object(fields) => {
            output.push(b'{');
            let mut order: Vec<&(Vec<u8>, Value)> = fields.iter().collect();
            if sort_keys {
                order.sort_by(|a, b| a.0.cmp(&b.0));
            }
            for (index, (key, item)) in order.into_iter().enumerate() {
                if index > 0 {
                    output.push(b',');
                }
                write_string(output, key);
                output.push(b':');
                write_value(output, item, sort_keys);
            }
            output.push(b'}');
        }
    }
}

/// `json.dumps(value, sort_keys=True, separators=(",", ":"))`.
pub fn dumps_compact_sorted(value: &Value) -> Vec<u8> {
    let mut output = Vec::new();
    write_value(&mut output, value, true);
    output
}

/// Compact JSON in insertion order, for the answers to Python. `json.loads`
/// rebuilds the same dictionaries, in the same order.
pub fn dumps_ordered(value: &Value) -> Vec<u8> {
    let mut output = Vec::new();
    write_value(&mut output, value, false);
    output
}

/// The `packed.json` and `manifest.json` member bytes: sorted, compact, and
/// one newline.
pub fn member_json(value: &Value) -> Vec<u8> {
    let mut output = dumps_compact_sorted(value);
    output.push(b'\n');
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float_repr_matches_python() {
        let cases = [
            (1.0, "1.0"),
            (0.1, "0.1"),
            (1e16, "1e+16"),
            (1e15, "1000000000000000.0"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (-2.5e-7, "-2.5e-07"),
            (123456789.125, "123456789.125"),
            (1.5e300, "1.5e+300"),
            (5e-324, "5e-324"),
            (-0.0, "-0.0"),
            (12345678901234567.0, "1.2345678901234568e+16"),
        ];
        for (value, expected) in cases {
            assert_eq!(float_repr(value), expected, "{value}");
        }
    }

    #[test]
    fn round_trip_keeps_order_duplicates_and_surrogates() {
        let value = loads(br#"{"b":1,"a":[1.5,"\ud800x",NaN],"b":2}"#, Source::Bytes).unwrap();
        assert_eq!(
            String::from_utf8(dumps_ordered(&value)).unwrap(),
            r#"{"b":2,"a":[1.5,"\ud800x",NaN]}"#
        );
        assert_eq!(
            String::from_utf8(dumps_compact_sorted(&value)).unwrap(),
            r#"{"a":[1.5,"\ud800x",NaN],"b":2}"#
        );
    }

    #[test]
    fn rejects_what_python_rejects() {
        for text in [&b"01"[..], b"[1,]", b"{\"a\":1,}", b"\"\x01\"", b"", b"1.", b"-"] {
            assert!(loads(text, Source::Bytes).is_err(), "{:?}", text);
        }
        assert!(loads(b"\xef\xbb\xbf{}", Source::Bytes).is_ok());
        assert!(loads(b"\xef\xbb\xbf{}", Source::Utf8Text).is_err());
    }
}
