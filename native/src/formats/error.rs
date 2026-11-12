//! The errors of the file-format code, named by the Python exception that the
//! Python reference raises in the same case. `nkcolor.native_formats` raises
//! that exception with the same message.

use std::fmt;
use std::io;
use std::path::Path;

use super::pyjson::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Value,
    Key,
    Type,
    Runtime,
    NotImplemented,
    Attribute,
    Index,
    Recursion,
    Os,
    FileNotFound,
    FileExists,
    NotADirectory,
    IsADirectory,
    Permission,
    ZlibError,
    Overflow,
    /// `struct.error`, which tifffile lets through for a cut header.
    Struct,
    /// An error that Python raised before the call and keeps; `errno` is
    /// its index.
    Deferred,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Value => "ValueError",
            Kind::Key => "KeyError",
            Kind::Type => "TypeError",
            Kind::Runtime => "RuntimeError",
            Kind::NotImplemented => "NotImplementedError",
            Kind::Attribute => "AttributeError",
            Kind::Index => "IndexError",
            Kind::Recursion => "RecursionError",
            Kind::Os => "OSError",
            Kind::FileNotFound => "FileNotFoundError",
            Kind::FileExists => "FileExistsError",
            Kind::NotADirectory => "NotADirectoryError",
            Kind::IsADirectory => "IsADirectoryError",
            Kind::Permission => "PermissionError",
            Kind::ZlibError => "zlib.error",
            Kind::Overflow => "OverflowError",
            Kind::Struct => "struct.error",
            Kind::Deferred => "Deferred",
        }
    }
}

/// One error. `errno` and `filename` are set for operating-system errors so
/// that Python can raise the same `OSError` subclass with the same text.
#[derive(Clone, Debug)]
pub struct Error {
    pub kind: Kind,
    pub message: String,
    pub errno: Option<i32>,
    pub filename: Option<String>,
    /// For a KeyError: the missing key, as Python would hold it.
    pub key: Option<Value>,
    /// For FileExistsError raised with a path argument, as
    /// `FileExistsError(destination)`.
    pub path_argument: Option<String>,
}

pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    pub fn new(kind: Kind, message: impl Into<String>) -> Self {
        Error {
            kind,
            message: message.into(),
            errno: None,
            filename: None,
            key: None,
            path_argument: None,
        }
    }

    pub fn value(message: impl Into<String>) -> Self {
        Error::new(Kind::Value, message)
    }

    pub fn runtime(message: impl Into<String>) -> Self {
        Error::new(Kind::Runtime, message)
    }

    pub fn type_error(message: impl Into<String>) -> Self {
        Error::new(Kind::Type, message)
    }

    /// `KeyError(key)`.
    pub fn key(key: Value) -> Self {
        let mut error = Error::new(Kind::Key, key.py_repr());
        error.key = Some(key);
        error
    }


    /// `FileExistsError(path)`, raised with the path as its only argument.
    pub fn file_exists_path(path: &str) -> Self {
        let mut error = Error::new(Kind::FileExists, path.to_string());
        error.path_argument = Some(path.to_string());
        error
    }

    /// An operating-system error on `path`, as Python's `open` or `os.stat`
    /// raises it.
    pub fn io(error: &io::Error, path: &Path) -> Self {
        Error::io_name(error, &path.to_string_lossy())
    }

    pub fn io_name(error: &io::Error, path: &str) -> Self {
        let errno = error.raw_os_error();
        let kind = match error.kind() {
            io::ErrorKind::NotFound => Kind::FileNotFound,
            io::ErrorKind::AlreadyExists => Kind::FileExists,
            io::ErrorKind::PermissionDenied => Kind::Permission,
            io::ErrorKind::NotADirectory => Kind::NotADirectory,
            io::ErrorKind::IsADirectory => Kind::IsADirectory,
            _ => Kind::Os,
        };
        Error {
            kind,
            message: error.to_string(),
            errno,
            filename: Some(path.to_string()),
            key: None,
            path_argument: None,
        }
    }

    /// An I/O error with no path, such as a short read.
    pub fn io_plain(error: &io::Error) -> Self {
        Error {
            kind: Kind::Os,
            message: error.to_string(),
            errno: error.raw_os_error(),
            filename: None,
            key: None,
            path_argument: None,
        }
    }

    pub fn to_json(&self) -> Value {
        let mut fields = vec![
            ("kind", Value::from_str(self.kind.name())),
            ("message", Value::from_str(&self.message)),
        ];
        if let Some(errno) = self.errno {
            fields.push(("errno", Value::Int(errno.to_string())));
        }
        if let Some(filename) = &self.filename {
            fields.push(("filename", Value::from_str(filename)));
        }
        if let Some(key) = &self.key {
            fields.push(("key", key.clone()));
        }
        if let Some(path) = &self.path_argument {
            fields.push(("path_argument", Value::from_str(path)));
        }
        Value::object(fields)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.kind.name(), self.message)
    }
}
