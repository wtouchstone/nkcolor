//! The ZIP payload of a packed TIFF, read and written as CPython 3.13's
//! `zipfile` reads and writes it.
//!
//! The writer reproduces `ZipFile.writestr` with `ZIP_STORED` and a fixed
//! `ZipInfo` byte for byte. The reader follows `ZipFile._RealGetContents`,
//! `ZipFile.open` and `ZipExtFile.read`, so a damaged payload fails where the
//! reference fails, with the same class of error.

use std::fs::File;

use super::error::{Error, Kind, Result};
use super::fileio::read_at;
use super::pyjson::{push_code_point, str_repr};

const LOCAL_SIGNATURE: &[u8; 4] = b"PK\x03\x04";
const CENTRAL_SIGNATURE: &[u8; 4] = b"PK\x01\x02";
const END_SIGNATURE: &[u8; 4] = b"PK\x05\x06";
const END64_SIGNATURE: &[u8; 4] = b"PK\x06\x06";
const LOCATOR64_SIGNATURE: &[u8; 4] = b"PK\x06\x07";
const SIZE_END: u64 = 22;
const SIZE_END64: u64 = 56;
const SIZE_LOCATOR64: u64 = 20;
const SIZE_CENTRAL: usize = 46;
const SIZE_LOCAL: usize = 30;
const ZIP64_LIMIT: u64 = (1 << 31) - 1;
const FILECOUNT_LIMIT: usize = (1 << 16) - 1;
const MAX_COMMENT: u64 = (1 << 16) - 1;
const MAX_EXTRACT_VERSION: u8 = 63;
const DEFAULT_VERSION: u8 = 20;
const ZIP64_VERSION: u8 = 45;
const UTF_FILENAME: u16 = 0x800;
/// `ZipInfo.create_system`: 0 on Windows, 3 elsewhere.
const CREATE_SYSTEM: u8 = if cfg!(windows) { 0 } else { 3 };
/// The DOS date of (1980, 1, 1); the time is 00:00:00.
const DOS_DATE: u16 = 1 << 5 | 1;
/// `0o100644 << 16`.
const EXTERNAL_ATTR: u32 = 0o100644 << 16;

/// The error the packed reader raises for any `BadZipFile`, `LargeZipFile`
/// or `EOFError`.
pub const DAMAGED: &str = "the nkcolor packed data is damaged";

fn damaged() -> Error {
    Error::value(DAMAGED)
}

/// CP437 code points for bytes 0x80 to 0xFF.
const CP437_HIGH: [u16; 128] = [
    0x00C7, 0x00FC, 0x00E9, 0x00E2, 0x00E4, 0x00E0, 0x00E5, 0x00E7, 0x00EA, 0x00EB, 0x00E8, 0x00EF,
    0x00EE, 0x00EC, 0x00C4, 0x00C5, 0x00C9, 0x00E6, 0x00C6, 0x00F4, 0x00F6, 0x00F2, 0x00FB, 0x00F9,
    0x00FF, 0x00D6, 0x00DC, 0x00A2, 0x00A3, 0x00A5, 0x20A7, 0x0192, 0x00E1, 0x00ED, 0x00F3, 0x00FA,
    0x00F1, 0x00D1, 0x00AA, 0x00BA, 0x00BF, 0x2310, 0x00AC, 0x00BD, 0x00BC, 0x00A1, 0x00AB, 0x00BB,
    0x2591, 0x2592, 0x2593, 0x2502, 0x2524, 0x2561, 0x2562, 0x2556, 0x2555, 0x2563, 0x2551, 0x2557,
    0x255D, 0x255C, 0x255B, 0x2510, 0x2514, 0x2534, 0x252C, 0x251C, 0x2500, 0x253C, 0x255E, 0x255F,
    0x255A, 0x2554, 0x2569, 0x2566, 0x2560, 0x2550, 0x256C, 0x2567, 0x2568, 0x2564, 0x2565, 0x2559,
    0x2558, 0x2552, 0x2553, 0x256B, 0x256A, 0x2518, 0x250C, 0x2588, 0x2584, 0x258C, 0x2590, 0x2580,
    0x03B1, 0x00DF, 0x0393, 0x03C0, 0x03A3, 0x03C3, 0x00B5, 0x03C4, 0x03A6, 0x0398, 0x03A9, 0x03B4,
    0x221E, 0x03C6, 0x03B5, 0x2229, 0x2261, 0x00B1, 0x2265, 0x2264, 0x2320, 0x2321, 0x00F7, 0x2248,
    0x00B0, 0x2219, 0x00B7, 0x221A, 0x207F, 0x00B2, 0x25A0, 0x00A0,
];

fn decode_cp437(bytes: &[u8]) -> Vec<u8> {
    let mut output = Vec::with_capacity(bytes.len());
    for byte in bytes {
        let point = if *byte < 0x80 {
            *byte as u32
        } else {
            CP437_HIGH[(*byte - 0x80) as usize] as u32
        };
        push_code_point(&mut output, point);
    }
    output
}

/// Decode a stored name as `zipfile` does: UTF-8 with the flag, else CP437.
fn decode_name(bytes: &[u8], utf8: bool) -> Result<Vec<u8>> {
    if utf8 {
        match std::str::from_utf8(bytes) {
            Ok(text) => Ok(text.as_bytes().to_vec()),
            Err(error) => {
                let position = error.valid_up_to();
                Err(Error::value(format!(
                    "'utf-8' codec can't decode byte 0x{:02x} in position {position}: invalid start byte",
                    bytes.get(position).copied().unwrap_or(0)
                )))
            }
        }
    } else {
        Ok(decode_cp437(bytes))
    }
}

/// `zipfile._sanitize_filename`: cut at the first NUL; on Windows, turn
/// backslashes into slashes.
pub fn sanitize_filename(name: &[u8]) -> Vec<u8> {
    let cut = name.iter().position(|byte| *byte == 0).unwrap_or(name.len());
    let mut output = name[..cut].to_vec();
    if cfg!(windows) {
        for byte in output.iter_mut() {
            if *byte == b'\\' {
                *byte = b'/';
            }
        }
    }
    output
}

/// `ZipInfo.is_dir`.
pub fn is_dir(name: &[u8]) -> bool {
    name.ends_with(b"/") || (cfg!(windows) && name.ends_with(b"\\"))
}

fn u16_at(data: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([data[offset], data[offset + 1]])
}

fn u32_at(data: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(data[offset..offset + 4].try_into().expect("4 bytes"))
}

fn u64_at(data: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(data[offset..offset + 8].try_into().expect("8 bytes"))
}

/// One byte range of a file, read as `packed_reader._BoundedFile` reads it:
/// reads stop at the end of the range and at the end of the file.
pub struct Region<'a> {
    pub file: &'a File,
    pub offset: u64,
    pub size: u64,
}

impl Region<'_> {
    pub fn read(&self, position: u64, length: u64) -> Result<Vec<u8>> {
        if position >= self.size {
            return Ok(Vec::new());
        }
        let count = length.min(self.size - position) as usize;
        let mut buffer = vec![0u8; count];
        let read = read_at(self.file, self.offset + position, &mut buffer)
            .map_err(|error| Error::io_plain(&error))?;
        buffer.truncate(read);
        Ok(buffer)
    }

    /// Fill `buffer` from `position`; returns the count read.
    pub fn read_into(&self, position: u64, buffer: &mut [u8]) -> Result<usize> {
        if position >= self.size {
            return Ok(0);
        }
        let count = (buffer.len() as u64).min(self.size - position) as usize;
        read_at(self.file, self.offset + position, &mut buffer[..count])
            .map_err(|error| Error::io_plain(&error))
    }
}

/// One central directory entry.
#[derive(Clone, Debug)]
pub struct Entry {
    /// The decoded stored name (`ZipInfo.orig_filename`), WTF-8.
    pub orig_filename: Vec<u8>,
    /// The sanitized name (`ZipInfo.filename`), WTF-8.
    pub filename: Vec<u8>,
    pub flag_bits: u16,
    pub compress_type: u16,
    pub crc: u32,
    pub compress_size: u64,
    pub file_size: u64,
    pub header_offset: u64,
    pub end_offset: u64,
}

pub struct Archive {
    pub entries: Vec<Entry>,
}

struct EndRecord {
    size: u64,
    offset: u64,
    location: u64,
}

fn end_record64(region: &Region, offset: u64, record: EndRecord) -> Result<EndRecord> {
    if offset < SIZE_LOCATOR64 {
        return Ok(record);
    }
    let offset = offset - SIZE_LOCATOR64;
    let data = region.read(offset, SIZE_LOCATOR64)?;
    if data.len() as u64 != SIZE_LOCATOR64 {
        // OSError("Unknown I/O error"), which the caller reports as not a
        // ZIP file.
        return Err(damaged());
    }
    if &data[0..4] != LOCATOR64_SIGNATURE {
        return Ok(record);
    }
    let disk_number = u32_at(&data, 4);
    let relative_offset = u64_at(&data, 8);
    let disks = u32_at(&data, 16);
    if disk_number != 0 || disks > 1 {
        return Err(damaged());
    }
    if offset < SIZE_END64 {
        // `offset` would go negative; `reloff > offset` then holds.
        return Err(damaged());
    }
    let offset = offset - SIZE_END64;
    if relative_offset > offset {
        return Err(damaged());
    }
    let mut extra_size = offset - relative_offset;
    let mut data = region.read(relative_offset, SIZE_END64)?;
    if data.len() as u64 != SIZE_END64 {
        return Err(damaged());
    }
    if &data[0..4] != END64_SIGNATURE && relative_offset != offset {
        extra_size = 0;
        data = region.read(offset, SIZE_END64)?;
        if data.len() as u64 != SIZE_END64 {
            return Err(damaged());
        }
    }
    if &data[0..4] != END64_SIGNATURE {
        return Err(damaged());
    }
    let size = u64_at(&data, 4);
    let directory_size = u64_at(&data, 40);
    let directory_offset = u64_at(&data, 48);
    if directory_offset.checked_add(directory_size) != Some(relative_offset)
        || size.checked_add(12) != SIZE_END64.checked_add(extra_size)
    {
        return Err(damaged());
    }
    let _ = record;
    Ok(EndRecord {
        size: directory_size,
        offset: directory_offset,
        location: offset - extra_size,
    })
}

fn end_record(region: &Region) -> Result<Option<EndRecord>> {
    let file_size = region.size;
    if file_size < SIZE_END {
        // `fpin.seek(-22, 2)` on the bounded file raises this ValueError.
        return Err(Error::value("negative seek position"));
    }
    let data = region.read(file_size - SIZE_END, SIZE_END)?;
    if data.len() as u64 == SIZE_END && &data[0..4] == END_SIGNATURE && data[20..22] == [0, 0] {
        let record = EndRecord {
            size: u32_at(&data, 12) as u64,
            offset: u32_at(&data, 16) as u64,
            location: file_size - SIZE_END,
        };
        return end_record64(region, file_size - SIZE_END, record).map(Some);
    }
    let comment_start = file_size.saturating_sub(MAX_COMMENT + SIZE_END);
    let data = region.read(comment_start, MAX_COMMENT + SIZE_END)?;
    let Some(start) = data.windows(4).rposition(|window| window == END_SIGNATURE) else {
        return Ok(None);
    };
    let record = &data[start..(start + SIZE_END as usize).min(data.len())];
    if record.len() as u64 != SIZE_END {
        return Ok(None);
    }
    let found = EndRecord {
        size: u32_at(record, 12) as u64,
        offset: u32_at(record, 16) as u64,
        location: comment_start + start as u64,
    };
    end_record64(region, comment_start + start as u64, found).map(Some)
}

/// `ZipInfo._decodeExtra`.
fn decode_extra(entry: &mut Entry, extra: &[u8], filename_crc: u32) -> Result<()> {
    let mut extra = extra;
    while extra.len() >= 4 {
        let kind = u16_at(extra, 0);
        let length = u16_at(extra, 2) as usize;
        if length + 4 > extra.len() {
            return Err(damaged());
        }
        let data = &extra[4..length + 4];
        if kind == 0x0001 {
            let mut data = data;
            let mut take = || -> Result<u64> {
                if data.len() < 8 {
                    return Err(damaged());
                }
                let value = u64_at(data, 0);
                data = &data[8..];
                Ok(value)
            };
            if entry.file_size == 0xFFFF_FFFF_FFFF_FFFF || entry.file_size == 0xFFFF_FFFF {
                entry.file_size = take()?;
            }
            if entry.compress_size == 0xFFFF_FFFF {
                entry.compress_size = take()?;
            }
            if entry.header_offset == 0xFFFF_FFFF {
                entry.header_offset = take()?;
            }
        } else if kind == 0x7075 {
            if data.len() < 5 {
                return Err(damaged());
            }
            let version = data[0];
            let name_crc = u32_at(data, 1);
            if version == 1 && name_crc == filename_crc {
                let name = std::str::from_utf8(&data[5..]).map_err(|_| damaged())?;
                if !name.is_empty() {
                    entry.filename = sanitize_filename(name.as_bytes());
                }
            }
        }
        extra = &extra[length + 4..];
    }
    Ok(())
}

/// `ZipFile(fileobj, "r")`: read the central directory.
pub fn open(region: &Region) -> Result<Archive> {
    let Some(record) = end_record(region)? else {
        return Err(damaged());
    };
    let concat = record.location as i128 - record.size as i128 - record.offset as i128;
    let start_dir = record.offset as i128 + concat;
    if start_dir < 0 {
        return Err(damaged());
    }
    let start_dir = start_dir as u64;
    let directory = region.read(start_dir, record.size)?;
    let mut position = 0usize;
    let mut total = 0u64;
    let mut entries: Vec<Entry> = Vec::new();
    while total < record.size {
        if position + SIZE_CENTRAL > directory.len() {
            return Err(damaged());
        }
        let header = &directory[position..position + SIZE_CENTRAL];
        position += SIZE_CENTRAL;
        if &header[0..4] != CENTRAL_SIGNATURE {
            return Err(damaged());
        }
        let extract_version = header[6];
        let flag_bits = u16_at(header, 8);
        let compress_type = u16_at(header, 10);
        let crc = u32_at(header, 16);
        let compress_size = u32_at(header, 20) as u64;
        let file_size = u32_at(header, 24) as u64;
        let name_length = u16_at(header, 28) as usize;
        let extra_length = u16_at(header, 30) as usize;
        let comment_length = u16_at(header, 32) as usize;
        let header_offset = u32_at(header, 42) as u64;
        let take = |position: &mut usize, length: usize| -> Vec<u8> {
            let start = (*position).min(directory.len());
            let end = (start + length).min(directory.len());
            *position = end;
            directory[start..end].to_vec()
        };
        let raw_name = take(&mut position, name_length);
        let filename_crc = crc32(0, &raw_name);
        let name = decode_name(&raw_name, flag_bits & UTF_FILENAME != 0)?;
        let extra = take(&mut position, extra_length);
        let _comment = take(&mut position, comment_length);
        if extract_version > MAX_EXTRACT_VERSION {
            return Err(Error::new(
                Kind::NotImplemented,
                format!("zip file version {:.1}", extract_version as f64 / 10.0),
            ));
        }
        let mut entry = Entry {
            filename: sanitize_filename(&name),
            orig_filename: name,
            flag_bits,
            compress_type,
            crc,
            compress_size,
            file_size,
            header_offset,
            end_offset: 0,
        };
        decode_extra(&mut entry, &extra, filename_crc)?;
        entry.header_offset = (entry.header_offset as i128 + concat) as u64;
        entries.push(entry);
        total += (SIZE_CENTRAL + name_length + extra_length + comment_length) as u64;
    }
    let mut order: Vec<usize> = (0..entries.len()).collect();
    order.sort_by_key(|index| entries[*index].header_offset);
    let mut end_offset = start_dir;
    for index in order.into_iter().rev() {
        entries[index].end_offset = end_offset;
        end_offset = entries[index].header_offset;
    }
    Ok(Archive { entries })
}

impl Archive {
    /// `ZipFile.getinfo`: the last entry with this name.
    pub fn find(&self, filename: &[u8]) -> Option<&Entry> {
        self.entries.iter().rev().find(|entry| entry.filename == filename)
    }
}

/// Stream one member as `ZipFile.open(info).read` gives it, in blocks, to
/// `sink`. Checks the local header, the flags and the CRC as the reference
/// does.
pub fn read_entry(
    region: &Region,
    entry: &Entry,
    sink: &mut dyn FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    let header = region.read(entry.header_offset, SIZE_LOCAL as u64)?;
    if header.len() != SIZE_LOCAL {
        return Err(damaged());
    }
    if &header[0..4] != LOCAL_SIGNATURE {
        return Err(damaged());
    }
    let local_flags = u16_at(&header, 6);
    let name_length = u16_at(&header, 26) as u64;
    let extra_length = u16_at(&header, 28) as u64;
    let name_bytes = region.read(entry.header_offset + SIZE_LOCAL as u64, name_length)?;
    let mut position = entry.header_offset + SIZE_LOCAL as u64 + name_bytes.len() as u64;
    if extra_length > 0 {
        position += extra_length;
    }
    if entry.flag_bits & 0x20 != 0 {
        return Err(Error::new(Kind::NotImplemented, "compressed patched data (flag bit 5)"));
    }
    if entry.flag_bits & 0x40 != 0 {
        return Err(Error::new(Kind::NotImplemented, "strong encryption (flag bit 6)"));
    }
    let local_name = decode_name(&name_bytes, local_flags & UTF_FILENAME != 0)?;
    if local_name != entry.orig_filename {
        return Err(damaged());
    }
    if position.checked_add(entry.compress_size).is_none_or(|end| end > entry.end_offset)
        && entry.end_offset != entry.header_offset
    {
        return Err(damaged());
    }
    if entry.flag_bits & 0x1 != 0 {
        return Err(Error::runtime(format!(
            "File {} is encrypted, password required for extraction",
            str_repr(&entry.filename)
        )));
    }
    match entry.compress_type {
        0 => read_stored(region, entry, position, sink),
        8 => read_deflated(region, entry, position, sink),
        12 => Err(Error::new(Kind::NotImplemented, "compression type 12 (bzip2)")),
        14 => Err(Error::new(Kind::NotImplemented, "compression type 14 (lzma)")),
        _ => Err(Error::new(
            Kind::NotImplemented,
            "That compression method is not supported",
        )),
    }
}

fn read_stored(
    region: &Region,
    entry: &Entry,
    start: u64,
    sink: &mut dyn FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    let wanted = entry.file_size.min(entry.compress_size);
    // A member with stored bytes but no file bytes still reads one block.
    let needed = if entry.compress_size == 0 { 0 } else { wanted.max(1) };
    let mut crc = 0u32;
    let mut done = 0u64;
    let mut buffer = vec![0u8; super::fileio::READ_BLOCK.min(wanted.max(1) as usize)];
    while done < needed {
        let request = ((needed - done) as usize).min(buffer.len());
        let count = region.read_into(start + done, &mut buffer[..request])?;
        if count == 0 {
            return Err(damaged());
        }
        let useful = (count as u64).min(wanted.saturating_sub(done)) as usize;
        if useful > 0 {
            crc = crc32(crc, &buffer[..useful]);
            sink(&buffer[..useful])?;
        }
        done += count as u64;
    }
    if crc != entry.crc {
        return Err(damaged());
    }
    Ok(())
}

fn read_deflated(
    region: &Region,
    entry: &Entry,
    start: u64,
    sink: &mut dyn FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    use miniz_oxide::inflate::stream::{inflate, InflateState};
    use miniz_oxide::{DataFormat, MZError, MZFlush, MZStatus};
    let mut state = InflateState::new_boxed(DataFormat::Raw);
    let mut consumed = 0u64;
    let mut left = entry.file_size;
    let mut crc = 0u32;
    let mut input = Vec::new();
    let mut input_start = 0usize;
    let mut output = vec![0u8; 64 * 1024];
    loop {
        if input_start >= input.len() {
            if consumed >= entry.compress_size {
                break;
            }
            let request = (entry.compress_size - consumed).min(64 * 1024);
            input = region.read(start + consumed, request)?;
            input_start = 0;
            if input.is_empty() {
                return Err(damaged());
            }
            consumed += input.len() as u64;
        }
        let result = inflate(&mut state, &input[input_start..], &mut output, MZFlush::None);
        input_start += result.bytes_consumed;
        let produced = (result.bytes_written as u64).min(left) as usize;
        if produced > 0 {
            crc = crc32(crc, &output[..produced]);
            sink(&output[..produced])?;
            left -= produced as u64;
        }
        match result.status {
            Ok(MZStatus::StreamEnd) => break,
            Ok(_) => {}
            Err(MZError::Buf) => {}
            Err(_) => {
                return Err(Error::new(
                    Kind::ZlibError,
                    "Error -3 while decompressing data: invalid stored block lengths",
                ));
            }
        }
        if left == 0 {
            break;
        }
    }
    if crc != entry.crc {
        return Err(damaged());
    }
    Ok(())
}

// ---------------------------------------------------------------- CRC-32

static CRC_TABLE: std::sync::OnceLock<[[u32; 256]; 8]> = std::sync::OnceLock::new();

fn crc_table() -> &'static [[u32; 256]; 8] {
    CRC_TABLE.get_or_init(|| {
        let mut table = [[0u32; 256]; 8];
        for index in 0..256u32 {
            let mut value = index;
            for _ in 0..8 {
                value = if value & 1 != 0 { 0xEDB8_8320 ^ (value >> 1) } else { value >> 1 };
            }
            table[0][index as usize] = value;
        }
        for index in 0..256 {
            for slice in 1..8 {
                let previous = table[slice - 1][index];
                table[slice][index] = (previous >> 8) ^ table[0][(previous & 0xFF) as usize];
            }
        }
        table
    })
}

/// `zlib.crc32(data, value)`.
pub fn crc32(value: u32, data: &[u8]) -> u32 {
    let table = crc_table();
    let mut crc = !value;
    let mut chunks = data.chunks_exact(8);
    for chunk in &mut chunks {
        let low = crc ^ u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let high = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        crc = table[7][(low & 0xFF) as usize]
            ^ table[6][((low >> 8) & 0xFF) as usize]
            ^ table[5][((low >> 16) & 0xFF) as usize]
            ^ table[4][(low >> 24) as usize]
            ^ table[3][(high & 0xFF) as usize]
            ^ table[2][((high >> 8) & 0xFF) as usize]
            ^ table[1][((high >> 16) & 0xFF) as usize]
            ^ table[0][(high >> 24) as usize];
    }
    for byte in chunks.remainder() {
        crc = table[0][((crc ^ *byte as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

// ---------------------------------------------------------------- writing

/// `ZipInfo._encodeFilenameFlags` after `_open_to_write` set the UTF-8 flag:
/// ASCII names keep flag 0; others are UTF-8 with flag 0x800.
fn encode_name(name: &[u8]) -> Result<(Vec<u8>, u16)> {
    if name.is_ascii() {
        return Ok((name.to_vec(), 0));
    }
    match std::str::from_utf8(name) {
        Ok(text) => Ok((text.as_bytes().to_vec(), UTF_FILENAME)),
        Err(_) => Err(Error::value(
            "'utf-8' codec can't encode character: surrogates not allowed",
        )),
    }
}

/// `packed_tiff._zip_payload`: a stored archive of `entries` in name order,
/// as `ZipFile.writestr` writes it with `ZipInfo(name, (1980, 1, 1, 0, 0,
/// 0))` and mode 0644. `entries` must already be sorted by name.
pub fn write_payload(entries: &[(Vec<u8>, &[u8])]) -> Result<Vec<u8>> {
    struct Written {
        name: Vec<u8>,
        flags: u16,
        crc: u32,
        size: u64,
        header_offset: u64,
        version: u8,
    }
    let mut output = Vec::new();
    let mut written = Vec::with_capacity(entries.len());
    for (name, data) in entries {
        let filename = sanitize_filename(name);
        let (encoded, flags) = encode_name(&filename)?;
        let size = data.len() as u64;
        let zip64 = (size as f64) * 1.05 > ZIP64_LIMIT as f64;
        let version = if zip64 { ZIP64_VERSION } else { DEFAULT_VERSION };
        let crc = crc32(0, data);
        let header_offset = output.len() as u64;
        output.extend_from_slice(LOCAL_SIGNATURE);
        output.push(version);
        output.push(0);
        output.extend_from_slice(&flags.to_le_bytes());
        output.extend_from_slice(&0u16.to_le_bytes());
        output.extend_from_slice(&0u16.to_le_bytes());
        output.extend_from_slice(&DOS_DATE.to_le_bytes());
        output.extend_from_slice(&crc.to_le_bytes());
        if zip64 {
            output.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
            output.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        } else {
            output.extend_from_slice(&(size as u32).to_le_bytes());
            output.extend_from_slice(&(size as u32).to_le_bytes());
        }
        output.extend_from_slice(&(encoded.len() as u16).to_le_bytes());
        output.extend_from_slice(&(if zip64 { 20u16 } else { 0u16 }).to_le_bytes());
        output.extend_from_slice(&encoded);
        if zip64 {
            output.extend_from_slice(&1u16.to_le_bytes());
            output.extend_from_slice(&16u16.to_le_bytes());
            output.extend_from_slice(&size.to_le_bytes());
            output.extend_from_slice(&size.to_le_bytes());
        }
        output.extend_from_slice(data);
        written.push(Written {
            name: encoded,
            flags,
            crc,
            size,
            header_offset,
            version,
        });
    }
    let start_dir = output.len() as u64;
    for item in &written {
        let mut extra: Vec<u64> = Vec::new();
        let (file_size, compress_size) = if item.size > ZIP64_LIMIT {
            extra.push(item.size);
            extra.push(item.size);
            (0xFFFF_FFFFu32, 0xFFFF_FFFFu32)
        } else {
            (item.size as u32, item.size as u32)
        };
        let header_offset = if item.header_offset > ZIP64_LIMIT {
            extra.push(item.header_offset);
            0xFFFF_FFFFu32
        } else {
            item.header_offset as u32
        };
        let mut extra_data = Vec::new();
        let mut version = item.version;
        if !extra.is_empty() {
            extra_data.extend_from_slice(&1u16.to_le_bytes());
            extra_data.extend_from_slice(&((8 * extra.len()) as u16).to_le_bytes());
            for value in &extra {
                extra_data.extend_from_slice(&value.to_le_bytes());
            }
            version = version.max(ZIP64_VERSION);
        }
        output.extend_from_slice(CENTRAL_SIGNATURE);
        output.push(version);
        output.push(CREATE_SYSTEM);
        output.push(version);
        output.push(0);
        output.extend_from_slice(&item.flags.to_le_bytes());
        output.extend_from_slice(&0u16.to_le_bytes());
        output.extend_from_slice(&0u16.to_le_bytes());
        output.extend_from_slice(&DOS_DATE.to_le_bytes());
        output.extend_from_slice(&item.crc.to_le_bytes());
        output.extend_from_slice(&compress_size.to_le_bytes());
        output.extend_from_slice(&file_size.to_le_bytes());
        output.extend_from_slice(&(item.name.len() as u16).to_le_bytes());
        output.extend_from_slice(&(extra_data.len() as u16).to_le_bytes());
        output.extend_from_slice(&0u16.to_le_bytes());
        output.extend_from_slice(&0u16.to_le_bytes());
        output.extend_from_slice(&0u16.to_le_bytes());
        output.extend_from_slice(&EXTERNAL_ATTR.to_le_bytes());
        output.extend_from_slice(&header_offset.to_le_bytes());
        output.extend_from_slice(&item.name);
        output.extend_from_slice(&extra_data);
    }
    let end = output.len() as u64;
    let mut count = written.len();
    let mut directory_size = end - start_dir;
    let mut directory_offset = start_dir;
    if count > FILECOUNT_LIMIT || directory_offset > ZIP64_LIMIT || directory_size > ZIP64_LIMIT {
        output.extend_from_slice(END64_SIGNATURE);
        output.extend_from_slice(&(SIZE_END64 - 12).to_le_bytes());
        output.extend_from_slice(&45u16.to_le_bytes());
        output.extend_from_slice(&45u16.to_le_bytes());
        output.extend_from_slice(&0u32.to_le_bytes());
        output.extend_from_slice(&0u32.to_le_bytes());
        output.extend_from_slice(&(count as u64).to_le_bytes());
        output.extend_from_slice(&(count as u64).to_le_bytes());
        output.extend_from_slice(&directory_size.to_le_bytes());
        output.extend_from_slice(&directory_offset.to_le_bytes());
        output.extend_from_slice(LOCATOR64_SIGNATURE);
        output.extend_from_slice(&0u32.to_le_bytes());
        output.extend_from_slice(&end.to_le_bytes());
        output.extend_from_slice(&1u32.to_le_bytes());
        count = count.min(0xFFFF);
        directory_size = directory_size.min(0xFFFF_FFFF);
        directory_offset = directory_offset.min(0xFFFF_FFFF);
    }
    output.extend_from_slice(END_SIGNATURE);
    output.extend_from_slice(&0u16.to_le_bytes());
    output.extend_from_slice(&0u16.to_le_bytes());
    output.extend_from_slice(&(count as u16).to_le_bytes());
    output.extend_from_slice(&(count as u16).to_le_bytes());
    output.extend_from_slice(&(directory_size as u32).to_le_bytes());
    output.extend_from_slice(&(directory_offset as u32).to_le_bytes());
    output.extend_from_slice(&0u16.to_le_bytes());
    Ok(output)
}

/// The names that `zipfile` reads back from `write_payload` for these
/// entry names, before `_safe_name`: sanitized, without directories.
pub fn names_read_back(names: &[Vec<u8>]) -> Vec<Vec<u8>> {
    names
        .iter()
        .map(|name| sanitize_filename(name))
        .filter(|name| !is_dir(name))
        .collect()
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc_matches_zlib() {
        assert_eq!(crc32(0, b""), 0);
        assert_eq!(crc32(0, b"123456789"), 0xCBF4_3926);
        let data: Vec<u8> = (0..1000u32).map(|value| (value * 7 % 251) as u8).collect();
        let whole = crc32(0, &data);
        let split = crc32(crc32(0, &data[..333]), &data[333..]);
        assert_eq!(whole, split);
    }
}
