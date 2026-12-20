//! TIFF structure, read as `tifffile` (2026.8.23) reads it and written as
//! `tifffile.imwrite` writes the packed TIFF.
//!
//! The reader keeps the `tifffile` rules that decide what the packed reader
//! sees: which tags survive (`TiffTag.fromfile` with validation), how many
//! pages the IFD chain holds (`TiffPages._seek`), the page attributes and
//! shape (`TiffPage.__init__`), and how `asarray(out="memmap")` reads the
//! pixels. The writer reproduces the layout of `tifffile.imwrite(path,
//! pixels, photometric="rgb", planarconfig="contig", compression=None,
//! metadata=None, extratags=[...])`: the IFD after the header, the tag values
//! in tag order on word boundaries, and the pixels on a 16-byte boundary.

use std::fs::File;

use super::error::{Error, Kind, Result};
use super::fileio::{read_at, read_vec};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ByteOrder {
    Little,
    Big,
}

#[derive(Clone, Copy, Debug)]
pub struct Format {
    pub order: ByteOrder,
    pub big: bool,
}

impl Format {
    fn offset_size(self) -> u64 {
        if self.big { 8 } else { 4 }
    }
    fn tag_size(self) -> u64 {
        if self.big { 20 } else { 12 }
    }
    fn tagno_size(self) -> u64 {
        if self.big { 8 } else { 2 }
    }
    fn u16(self, data: &[u8]) -> u16 {
        let bytes = [data[0], data[1]];
        match self.order {
            ByteOrder::Little => u16::from_le_bytes(bytes),
            ByteOrder::Big => u16::from_be_bytes(bytes),
        }
    }
    fn u32(self, data: &[u8]) -> u32 {
        let bytes = [data[0], data[1], data[2], data[3]];
        match self.order {
            ByteOrder::Little => u32::from_le_bytes(bytes),
            ByteOrder::Big => u32::from_be_bytes(bytes),
        }
    }
    fn u64(self, data: &[u8]) -> u64 {
        let bytes: [u8; 8] = data[..8].try_into().expect("8 bytes");
        match self.order {
            ByteOrder::Little => u64::from_le_bytes(bytes),
            ByteOrder::Big => u64::from_be_bytes(bytes),
        }
    }
    fn offset(self, data: &[u8]) -> u64 {
        if self.big { self.u64(data) } else { self.u32(data) as u64 }
    }
    fn tagno(self, data: &[u8]) -> u64 {
        if self.big { self.u64(data) } else { self.u16(data) as u64 }
    }
}

/// `TIFF.DATA_FORMATS`: the item size of each valid TIFF data type.
fn item_size(dtype: u16) -> Option<u64> {
    match dtype {
        1 | 2 | 6 | 7 => Some(1),
        3 | 8 => Some(2),
        4 | 9 | 11 | 13 => Some(4),
        5 | 10 | 12 | 16 | 17 | 18 => Some(8),
        _ => None,
    }
}

/// `TIFF.TAG_READERS`: tags whose value is always read from an offset.
fn has_reader(code: u16) -> bool {
    matches!(
        code,
        301 | 320
            | 33723
            | 33628
            | 33629
            | 33630
            | 33631
            | 34118
            | 34361
            | 34362
            | 34363
            | 34386
            | 34412
            | 34680
            | 34682
            | 37706
            | 37724
            | 33923
            | 43314
            | 40100
            | 50288
            | 50296
            | 50839
            | 65459
    )
}

#[derive(Clone, Debug)]
pub struct Tag {
    pub code: u16,
    pub dtype: u16,
    pub count: u64,
    /// File offset of the value (out of line) or of the value field.
    pub value_offset: u64,
    /// The raw value field of the IFD entry.
    field: Vec<u8>,
    inline: bool,
}

#[derive(Debug)]
pub struct Page {
    pub tags: Vec<Tag>,
}

pub struct Tiff<'a> {
    pub file: &'a File,
    pub size: u64,
    pub format: Format,
    /// The first page, when the IFD chain has one.
    pub page: Option<Page>,
    first_offset: u64,
}

fn tiff_error(message: impl Into<String>) -> Error {
    // tifffile.TiffFileError is a ValueError.
    Error::value(message)
}

/// Python's `repr` of bytes, for the `not a TIFF file: header=b'..'` message.
fn bytes_repr(data: &[u8]) -> String {
    let has_single = data.contains(&b'\'');
    let has_double = data.contains(&b'"');
    let quote = if has_single && !has_double { '"' } else { '\'' };
    let mut output = String::from("b");
    output.push(quote);
    for byte in data {
        match *byte {
            b'\\' => output.push_str("\\\\"),
            b'\n' => output.push_str("\\n"),
            b'\r' => output.push_str("\\r"),
            b'\t' => output.push_str("\\t"),
            byte if byte as char == quote => {
                output.push('\\');
                output.push(quote);
            }
            0x20..=0x7E => output.push(*byte as char),
            byte => output.push_str(&format!("\\x{byte:02x}")),
        }
    }
    output.push(quote);
    output
}

impl<'a> Tiff<'a> {
    /// `tifffile.TiffFile(path)`.
    pub fn open(file: &'a File) -> Result<Tiff<'a>> {
        let size = file.metadata().map_err(|error| Error::io_plain(&error))?.len();
        let header = read_vec(file, 0, 4).map_err(|error| Error::io_plain(&error))?;
        let order = match header.get(0..2) {
            Some(b"II") | Some(b"EP") => ByteOrder::Little,
            Some(b"MM") => ByteOrder::Big,
            _ => {
                return Err(tiff_error(format!(
                    "not a TIFF file: header={}",
                    bytes_repr(&header)
                )));
            }
        };
        if header.len() < 4 {
            return Err(Error::new(Kind::Struct, "unpack requires a buffer of 2 bytes"));
        }
        let mut format = Format { order, big: false };
        let version = format.u16(&header[2..4]);
        let mut position = 4u64;
        match version {
            43 => {
                let data = read_vec(file, 4, 4).map_err(|error| Error::io_plain(&error))?;
                if data.len() < 4 {
                    return Err(Error::new(Kind::Struct, "unpack requires a buffer of 4 bytes"));
                }
                let offset_size = format.u16(&data[0..2]);
                let zero = format.u16(&data[2..4]);
                if zero != 0 || offset_size != 8 {
                    return Err(tiff_error(format!(
                        "invalid BigTIFF offset size {:?}",
                        (offset_size, zero)
                    )));
                }
                format.big = true;
                position = 8;
            }
            42 | 0x4352 => {}
            0x4E31 if order == ByteOrder::Big => return Err(tiff_error("invalid NIFF file")),
            0x4E31 | 0x55 | 0x4F52 | 0x5352 => {}
            _ => return Err(tiff_error(format!("invalid TIFF version={version}"))),
        }
        let offset_bytes = read_vec(file, position, format.offset_size() as usize)
            .map_err(|error| Error::io_plain(&error))?;
        if (offset_bytes.len() as u64) < format.offset_size() {
            return Err(Error::new(
                Kind::Struct,
                format!("unpack requires a buffer of {} bytes", format.offset_size()),
            ));
        }
        let first_offset = format.offset(&offset_bytes);
        let mut tiff = Tiff {
            file,
            size,
            format,
            page: None,
            first_offset,
        };
        if first_offset != 0 && first_offset < size {
            tiff.page = Some(tiff.read_page(first_offset)?);
        }
        Ok(tiff)
    }

    fn read(&self, offset: u64, length: u64) -> Result<Vec<u8>> {
        read_vec(self.file, offset, length as usize).map_err(|error| Error::io_plain(&error))
    }

    /// `TiffPage.__init__`: the tags of one IFD.
    fn read_page(&self, offset: u64) -> Result<Page> {
        let format = self.format;
        let data = self.read(offset, format.tagno_size())?;
        if (data.len() as u64) < format.tagno_size() {
            return Err(tiff_error(format!("corrupted tag list @{offset}")));
        }
        let count = format.tagno(&data);
        if count > 4096 {
            return Err(tiff_error(format!("suspicious number of tags {count}")));
        }
        let tag_size = format.tag_size();
        let start = offset + format.tagno_size();
        let entries = self.read(start, tag_size * count)?;
        if entries.len() as u64 != tag_size * count {
            return Err(tiff_error("corrupted IFD structure"));
        }
        let mut tags = Vec::new();
        for index in 0..count as usize {
            let entry = &entries[index * tag_size as usize..(index + 1) * tag_size as usize];
            let entry_offset = start + index as u64 * tag_size;
            if let Some(tag) = self.parse_tag(entry, entry_offset) {
                tags.push(tag);
            }
        }
        Ok(Page { tags })
    }

    /// `TiffTag.fromfile(..., validate=True)`; None where it raises, which
    /// `TiffPage` logs and skips.
    fn parse_tag(&self, entry: &[u8], entry_offset: u64) -> Option<Tag> {
        let format = self.format;
        let code = format.u16(&entry[0..2]);
        let dtype = format.u16(&entry[2..4]);
        let (count, field) = if format.big {
            (format.u64(&entry[4..12]), entry[12..20].to_vec())
        } else {
            (format.u32(&entry[4..8]) as u64, entry[8..12].to_vec())
        };
        let size = item_size(dtype)?;
        let value_size = count as u128 * size as u128;
        let threshold = format.offset_size() as u128;
        let inline_offset = entry_offset + format.tag_size() - format.offset_size();
        if value_size > threshold || has_reader(code) {
            let value_offset = format.offset(&field);
            if value_offset < 8 || value_offset as u128 + value_size > self.size as u128 {
                return None;
            }
            Some(Tag {
                code,
                dtype,
                count,
                value_offset,
                field,
                inline: false,
            })
        } else {
            Some(Tag {
                code,
                dtype,
                count,
                value_offset: inline_offset,
                field,
                inline: true,
            })
        }
    }

    /// `len(TiffFile.pages)`: walk the IFD chain as `TiffPages._seek(-1)`.
    pub fn page_count(&self) -> Result<usize> {
        if self.page.is_none() {
            return Ok(0);
        }
        let format = self.format;
        let mut offsets: Vec<u64> = vec![self.first_offset];
        let mut offset = self.first_offset;
        loop {
            let data = self.read(offset, format.tagno_size())?;
            let mut failed = (data.len() as u64) < format.tagno_size();
            let count = if failed { 0 } else { format.tagno(&data) };
            if count > 4096 {
                failed = true;
            }
            if failed {
                offsets.pop();
                break;
            }
            let next = self.read(
                offset + format.tagno_size(),
                count * format.tag_size() + format.offset_size(),
            )?;
            if (next.len() as u64) < format.offset_size() {
                break;
            }
            offset = format.offset(&next[next.len() - format.offset_size() as usize..]);
            if offset == 0 || offset >= self.size {
                break;
            }
            offsets.push(offset);
            if offsets.len() == 100 {
                if let Some(index) = offsets[..99].iter().position(|known| *known == offset) {
                    offsets.truncate(index + 1);
                    break;
                }
            }
            if offsets.len() as u64 >= 1 << 32 {
                break;
            }
        }
        Ok(offsets.len())
    }
}

impl Page {
    /// `TiffTags.get(code)`: the first tag with this code.
    pub fn tag(&self, code: u16) -> Option<&Tag> {
        self.tags.iter().find(|tag| tag.code == code)
    }
}

impl Tiff<'_> {
    /// The tag's values as integers (TIFF integer and rational types give
    /// their raw parts; floats are truncated).
    pub fn values(&self, tag: &Tag) -> Result<Vec<i128>> {
        let format = self.format;
        let size = item_size(tag.dtype).unwrap_or(1);
        let total = (tag.count * size) as usize;
        let data = if tag.inline {
            tag.field[..total.min(tag.field.len())].to_vec()
        } else {
            let data = self.read(tag.value_offset, total as u64)?;
            if data.len() != total {
                return Err(tiff_error(format!(
                    "<tifffile.TiffTag {} @{}> could not read all values",
                    tag.code, tag.value_offset
                )));
            }
            data
        };
        let mut values = Vec::new();
        match tag.dtype {
            1 | 2 | 7 => values.extend(data.iter().map(|byte| *byte as i128)),
            6 => values.extend(data.iter().map(|byte| *byte as i8 as i128)),
            3 => values.extend(data.chunks_exact(2).map(|item| format.u16(item) as i128)),
            8 => values.extend(data.chunks_exact(2).map(|item| format.u16(item) as i16 as i128)),
            4 | 13 => values.extend(data.chunks_exact(4).map(|item| format.u32(item) as i128)),
            9 => values.extend(data.chunks_exact(4).map(|item| format.u32(item) as i32 as i128)),
            5 => values.extend(data.chunks_exact(4).map(|item| format.u32(item) as i128)),
            10 => values.extend(data.chunks_exact(4).map(|item| format.u32(item) as i32 as i128)),
            11 => values.extend(
                data.chunks_exact(4)
                    .map(|item| f32::from_bits(format.u32(item)) as i128),
            ),
            12 => values.extend(
                data.chunks_exact(8)
                    .map(|item| f64::from_bits(format.u64(item)) as i128),
            ),
            16 | 18 => values.extend(data.chunks_exact(8).map(|item| format.u64(item) as i128)),
            17 => values.extend(data.chunks_exact(8).map(|item| format.u64(item) as i64 as i128)),
            _ => {}
        }
        Ok(values)
    }

    fn first_value(&self, page: &Page, code: u16) -> Result<Option<i128>> {
        match page.tag(code) {
            Some(tag) => Ok(self.values(tag)?.first().copied()),
            None => Ok(None),
        }
    }
}

/// `PHOTOMETRIC` members: other values stay plain integers, and
/// `photometric.name` then raises AttributeError.
fn photometric_known(value: i128) -> bool {
    matches!(
        value,
        0 | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 9 | 10 | 32803 | 32844 | 32845 | 34892 | 51177 | 52527
    )
}

/// The page attributes that the packed reader and the pixel reader use.
#[derive(Clone, Debug)]
pub struct PageInfo {
    pub width: u64,
    pub length: u64,
    pub depth: u64,
    pub samples: u64,
    /// `page.bitspersample`: one value, or None when the samples differ.
    pub bits: Option<i128>,
    pub sampleformat: i128,
    pub compression: i128,
    /// The photometric value when the tag is present.
    pub photometric: Option<i128>,
    pub planar: i128,
    pub predictor: i128,
    pub fillorder: i128,
    pub extrasamples: Vec<i128>,
    pub tiled: bool,
    pub rows_per_strip: u64,
    pub offsets: Vec<u64>,
    pub bytecounts: Vec<u64>,
}

impl PageInfo {
    /// `page.photometric.name == "RGB"`, with the AttributeError that a
    /// plain integer raises.
    pub fn photometric_is_rgb(&self) -> Result<bool> {
        match self.photometric {
            Some(value) if photometric_known(value) => Ok(value == 2),
            _ => Err(Error::new(
                Kind::Attribute,
                "'int' object has no attribute 'name'",
            )),
        }
    }

    /// `page.shape`.
    pub fn shape(&self) -> Vec<u64> {
        let rgb = self.photometric == Some(2) || self.samples > 1;
        if rgb {
            if self.planar == 1 {
                if self.depth == 1 {
                    vec![self.length, self.width, self.samples]
                } else {
                    vec![self.depth, self.length, self.width, self.samples]
                }
            } else if self.depth == 1 {
                vec![self.samples, self.length, self.width]
            } else {
                vec![self.samples, self.depth, self.length, self.width]
            }
        } else if self.depth == 1 {
            vec![self.length, self.width]
        } else {
            vec![self.depth, self.length, self.width]
        }
    }

    pub fn is_uint16(&self) -> bool {
        self.bits == Some(16) && self.sampleformat == 1
    }

    pub fn nbytes(&self) -> u128 {
        let item = match self.bits {
            Some(bits) if bits > 0 => (bits as u128).div_ceil(8),
            _ => 0,
        };
        self.shape().iter().map(|value| *value as u128).product::<u128>() * item
    }

    /// `page.is_contiguous`.
    pub fn is_contiguous(&self, tile_ok: bool) -> bool {
        if self.sampleformat == 5 || self.compression != 1 {
            return false;
        }
        if !matches!(self.bits, Some(8) | Some(16) | Some(32) | Some(64)) {
            return false;
        }
        if self.tiled && !tile_ok {
            return false;
        }
        if self.offsets.is_empty() {
            return false;
        }
        if self.offsets.len() == 1 {
            return true;
        }
        let total: u128 = self.bytecounts.iter().map(|value| *value as u128).sum();
        if total != self.nbytes() {
            return false;
        }
        (0..self.offsets.len() - 1).all(|index| {
            self.bytecounts[index] != 0
                && self.offsets[index] as u128 + self.bytecounts[index] as u128
                    == self.offsets[index + 1] as u128
        })
    }
}

impl Tiff<'_> {
    pub fn page_info(&self) -> Result<PageInfo> {
        let page = self.page.as_ref().expect("page");
        self.page_info_of(page)
    }

    /// True when the second page has the first page's shape and sample
    /// type, so that `tifffile` reads the two as one series.
    pub fn second_page_matches(&self, first: &PageInfo) -> Result<bool> {
        let format = self.format;
        let data = self.read(self.first_offset, format.tagno_size())?;
        if (data.len() as u64) < format.tagno_size() {
            return Ok(false);
        }
        let count = format.tagno(&data);
        let next = self.read(
            self.first_offset + format.tagno_size() + count * format.tag_size(),
            format.offset_size(),
        )?;
        if (next.len() as u64) < format.offset_size() {
            return Ok(false);
        }
        let offset = format.offset(&next);
        if offset == 0 || offset >= self.size {
            return Ok(false);
        }
        let page = match self.read_page(offset) {
            Ok(page) => page,
            Err(_) => return Ok(false),
        };
        let info = self.page_info_of(&page)?;
        Ok(info.shape() == first.shape()
            && info.bits == first.bits
            && info.sampleformat == first.sampleformat)
    }

    pub fn page_info_of(&self, page: &Page) -> Result<PageInfo> {
        let scalar = |code: u16, default: i128| -> Result<i128> {
            Ok(self.first_value(page, code)?.unwrap_or(default))
        };
        let width = scalar(256, 0)?.max(0) as u64;
        let length = scalar(257, 0)?.max(0) as u64;
        let depth = scalar(32997, 1)?.max(0) as u64;
        let samples = scalar(277, 1)?.max(0) as u64;
        let compression = scalar(259, 1)?;
        let planar = scalar(284, 1)?;
        let predictor = scalar(317, 1)?;
        let fillorder = scalar(266, 1)?;
        let photometric = self.first_value(page, 262)?;
        let bits = match page.tag(258) {
            None => Some(1),
            Some(tag) => {
                let values = self.values(tag)?;
                if tag.count == 1 {
                    values.first().copied()
                } else {
                    let used: Vec<i128> = values.iter().take(samples as usize).copied().collect();
                    match used.first() {
                        Some(first) if used.iter().all(|value| value == first) => Some(*first),
                        Some(_) => None,
                        None => Some(1),
                    }
                }
            }
        };
        let sampleformat = match page.tag(339) {
            None => 1,
            Some(tag) => self.values(tag)?.first().copied().unwrap_or(1),
        };
        let extrasamples = match page.tag(338) {
            None => Vec::new(),
            Some(tag) => self.values(tag)?,
        };
        let tiled = page.tag(322).is_some();
        let mut rows_per_strip = scalar(278, (1i128 << 32) - 1)?.max(0) as u64;
        if tiled {
            rows_per_strip = 0;
        } else if page.tag(257).is_some() {
            if page.tag(278).is_none_or(|tag| tag.count > 1) {
                rows_per_strip = length;
            }
            rows_per_strip = rows_per_strip.min(length);
        }
        let list = |codes: [u16; 3]| -> Result<Vec<u64>> {
            for code in codes {
                if let Some(tag) = page.tag(code) {
                    return Ok(self.values(tag)?.into_iter().map(|value| value.max(0) as u64).collect());
                }
            }
            Ok(Vec::new())
        };
        let mut offsets = list([324, 273, 513])?;
        let mut bytecounts = list([325, 279, 514])?;
        let mut info = PageInfo {
            width,
            length,
            depth,
            samples,
            bits,
            sampleformat,
            compression,
            photometric,
            planar,
            predictor,
            fillorder,
            extrasamples,
            tiled,
            rows_per_strip,
            offsets: Vec::new(),
            bytecounts: Vec::new(),
        };
        if bytecounts.is_empty() {
            let item = info.bits.map(|bits| (bits / 8).max(0) as u128).unwrap_or(0);
            let shape: u128 = info.shape().iter().map(|value| *value as u128).product();
            bytecounts = vec![(shape * item) as u64];
        }
        if length > 0 && rows_per_strip > 0 {
            let mut strips = length.div_ceil(rows_per_strip) * depth;
            if planar == 2 {
                strips *= samples;
            }
            bytecounts.truncate(strips as usize);
            offsets.truncate(strips as usize);
        }
        info.offsets = offsets;
        info.bytecounts = bytecounts;
        Ok(info)
    }
}

// ---------------------------------------------------------------- pixels

/// How `TiffPage.asarray(out="memmap")` reads the pixels.
pub struct PixelSource {
    /// `str(array.dtype)`: `uint16`, or `>u2` for a mapped big-endian file.
    pub dtype: String,
    pub shape: Vec<u64>,
    pub kind: PixelKind,
}

pub enum PixelKind {
    /// One contiguous run of file bytes, used as stored.
    Mapped { offset: u64, length: u64 },
    /// One contiguous run, converted to little-endian 16-bit samples.
    Contiguous { offset: u64, length: u64, swap: bool },
    /// Separately stored strips, decoded in order.
    Strips,
}

impl Tiff<'_> {
    pub fn pixel_source(&self, info: &PageInfo) -> Result<PixelSource> {
        // `TIFF.SAMPLE_DTYPES` for 16-bit samples.
        let (native, mapped) = match (info.sampleformat, info.bits) {
            (1, Some(16)) => ("uint16", ">u2"),
            (2, Some(16)) => ("int16", ">i2"),
            (3, Some(16)) => ("float16", ">f2"),
            _ => {
                return Err(Error::value(
                    "the packed TIFF pixels are not 16-bit samples",
                ));
            }
        };
        let shape = info.shape();
        let length = info.nbytes() as u64;
        let swap = self.format.order == ByteOrder::Big;
        if info.is_contiguous(false) {
            let offset = info.offsets[0];
            let final_form = info.fillorder == 1 && info.predictor == 1;
            if final_form && offset % 2 == 0 {
                return Ok(PixelSource {
                    dtype: if swap { mapped.to_string() } else { native.to_string() },
                    shape,
                    kind: PixelKind::Mapped { offset, length },
                });
            }
            if final_form {
                return Ok(PixelSource {
                    dtype: native.to_string(),
                    shape,
                    kind: PixelKind::Contiguous { offset, length, swap },
                });
            }
        }
        if info.tiled {
            return Err(Error::value("tiled TIFF pixels are not supported"));
        }
        if info.fillorder != 1 {
            return Err(Error::value("TIFF fill order 2 is not supported"));
        }
        if !matches!(info.compression, 1 | 5 | 8 | 32946) {
            return Err(Error::value(format!(
                "TIFF compression {} is not supported",
                info.compression
            )));
        }
        if !matches!(info.predictor, 1 | 2) {
            return Err(Error::value(format!(
                "TIFF predictor {} is not supported",
                info.predictor
            )));
        }
        Ok(PixelSource {
            dtype: native.to_string(),
            shape,
            kind: PixelKind::Strips,
        })
    }

    /// Stream the pixel bytes, in array order, to `sink` in bounded blocks.
    pub fn stream_pixels(
        &self,
        info: &PageInfo,
        source: &PixelSource,
        sink: &mut dyn FnMut(&[u8]) -> Result<()>,
    ) -> Result<()> {
        match source.kind {
            PixelKind::Mapped { offset, length } => {
                if offset as u128 + length as u128 > self.size as u128 {
                    return Err(Error::value("mmap length is greater than file size"));
                }
                self.stream_run(offset, length, false, sink)
            }
            PixelKind::Contiguous { offset, length, swap } => {
                if offset as u128 + length as u128 > self.size as u128 {
                    return Err(Error::value(format!(
                        "failed to read {length} bytes, got {}",
                        self.size.saturating_sub(offset)
                    )));
                }
                self.stream_run(offset, length, swap, sink)
            }
            PixelKind::Strips => self.stream_strips(info, sink),
        }
    }

    fn stream_run(
        &self,
        offset: u64,
        length: u64,
        swap: bool,
        sink: &mut dyn FnMut(&[u8]) -> Result<()>,
    ) -> Result<()> {
        let block = super::fileio::READ_BLOCK as u64;
        let mut buffer = vec![0u8; block.min(length.max(1)) as usize];
        let mut done = 0u64;
        while done < length {
            let count = (length - done).min(block) as usize;
            let read = read_at(self.file, offset + done, &mut buffer[..count])
                .map_err(|error| Error::io_plain(&error))?;
            if read != count {
                return Err(Error::value("mmap length is greater than file size"));
            }
            if swap {
                for pair in buffer[..count].chunks_exact_mut(2) {
                    pair.swap(0, 1);
                }
            }
            sink(&buffer[..count])?;
            done += count as u64;
        }
        Ok(())
    }

    fn stream_strips(&self, info: &PageInfo, sink: &mut dyn FnMut(&[u8]) -> Result<()>) -> Result<()> {
        let total = self.strip_count(info);
        if (info.offsets.len() as u64) < total || (info.bytecounts.len() as u64) < total {
            return Err(Error::value("the TIFF has too few strips for its image"));
        }
        for index in 0..total as usize {
            let data = self.decode_strip(info, index)?;
            sink(&data)?;
        }
        Ok(())
    }

    fn strip_count(&self, info: &PageInfo) -> u64 {
        let rows = info.rows_per_strip.max(1);
        let planes = if info.planar == 2 { info.samples } else { 1 };
        info.length.div_ceil(rows) * info.depth * planes
    }

    /// One strip, decoded to little-endian samples, with exactly its rows.
    pub fn decode_strip(&self, info: &PageInfo, index: usize) -> Result<Vec<u8>> {
        if index >= info.offsets.len() || index >= info.bytecounts.len() {
            return Err(Error::value("the TIFF has too few strips for its image"));
        }
        let samples_per_row = if info.planar == 1 {
            info.width * info.samples
        } else {
            info.width
        };
        let row_bytes = samples_per_row * 2;
        let rows = info.rows_per_strip.max(1);
        let strips_in_image = info.length.div_ceil(rows).max(1);
        let start_row = (index as u64 % strips_in_image) * rows;
        let strip_rows = rows.min(info.length.saturating_sub(start_row));
        let expected = (strip_rows * row_bytes) as usize;
        let raw = self.read(info.offsets[index], info.bytecounts[index])?;
        let mut data = match info.compression {
            1 => raw,
            5 => lzw_decode(&raw, expected)?,
            8 | 32946 => zlib_decode(&raw, expected)?,
            other => {
                return Err(Error::value(format!("TIFF compression {other} is not supported")));
            }
        };
        data.resize(expected, 0);
        if self.format.order == ByteOrder::Big {
            for pair in data.chunks_exact_mut(2) {
                pair.swap(0, 1);
            }
        }
        if info.predictor == 2 {
            let stride = if info.planar == 1 { info.samples as usize } else { 1 };
            for row in data.chunks_exact_mut(row_bytes.max(1) as usize) {
                for index in stride..row.len() / 2 {
                    let before = 2 * (index - stride);
                    let previous = u16::from_le_bytes([row[before], row[before + 1]]);
                    let current = u16::from_le_bytes([row[2 * index], row[2 * index + 1]]);
                    let value = current.wrapping_add(previous).to_le_bytes();
                    row[2 * index] = value[0];
                    row[2 * index + 1] = value[1];
                }
            }
        } else if info.predictor != 1 {
            return Err(Error::value(format!("TIFF predictor {} is not supported", info.predictor)));
        }
        Ok(data)
    }
}

/// TIFF LZW (MSB first, with the early code-width change).
fn lzw_decode(data: &[u8], expected: usize) -> Result<Vec<u8>> {
    let mut output = Vec::with_capacity(expected);
    let mut table: Vec<(u16, u8, u16)> = Vec::with_capacity(4096);
    let reset = |table: &mut Vec<(u16, u8, u16)>| {
        table.clear();
        for value in 0..256u16 {
            table.push((u16::MAX, value as u8, 1));
        }
        table.push((u16::MAX, 0, 0));
        table.push((u16::MAX, 0, 0));
    };
    reset(&mut table);
    let mut bit_position = 0usize;
    let mut width = 9usize;
    let mut previous: Option<u16> = None;
    let mut scratch = Vec::new();
    let emit = |table: &Vec<(u16, u8, u16)>, code: u16, scratch: &mut Vec<u8>| -> u8 {
        scratch.clear();
        let mut current = code;
        loop {
            let (prefix, byte, _) = table[current as usize];
            scratch.push(byte);
            if prefix == u16::MAX {
                break;
            }
            current = prefix;
        }
        scratch.reverse();
        scratch[0]
    };
    while bit_position + width <= data.len() * 8 {
        let mut code = 0usize;
        for bit in 0..width {
            let position = bit_position + bit;
            code = (code << 1) | ((data[position / 8] >> (7 - position % 8)) & 1) as usize;
        }
        bit_position += width;
        if code == 256 {
            reset(&mut table);
            width = 9;
            previous = None;
            continue;
        }
        if code == 257 {
            break;
        }
        match previous {
            None => {
                if code >= table.len() {
                    return Err(Error::runtime("imcd_lzw_decode returned IMCD_LZW_INVALID"));
                }
                emit(&table, code as u16, &mut scratch);
                output.extend_from_slice(&scratch);
            }
            Some(last) => {
                if code < table.len() {
                    let first = emit(&table, code as u16, &mut scratch);
                    output.extend_from_slice(&scratch);
                    if table.len() < 4096 {
                        table.push((last, first, 0));
                    }
                } else if code == table.len() {
                    let first = emit(&table, last, &mut scratch);
                    scratch.push(first);
                    output.extend_from_slice(&scratch);
                    if table.len() < 4096 {
                        table.push((last, first, 0));
                    }
                } else {
                    return Err(Error::runtime("imcd_lzw_decode returned IMCD_LZW_INVALID"));
                }
            }
        }
        previous = Some(code as u16);
        let size = table.len() + 1;
        width = if size >= 2048 {
            12
        } else if size >= 1024 {
            11
        } else if size >= 512 {
            10
        } else {
            9
        };
        if output.len() >= expected {
            break;
        }
    }
    Ok(output)
}

fn zlib_decode(data: &[u8], expected: usize) -> Result<Vec<u8>> {
    miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(data, expected.max(1) * 2)
        // The shipped tifffile decodes with imagecodecs, whose ZlibError is
        // a RuntimeError.
        .map_err(|_| Error::runtime("zlib_decode returned Z_DATA_ERROR"))
}

// ---------------------------------------------------------------- writing

/// The tags of one `tifffile.imwrite` call for the packed TIFF.
pub struct WriteLayout {
    pub header: Vec<u8>,
    /// File offset of the pixels.
    pub data_offset: u64,
}

enum TagValue<'a> {
    Shorts(Vec<u16>),
    Long(u32),
    Rational(u32, u32),
    Ascii(&'a [u8]),
    Bytes(&'a [u8]),
    /// StripOffsets and StripByteCounts: LONG in classic TIFF, LONG8 in
    /// BigTIFF.
    Offset(u64),
}

/// `tifffile.rational(float)` (2026.8.23): the exact fraction of the float,
/// `limit_denominator(min(4294967295, int(4294967295 / abs(f))))`.
pub fn rational(value: f64) -> Result<(u32, u32)> {
    if value.is_nan() {
        return Err(Error::value("cannot convert NaN to integer ratio"));
    }
    if value.is_infinite() {
        return Err(Error::new(Kind::Overflow, "cannot convert Infinity to integer ratio"));
    }
    if value == 0.0 {
        return Ok((0, 1));
    }
    let bits = value.abs().to_bits();
    let exponent = ((bits >> 52) & 0x7FF) as i32;
    let fraction = bits & ((1u64 << 52) - 1);
    let (mantissa, exponent) = if exponent == 0 {
        (fraction, -1074)
    } else {
        (fraction | (1u64 << 52), exponent - 1075)
    };
    let shift = mantissa.trailing_zeros() as i32;
    let mantissa = mantissa >> shift;
    let exponent = exponent + shift;
    let too_large = || Error::new(Kind::Overflow, "the resolution is out of range");
    let (numerator, denominator): (u128, u128) = if exponent >= 0 {
        if exponent > 70 {
            return Err(too_large());
        }
        ((mantissa as u128) << exponent, 1)
    } else {
        if -exponent > 120 {
            return Err(too_large());
        }
        (mantissa as u128, 1u128 << (-exponent))
    };
    const LIMIT: u128 = 4_294_967_295;
    // int(4294967295 / abs(f)), exact.
    let quotient = (LIMIT.checked_mul(denominator).ok_or_else(too_large)?) / numerator;
    let max_denominator = quotient.min(LIMIT);
    if max_denominator < 1 {
        return Err(Error::value("max_denominator should be at least 1"));
    }
    let (p, q) = if denominator <= max_denominator {
        (numerator, denominator)
    } else {
        let (mut p0, mut q0, mut p1, mut q1) = (0u128, 1u128, 1u128, 0u128);
        let (mut n, mut d) = (numerator, denominator);
        loop {
            let a = n / d;
            let q2 = q0 + a * q1;
            if q2 > max_denominator {
                break;
            }
            let next_p = p0 + a * p1;
            p0 = p1;
            q0 = q1;
            p1 = next_p;
            q1 = q2;
            let rest = n - a * d;
            n = d;
            d = rest;
        }
        let k = (max_denominator - q0) / q1;
        if 2 * d * (q0 + k * q1) <= denominator {
            (p1, q1)
        } else {
            (p0 + k * p1, q0 + k * q1)
        }
    };
    if p > LIMIT || q > LIMIT {
        return Err(Error::value("required argument is not within the 32-bit range"));
    }
    Ok((p as u32, q as u32))
}

/// Build the header, IFD and tag values of a packed TIFF and the offset of
/// its pixels. `samples` is 3 (RGB) or 4 (RGBI). `resolution` is the dots
/// per inch, or None for tifffile's default of 1/1 with no unit.
pub fn layout(
    height: u64,
    width: u64,
    samples: u64,
    resolution: Option<(u32, u32)>,
    payload: &[u8],
    big: bool,
) -> Result<WriteLayout> {
    let nbytes = height * width * samples * 2;
    if !big && (height > u32::MAX as u64 || width > u32::MAX as u64 || nbytes > u32::MAX as u64) {
        return Err(Error::value("the image is too large for a classic TIFF"));
    }
    let software: &[u8] = b"tifffile.py\0";
    let (x_resolution, unit) = match resolution {
        Some(value) => (value, 2u16),
        None => ((1, 1), 1u16),
    };
    let mut tags: Vec<(u16, u16, TagValue)> = vec![
        (256, 4, TagValue::Long(width as u32)),
        (257, 4, TagValue::Long(height as u32)),
        (258, 3, TagValue::Shorts(vec![16; samples as usize])),
        (259, 3, TagValue::Shorts(vec![1])),
        (262, 3, TagValue::Shorts(vec![2])),
        (273, if big { 16 } else { 4 }, TagValue::Offset(0)),
        (277, 3, TagValue::Shorts(vec![samples as u16])),
        (278, 4, TagValue::Long(height as u32)),
        (279, if big { 16 } else { 4 }, TagValue::Offset(nbytes)),
        (282, 5, TagValue::Rational(x_resolution.0, x_resolution.1)),
        (283, 5, TagValue::Rational(x_resolution.0, x_resolution.1)),
        (284, 3, TagValue::Shorts(vec![1])),
        (296, 3, TagValue::Shorts(vec![unit])),
        (305, 2, TagValue::Ascii(software)),
    ];
    if samples == 4 {
        tags.push((338, 3, TagValue::Shorts(vec![0])));
    }
    tags.push((65000, 1, TagValue::Bytes(payload)));
    tags.sort_by_key(|tag| tag.0);

    let offset_size: usize = if big { 8 } else { 4 };
    let little_offset = |value: u64| -> Vec<u8> {
        if big {
            value.to_le_bytes().to_vec()
        } else {
            (value as u32).to_le_bytes().to_vec()
        }
    };
    let ifd_position: u64 = if big { 16 } else { 8 };
    let mut ifd: Vec<u8> = Vec::new();
    if big {
        ifd.extend_from_slice(&(tags.len() as u64).to_le_bytes());
    } else {
        ifd.extend_from_slice(&(tags.len() as u16).to_le_bytes());
    }
    let tag_size = if big { 20 } else { 12 };
    let tag_start = ifd.len();
    let mut values: Vec<(usize, Vec<u8>)> = Vec::new();
    let mut strip_offset_field: Option<(usize, usize)> = None;
    for (index, (code, dtype, value)) in tags.iter().enumerate() {
        let (count, bytes): (u64, Vec<u8>) = match value {
            TagValue::Shorts(items) => (
                items.len() as u64,
                items.iter().flat_map(|item| item.to_le_bytes()).collect(),
            ),
            TagValue::Long(item) => (1, item.to_le_bytes().to_vec()),
            TagValue::Rational(numerator, denominator) => {
                let mut bytes = numerator.to_le_bytes().to_vec();
                bytes.extend_from_slice(&denominator.to_le_bytes());
                (1, bytes)
            }
            TagValue::Ascii(text) | TagValue::Bytes(text) => (text.len() as u64, text.to_vec()),
            TagValue::Offset(item) => (1, little_offset(*item)),
        };
        ifd.extend_from_slice(&code.to_le_bytes());
        ifd.extend_from_slice(&dtype.to_le_bytes());
        ifd.extend_from_slice(&little_offset(count));
        let field_position = tag_start + index * tag_size + 4 + offset_size;
        if bytes.len() <= offset_size {
            let mut field = bytes.clone();
            field.resize(offset_size, 0);
            ifd.extend_from_slice(&field);
            if *code == 273 {
                strip_offset_field = Some((field_position, 0));
            }
        } else {
            ifd.extend_from_slice(&vec![0u8; offset_size]);
            values.push((field_position, bytes));
            if *code == 273 {
                strip_offset_field = Some((field_position, 1));
            }
        }
    }
    ifd.extend_from_slice(&vec![0u8; offset_size]);
    for (field_position, bytes) in values {
        let mut position = ifd.len();
        if position % 2 == 1 {
            ifd.push(0);
            position += 1;
        }
        let pointer = little_offset(ifd_position + position as u64);
        ifd[field_position..field_position + offset_size].copy_from_slice(&pointer);
        ifd.extend_from_slice(&bytes);
    }
    if ifd.len() % 2 == 1 {
        ifd.push(0);
    }
    let end = ifd_position + ifd.len() as u64;
    let data_offset = end + (16 - end % 16) % 16;
    if !big && data_offset + nbytes > u32::MAX as u64 {
        return Err(Error::value("the image is too large for a classic TIFF"));
    }
    if let Some((field_position, inline)) = strip_offset_field {
        if inline == 0 {
            ifd[field_position..field_position + offset_size]
                .copy_from_slice(&little_offset(data_offset));
        } else {
            unreachable!("one strip offset is always inline");
        }
    }
    let mut header = Vec::with_capacity(data_offset as usize);
    if big {
        header.extend_from_slice(b"II\x2b\x00\x08\x00\x00\x00");
        header.extend_from_slice(&16u64.to_le_bytes());
    } else {
        header.extend_from_slice(b"II\x2a\x00");
        header.extend_from_slice(&8u32.to_le_bytes());
    }
    header.extend_from_slice(&ifd);
    header.resize(data_offset as usize, 0);
    Ok(WriteLayout {
        header,
        data_offset,
    })
}

pub struct TrailingLayout {
    pub header: Vec<u8>,
    pub trailer: Vec<u8>,
}

/// Build a streaming-friendly TIFF layout where raw pixel bytes start at
/// `data_offset` (16 bytes) and the IFD + tag payloads sit right after the
/// pixels (`ifd_position = data_offset + nbytes`, word-aligned). This lets a
/// scanner stream pixels straight to disk during the pass and finalize the
/// TIFF in < 3 ms with zero file copy, even if the pass finishes short.
pub fn trailing_layout(
    height: u64,
    width: u64,
    samples: u64,
    resolution: Option<(u32, u32)>,
    payload: &[u8],
    data_offset: u64,
    big: bool,
) -> Result<TrailingLayout> {
    let nbytes = height * width * samples * 2;
    let ifd_position = data_offset + nbytes + ((data_offset + nbytes) & 1);
    if !big && (height > u32::MAX as u64 || width > u32::MAX as u64 || ifd_position > u32::MAX as u64) {
        return Err(Error::value("the image is too large for a classic TIFF"));
    }
    let software: &[u8] = b"tifffile.py\0";
    let (x_resolution, unit) = match resolution {
        Some(value) => (value, 2u16),
        None => ((1, 1), 1u16),
    };
    let mut tags: Vec<(u16, u16, TagValue)> = vec![
        (256, 4, TagValue::Long(width as u32)),
        (257, 4, TagValue::Long(height as u32)),
        (258, 3, TagValue::Shorts(vec![16; samples as usize])),
        (259, 3, TagValue::Shorts(vec![1])),
        (262, 3, TagValue::Shorts(vec![2])),
        (273, if big { 16 } else { 4 }, TagValue::Offset(data_offset)),
        (277, 3, TagValue::Shorts(vec![samples as u16])),
        (278, 4, TagValue::Long(height as u32)),
        (279, if big { 16 } else { 4 }, TagValue::Offset(nbytes)),
        (282, 5, TagValue::Rational(x_resolution.0, x_resolution.1)),
        (283, 5, TagValue::Rational(x_resolution.0, x_resolution.1)),
        (284, 3, TagValue::Shorts(vec![1])),
        (296, 3, TagValue::Shorts(vec![unit])),
        (305, 2, TagValue::Ascii(software)),
    ];
    if samples == 4 {
        tags.push((338, 3, TagValue::Shorts(vec![0])));
    }
    if !payload.is_empty() {
        tags.push((65000, 1, TagValue::Bytes(payload)));
    }
    tags.sort_by_key(|tag| tag.0);

    let offset_size: usize = if big { 8 } else { 4 };
    let little_offset = |value: u64| -> Vec<u8> {
        if big {
            value.to_le_bytes().to_vec()
        } else {
            (value as u32).to_le_bytes().to_vec()
        }
    };
    let mut ifd: Vec<u8> = Vec::new();
    if big {
        ifd.extend_from_slice(&(tags.len() as u64).to_le_bytes());
    } else {
        ifd.extend_from_slice(&(tags.len() as u16).to_le_bytes());
    }
    let tag_size = if big { 20 } else { 12 };
    let tag_start = ifd.len();
    let mut values: Vec<(usize, Vec<u8>)> = Vec::new();
    for (index, (code, dtype, value)) in tags.iter().enumerate() {
        let (count, bytes): (u64, Vec<u8>) = match value {
            TagValue::Shorts(items) => (
                items.len() as u64,
                items.iter().flat_map(|item| item.to_le_bytes()).collect(),
            ),
            TagValue::Long(item) => (1, item.to_le_bytes().to_vec()),
            TagValue::Rational(numerator, denominator) => {
                let mut bytes = numerator.to_le_bytes().to_vec();
                bytes.extend_from_slice(&denominator.to_le_bytes());
                (1, bytes)
            }
            TagValue::Ascii(text) | TagValue::Bytes(text) => (text.len() as u64, text.to_vec()),
            TagValue::Offset(item) => (1, little_offset(*item)),
        };
        ifd.extend_from_slice(&code.to_le_bytes());
        ifd.extend_from_slice(&dtype.to_le_bytes());
        ifd.extend_from_slice(&little_offset(count));
        let field_position = tag_start + index * tag_size + 4 + offset_size;
        if bytes.len() <= offset_size {
            let mut field = bytes.clone();
            field.resize(offset_size, 0);
            ifd.extend_from_slice(&field);
        } else {
            ifd.extend_from_slice(&vec![0u8; offset_size]);
            values.push((field_position, bytes));
        }
    }
    ifd.extend_from_slice(&vec![0u8; offset_size]);
    for (field_position, bytes) in values {
        let mut position = ifd.len();
        if position % 2 == 1 {
            ifd.push(0);
            position += 1;
        }
        let pointer = little_offset(ifd_position + position as u64);
        ifd[field_position..field_position + offset_size].copy_from_slice(&pointer);
        ifd.extend_from_slice(&bytes);
    }
    if ifd.len() % 2 == 1 {
        ifd.push(0);
    }
    if !big && ifd_position + ifd.len() as u64 > u32::MAX as u64 {
        return Err(Error::value("the image is too large for a classic TIFF"));
    }

    let mut header = Vec::with_capacity(data_offset as usize);
    if big {
        header.extend_from_slice(b"II\x2b\x00\x08\x00\x00\x00");
        header.extend_from_slice(&ifd_position.to_le_bytes());
    } else {
        header.extend_from_slice(b"II\x2a\x00");
        header.extend_from_slice(&(ifd_position as u32).to_le_bytes());
    }
    header.resize(data_offset as usize, 0);

    let mut trailer = Vec::with_capacity(ifd.len() + 1);
    if ((data_offset + nbytes) & 1) == 1 {
        trailer.push(0);
    }
    trailer.extend_from_slice(&ifd);
    Ok(TrailingLayout { header, trailer })
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rational_matches_tifffile() {
        assert_eq!(rational(4000.0).unwrap(), (4000, 1));
        assert_eq!(rational(2.5).unwrap(), (5, 2));
        assert_eq!(rational(0.0).unwrap(), (0, 1));
        assert_eq!(rational(0.1).unwrap(), (1, 10));
        assert_eq!(rational(333.3333).unwrap(), (3333333, 10000));
    }
}
