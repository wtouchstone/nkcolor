//! A small safe layer over the C zlib 1.3.1 that `libz-sys` builds.
//!
//! The server's PNG files came from zlib: OpenCV bundles zlib 1.3.1, and
//! Python's `zlib` module links zlib. The same C library gives the same
//! deflate bytes, so this module links it instead of a Rust deflate.

use std::ffi::c_void;

use libz_sys as z;

unsafe extern "C" {
    fn calloc(count: usize, size: usize) -> *mut c_void;
    fn free(pointer: *mut c_void);
}

unsafe extern "C" fn zalloc(_opaque: z::voidpf, items: z::uInt, size: z::uInt) -> z::voidpf {
    unsafe { calloc(items as usize, size as usize) }
}

unsafe extern "C" fn zfree(_opaque: z::voidpf, address: z::voidpf) {
    unsafe { free(address) }
}

pub const Z_NO_FLUSH: i32 = z::Z_NO_FLUSH;
pub const Z_FINISH: i32 = z::Z_FINISH;
pub const Z_OK: i32 = z::Z_OK;
pub const Z_STREAM_END: i32 = z::Z_STREAM_END;
pub const Z_DEFAULT_STRATEGY: i32 = z::Z_DEFAULT_STRATEGY;

/// One deflate stream (`deflateInit2` to `deflateEnd`).
pub struct Deflate {
    stream: Box<z::z_stream>,
}

impl Deflate {
    pub fn new(level: i32, window_bits: i32, mem_level: i32, strategy: i32) -> Result<Deflate, String> {
        let mut stream = Box::new(z::z_stream {
            next_in: std::ptr::null_mut(),
            avail_in: 0,
            total_in: 0,
            next_out: std::ptr::null_mut(),
            avail_out: 0,
            total_out: 0,
            msg: std::ptr::null_mut(),
            state: std::ptr::null_mut(),
            zalloc,
            zfree,
            opaque: std::ptr::null_mut(),
            data_type: 0,
            adler: 0,
            reserved: 0,
        });
        let status = unsafe {
            z::deflateInit2_(
                &mut *stream,
                level,
                z::Z_DEFLATED,
                window_bits,
                mem_level,
                strategy,
                z::zlibVersion(),
                std::mem::size_of::<z::z_stream>() as i32,
            )
        };
        if status != Z_OK {
            return Err(format!("zlib could not start a deflate stream (status {status})."));
        }
        Ok(Deflate { stream })
    }

    /// Call `deflate` once. `input` and `output` give `next_in`/`avail_in`
    /// and `next_out`/`avail_out`; the counts of unused bytes come back.
    pub fn step(&mut self, input: &[u8], output: &mut [u8], flush: i32) -> (i32, usize, usize) {
        self.stream.next_in = input.as_ptr() as *mut u8;
        self.stream.avail_in = input.len() as z::uInt;
        self.stream.next_out = output.as_mut_ptr();
        self.stream.avail_out = output.len() as z::uInt;
        let status = unsafe { z::deflate(&mut *self.stream, flush) };
        (status, self.stream.avail_in as usize, self.stream.avail_out as usize)
    }

    pub fn bound(&mut self, length: usize) -> usize {
        unsafe { z::deflateBound(&mut *self.stream, length as z::uLong) as usize }
    }
}

impl Drop for Deflate {
    fn drop(&mut self) {
        unsafe {
            z::deflateEnd(&mut *self.stream);
        }
    }
}

/// `zlib.compress(data, level)`: a zlib stream with a 32 KiB window and
/// memory level 8, made in one `deflate(Z_FINISH)` call.
pub fn compress(data: &[u8], level: i32) -> Result<Vec<u8>, String> {
    let mut stream = Deflate::new(level, 15, 8, Z_DEFAULT_STRATEGY)?;
    let mut output = vec![0u8; stream.bound(data.len()) + 64];
    let mut consumed = 0usize;
    let mut written = 0usize;
    loop {
        let (status, left_in, left_out) =
            stream.step(&data[consumed..], &mut output[written..], Z_FINISH);
        consumed = data.len() - left_in;
        written = output.len() - left_out;
        if status == Z_STREAM_END {
            break;
        }
        if status != Z_OK {
            return Err(format!("zlib failed with status {status}."));
        }
        if left_out == 0 {
            output.resize(output.len() * 2, 0);
        }
    }
    output.truncate(written);
    Ok(output)
}

/// CRC-32 as PNG chunks use it.
pub fn crc32(seed: u32, data: &[u8]) -> u32 {
    let mut crc = seed as z::uLong;
    for chunk in data.chunks(1 << 30) {
        crc = unsafe { z::crc32(crc, chunk.as_ptr(), chunk.len() as z::uInt) };
    }
    crc as u32
}
