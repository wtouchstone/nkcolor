//! WebP files as `imagecodecs.webp_encode` 2026.8.16 writes them, with the
//! same libwebp 1.6.0 (`third_party/libwebp`, compiled by `build.rs`).
//!
//! The settings are those of imagecodecs: `WebPConfigPreset(DEFAULT,
//! quality)`, the method (effort), no threads, `lossless` and `exact` for a
//! lossless file, ARGB pictures only for a lossless file, and
//! `WebPPictureImportRGB`.

use std::ffi::{c_int, c_void};

/// `WEBP_ENCODER_ABI_VERSION` of libwebp 1.6.0.
const ENCODER_ABI_VERSION: c_int = 0x0210;
const PRESET_DEFAULT: c_int = 0;

/// `struct WebPConfig` (src/webp/encode.h).
#[repr(C)]
struct WebPConfig {
    lossless: c_int,
    quality: f32,
    method: c_int,
    image_hint: c_int,
    target_size: c_int,
    target_psnr: f32,
    segments: c_int,
    sns_strength: c_int,
    filter_strength: c_int,
    filter_sharpness: c_int,
    filter_type: c_int,
    autofilter: c_int,
    alpha_compression: c_int,
    alpha_filtering: c_int,
    alpha_quality: c_int,
    pass: c_int,
    show_compressed: c_int,
    preprocessing: c_int,
    partitions: c_int,
    partition_limit: c_int,
    emulate_jpeg_size: c_int,
    thread_level: c_int,
    low_memory: c_int,
    near_lossless: c_int,
    exact: c_int,
    use_delta_palette: c_int,
    use_sharp_yuv: c_int,
    qmin: c_int,
    qmax: c_int,
}

/// `struct WebPMemoryWriter`.
#[repr(C)]
struct WebPMemoryWriter {
    mem: *mut u8,
    size: usize,
    max_size: usize,
    pad: [u32; 1],
}

type WriterFunction = unsafe extern "C" fn(*const u8, usize, *const WebPPicture) -> c_int;

/// `struct WebPPicture`.
#[repr(C)]
struct WebPPicture {
    use_argb: c_int,
    colorspace: c_int,
    width: c_int,
    height: c_int,
    y: *mut u8,
    u: *mut u8,
    v: *mut u8,
    y_stride: c_int,
    uv_stride: c_int,
    a: *mut u8,
    a_stride: c_int,
    pad1: [u32; 2],
    argb: *mut u32,
    argb_stride: c_int,
    pad2: [u32; 3],
    writer: Option<WriterFunction>,
    custom_ptr: *mut c_void,
    extra_info_type: c_int,
    extra_info: *mut u8,
    stats: *mut c_void,
    error_code: c_int,
    progress_hook: Option<unsafe extern "C" fn(c_int, *const WebPPicture) -> c_int>,
    user_data: *mut c_void,
    pad3: [u32; 3],
    pad4: *mut u8,
    pad5: *mut u8,
    pad6: [u32; 8],
    memory_: *mut c_void,
    memory_argb_: *mut c_void,
    pad7: [*mut c_void; 2],
}

unsafe extern "C" {
    fn WebPConfigInitInternal(config: *mut WebPConfig, preset: c_int, quality: f32, version: c_int) -> c_int;
    fn WebPPictureInitInternal(picture: *mut WebPPicture, version: c_int) -> c_int;
    fn WebPPictureImportRGB(picture: *mut WebPPicture, rgb: *const u8, stride: c_int) -> c_int;
    fn WebPEncode(config: *const WebPConfig, picture: *mut WebPPicture) -> c_int;
    fn WebPPictureFree(picture: *mut WebPPicture);
    fn WebPMemoryWriterInit(writer: *mut WebPMemoryWriter);
    fn WebPMemoryWriterClear(writer: *mut WebPMemoryWriter);
    fn WebPMemoryWrite(data: *const u8, size: usize, picture: *const WebPPicture) -> c_int;
}

/// Encode packed 8-bit RGB rows (`stride` bytes apart).
pub fn encode(
    data: &[u8],
    width: usize,
    height: usize,
    stride: usize,
    quality: f32,
    method: i32,
    lossless: bool,
) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 || width >= 16383 || height >= 16383 {
        return Err("A WebP picture must be 1 to 16,382 pixels on each side.".into());
    }
    if stride < width * 3 || data.len() < (height - 1) * stride + width * 3 {
        return Err("The WebP picture buffer is too small.".into());
    }
    unsafe {
        let mut config = std::mem::MaybeUninit::<WebPConfig>::zeroed();
        if WebPConfigInitInternal(config.as_mut_ptr(), PRESET_DEFAULT, quality, ENCODER_ABI_VERSION) == 0 {
            return Err("libwebp did not accept the WebP settings.".into());
        }
        let mut config = config.assume_init();
        config.thread_level = 0;
        config.method = method.clamp(0, 6);
        if lossless {
            config.lossless = 1;
            config.exact = 1;
        }
        let mut picture = std::mem::MaybeUninit::<WebPPicture>::zeroed();
        if WebPPictureInitInternal(picture.as_mut_ptr(), ENCODER_ABI_VERSION) == 0 {
            return Err("libwebp could not start a picture.".into());
        }
        let mut picture = picture.assume_init();
        let mut writer = std::mem::MaybeUninit::<WebPMemoryWriter>::zeroed();
        WebPMemoryWriterInit(writer.as_mut_ptr());
        let mut writer = writer.assume_init();
        picture.use_argb = lossless as c_int;
        picture.width = width as c_int;
        picture.height = height as c_int;
        picture.writer = Some(WebPMemoryWrite);
        picture.custom_ptr = &mut writer as *mut WebPMemoryWriter as *mut c_void;
        let result = if WebPPictureImportRGB(&mut picture, data.as_ptr(), stride as c_int) == 0 {
            Err("libwebp could not read the picture.".to_string())
        } else if WebPEncode(&config, &mut picture) == 0 {
            Err(format!("libwebp could not encode the picture (error {}).", picture.error_code))
        } else {
            Ok(std::slice::from_raw_parts(writer.mem, writer.size).to_vec())
        };
        WebPMemoryWriterClear(&mut writer);
        WebPPictureFree(&mut picture);
        result
    }
}
