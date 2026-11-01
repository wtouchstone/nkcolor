# nkcolor rules

1. The pixels-only emulation takes only TIFF pixels as input. It must not use
   filenames, metadata, film-stock choices, or per-frame fitting.
2. Keep exact Nikon reconstruction under `nkcolor.nikon`.
3. Keep the earlier fitted approximation under `nkcolor.emulation`.
4. Do not import code from the emulation package into the exact Nikon package.
5. Nikon Scan is a calibration and validation tool only. Normal scans use the
   `nkscan` dependency.
6. A full Nikon capture must retain the full scan, meter images, exposure
   values, scanner command records, a versioned manifest, and file hashes.
7. Keep capture data outside Git. Keep its format documented and portable.
8. Keep user-visible TIFF files at the top level of a roll folder. Keep each
   TIFF's full Nikon evidence under
   `metadata/<TIFF name>/nikon-metadata`. Do not keep another full scan there.
   Do not depend on private TIFF fields for that evidence.
9. Use nkcolor packed TIFF files as the only normal input and capture output.
   Keep the folder format only as temporary scanner data and as input to the
   one-time roll conversion tool. This rule replaces Rule 8.
