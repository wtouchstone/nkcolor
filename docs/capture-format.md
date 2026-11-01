# Packed TIFF format

An nkcolor roll contains only nkcolor packed TIFF files at its top level.
Each completed scan produces one file. The application does not create or
accept matching sidecar folders in the roll.

```text
my-roll/
  frame-01.tiff
  frame-02.tiff
```

An `nkcolor-packed-tiff-v2` file has one visible image page. A scan that keeps
infrared has four interleaved 16-bit samples in RGBI order. TIFF marks the
fourth sample as unspecified, not as alpha. A scan cleaned during acquisition
has only the untouched three RGB samples because it does not retain infrared.
The image uses no compression.

Private TIFF tag 65000 contains a versioned ZIP data block. The block contains
`packed.json`, the Nikon manifest, meter images, scanner records, and optional
nkcolor edit files. It does not contain a duplicate full-size infrared TIFF.
The ZIP entries are stored without another compression pass.

`packed.json` stores a hash for the visible pixels and each packed file. The
reader checks these hashes before it accepts the image.

Use this command to validate a packed TIFF:

```text
nkcolor validate frame-01.tiff
```

The scanner uses temporary files while it collects one frame. nkcolor removes
those files after it verifies and publishes the packed TIFF.
Publication verifies the source evidence. It then checks the completed TIFF
structure before the atomic rename. A later explicit validation reads and
checks every stored byte and image pixel.

## Old roll conversion

Use the standalone `tools/pack_roll.py` script for the first roll format that has
matching `metadata/<name>/nikon-metadata` folders. The script verifies every
source image before it writes a new roll. It never changes the source roll. It
refuses to replace an existing output folder.

```text
py pack_roll.py C:\path\to\old-roll -o C:\path\to\packed-roll
```

Use `tools/convert_packed_ir_to_rgbi.py` for an earlier packed TIFF that keeps
infrared as a separate internal TIFF. The script also accepts a plain TIFF with
one RGB page and one infrared page.

```text
py convert_packed_ir_to_rgbi.py frame-01.tiff -o frame-01-rgbi.tiff
```

The capture-folder code remains an internal staging format for scanner work
and this one-time conversion tool. It is not an accepted project format.
