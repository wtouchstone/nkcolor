# nkscan dependency

The sibling `nkscan/` repository owns scanner access. `nkcolor` calls its
command-line program during acquisition.

Build it locally:

```sh
cd ../nkscan
cargo build --release --features cli
```

Then give `nkcolor` the executable path:

```sh
nkcolor nikon acquire scans/session-001 \
  --nkscan ../nkscan/target/release/nkscan
```

The `nkscan` repository currently names the original project `upstream`. After
the fork exists, add its URL as `origin`:

```sh
git remote add origin https://github.com/OWNER/nkscan.git
git push -u origin main
```

CI for `nkcolor` can check out that pinned fork and build the command before
the acquisition tests. Do not point `nkcolor` at the unrelated PyPI release,
because the required meter-evidence changes currently exist only in this fork.
