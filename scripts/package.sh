#!/usr/bin/env bash
# Package docs2md for release: the binary together with the PDFium shared
# library it needs, as one archive per OS + architecture.
#
#   dist/docs2md-<version>-<os>-<arch>/
#     docs2md[.exe]                  # the converter (weights embedded by default)
#     libpdfium.so|.dylib|pdfium.dll # PDF parsing/rendering, found next to the binary
#     docs2md.toml                   # optional; documents the knobs that matter
#     README.md                      # how to place/point at the library
#     models/indra/                  # only with --thin (weights outside the binary)
#   dist/docs2md-<version>-<os>-<arch>.tar.gz   (or .zip on Windows)
#
# Platforms (the slugs `cargo xtask fetch-pdfium` uses, and the names
# `firecrawl_pdfium` searches for): linux-x64, linux-arm64, mac-x64,
# mac-arm64, win-x64, win-arm64. Build each on its own host, or pass
# `--platform` + `--target` for a cross toolchain.
#
# Usage:
#   scripts/package.sh                       # host platform, embedded weights
#   scripts/package.sh --thin                # weights in models/ instead (~16 MB binary)
#   scripts/package.sh --platform linux-arm64 --target aarch64-unknown-linux-gnu
#   scripts/package.sh --skip-verify --no-build --platform linux-x64 --target x86_64-unknown-linux-gnu
#
# Why PDFium ships beside the binary instead of inside it: pdfium-binaries
# ships no static library and `firecrawl_pdfium` is dlopen-only, so the shared
# object cannot be linked into the executable. Shipping it in the same
# directory (and archive) is the merge point: the loader finds it next to the
# executable with no environment variable.
set -euo pipefail
cd "$(dirname "$0")/.."

VER=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)
MODE=embedded
SKIP_VERIFY=0
NO_BUILD=0
PLATFORM=""
TARGET=""

while [ $# -gt 0 ]; do
  case "$1" in
    --thin) MODE=thin ;;
    --embedded) MODE=embedded ;;
    --skip-verify) SKIP_VERIFY=1 ;;
    --no-build) NO_BUILD=1 ;;
    --platform) PLATFORM="${2:?--platform needs a slug}"; shift ;;
    --target) TARGET="${2:?--target needs a triple}"; shift ;;
    -h|--help) sed -n '2,30p' "$0"; exit 0 ;;
    *) echo "error: unknown option $1" >&2; exit 2 ;;
  esac
  shift
done

# --- platform slug / library name (mirrors firecrawl_pdfium::platform_slug) ---
if [ -n "$PLATFORM" ]; then
  SLUG="$PLATFORM"
else
  case "$(uname -s)" in
    Linux)  OS=linux ;;
    Darwin) OS=mac ;;
    MINGW*|MSYS*|CYGWIN*) OS=win ;;
    *) echo "error: unsupported OS $(uname -s) (pass --platform)" >&2; exit 1 ;;
  esac
  case "$(uname -m)" in
    x86_64|amd64) ARCH=x64 ;;
    aarch64|arm64) ARCH=arm64 ;;
    *) echo "error: unsupported arch $(uname -m) (pass --platform)" >&2; exit 1 ;;
  esac
  SLUG="${OS}-${ARCH}"
fi
case "$SLUG" in
  linux-*) OS=linux ;;
  mac-*)   OS=mac ;;
  win-*)   OS=win ;;
  *) echo "error: bad platform slug '$SLUG' (want <os>-<arch>)" >&2; exit 2 ;;
esac
ARCH="${SLUG#*-}"
case "$OS" in
  linux) LIB=libpdfium.so;    EXE="";     ARCHIVE=tar.gz ;;
  mac)   LIB=libpdfium.dylib; EXE="";     ARCHIVE=tar.gz ;;
  win)   LIB=pdfium.dll;      EXE=".exe"; ARCHIVE=zip ;;
esac

NAME="docs2md-${VER}-${SLUG}"
DIST="dist/${NAME}"
PDFIUM="${PDFIUM_LIB_PATH:-target/pdfium/${SLUG}/lib/${LIB}}"
if [ ! -f "$PDFIUM" ]; then
  # Windows layouts put the DLL under bin/.
  ALT="target/pdfium/${SLUG}/bin/${LIB}"
  [ -f "$ALT" ] && PDFIUM="$ALT"
fi
if [ ! -f "$PDFIUM" ]; then
  echo "error: $LIB not found at $PDFIUM" >&2
  echo "       run 'cargo xtask fetch-pdfium --platform $SLUG', or set PDFIUM_LIB_PATH" >&2
  exit 1
fi

CARGO=(cargo build --release)
BINDIR="target/release"
if [ -n "$TARGET" ]; then
  CARGO+=(--target "$TARGET")
  BINDIR="target/${TARGET}/release"
fi
if [ "$MODE" = thin ]; then
  CARGO+=(--no-default-features --features indra)
fi

if [ "$NO_BUILD" = 0 ]; then
  echo "[1/5] building ${MODE} binary for ${SLUG}${TARGET:+ (target $TARGET)}"
  "${CARGO[@]}"
else
  echo "[1/5] --no-build: using ${BINDIR}/docs2md${EXE}"
  test -f "${BINDIR}/docs2md${EXE}"
fi

echo "[2/5] assembling $DIST"
rm -rf "$DIST"
mkdir -p "$DIST"
cp "${BINDIR}/docs2md${EXE}" "$DIST/docs2md${EXE}"
chmod 755 "$DIST/docs2md${EXE}"
cp "$PDFIUM" "$DIST/$LIB"
chmod 644 "$DIST/$LIB"
if [ "$MODE" = thin ]; then
  mkdir -p "$DIST/models/indra"
  cp assets/models/indra/* "$DIST/models/indra/"
  chmod 644 "$DIST/models/indra/"*
  rm -f "$DIST/models/indra/SOURCE.md"
fi

cat > "$DIST/docs2md.toml" <<'EOF'
# Shipped with the release; every key is optional and every key here is a
# default restated, so deleting this file changes nothing except the VLM
# endpoint. docs/config.md has the full list.
[l1]
# Embedded build: weights are in the binary, leave empty.
# indra_model_dir = "models/indra"     # --thin builds uncomment this
[l2]
# Point this at a running docs2md-l2d (llama-server wrapper) to let image
# tables / handwriting / degraded scans be read by a VLM.
# base_url = "http://127.0.0.1:8080"
[route]
# Page workers. Default 8; memory scales with it (~1.1 GB per worker on OCR
# pages), so lower it on a small machine.
# parallel_threads = 4
EOF

cat > "$DIST/README.md" <<EOF
# docs2md ${VER} — ${SLUG}

Two files do the work; keep them together:

    ./docs2md${EXE}       the converter
    ./${LIB}              PDFium (PDF parsing + rendering)

\`docs2md\` looks for \`${LIB}\` in this order:

1. \`\$PDFIUM_LIB_PATH\` (an explicit file or a directory), if set
2. **the directory of the executable** ← this package's layout, nothing to configure
3. \`./target/pdfium/${SLUG}/{lib,bin}\` (the development layout, CWD-relative)
4. the system loader (e.g. \`/usr/lib\`, \`/usr/local/lib\`, \`\$PATH\` on Windows)

So: leave \`${LIB}\` next to \`docs2md${EXE}\` and nothing else is needed. If you move
the binary somewhere else, move the library with it (or export
\`PDFIUM_LIB_PATH=/path/to/${LIB}\`).

## Run

    ./docs2md${EXE} report.pdf > report.md      # Markdown on stdout, logs on stderr
    ./docs2md${EXE} contract.docx -o contract.md
    ./docs2md${EXE} scan.pdf --vlm-url http://127.0.0.1:8080

No configuration file is required. \`docs2md.toml\` in this directory is read
automatically (or pass \`--config <path>\`, or \`\$DOCS2MD_CONFIG\`); it only
restates defaults and shows where the VLM endpoint goes.

## Notes

* PDF, Word (doc/docx), PowerPoint (ppt/pptx), Excel (xls/xlsx/xlsb),
  OpenDocument (odt/odp/ods), RTF, EPUB and CSV are all accepted; the type is
  read from the file content, not the extension.
* Without \`[l2] base_url\`, image-only tables / handwriting / degraded scans
  keep the local best-effort reading and carry a note; nothing is uploaded.
* Offline: this package reaches the network only if you point it at a VLM.
EOF

chmod 644 "$DIST/docs2md.toml" "$DIST/README.md"

if [ "$SKIP_VERIFY" = 0 ]; then
  echo "[3/5] verifying the package runs standalone (no env vars, no repo paths)"
  TMP=$(mktemp -d)
  tar -C dist -cf - "$NAME" | tar -C "$TMP" -xf -
  ( cd "$TMP/$NAME" && env -u PDFIUM_LIB_PATH "./docs2md${EXE}" --version ) \
    && echo "      ok: binary starts from the package dir and finds ${LIB}"
  ( cd "$TMP/$NAME" && env -u PDFIUM_LIB_PATH "./docs2md${EXE}" --help >/dev/null ) \
    && echo "      ok: --help"
  rm -rf "$TMP"
else
  echo "[3/5] verification skipped"
fi

# The thin build replaced target/release/docs2md; restore the default one so a
# later `target/release/docs2md` behaves as documented (weights compiled in).
if [ "$MODE" = thin ] && [ -z "$TARGET" ]; then
  echo "[4/5] restoring the default (embedded-models) release binary"
  cargo build --release >/dev/null
else
  echo "[4/5] no restore needed"
fi
if [ "$ARCHIVE" = zip ]; then
  ( cd dist && rm -f "${NAME}.zip" && (command -v zip >/dev/null 2>&1 && zip -qr "${NAME}.zip" "$NAME" || { command -v 7z >/dev/null 2>&1 && 7z a -tzip "${NAME}.zip" "$NAME" >/dev/null || tar -a -c -f "${NAME}.zip" "$NAME"; }) )
else
  tar -C dist -czf "dist/${NAME}.tar.gz" "$NAME"
fi
du -sh "$DIST" "dist/${NAME}.${ARCHIVE}"
echo "done: dist/${NAME}.${ARCHIVE}"
