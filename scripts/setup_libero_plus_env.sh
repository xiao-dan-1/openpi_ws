#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash scripts/setup_libero_plus_env.sh [--keep-archives]

Create an isolated Python 3.8 runtime for LIBERO-Plus under tools/libero-plus-env,
download sylvestf/LIBERO-plus source + Sylvest/LIBERO-plus assets into tools/libero-plus,
and stage user-space ImageMagick libraries under tools/magick if needed.

All caches, downloads, and temporary files are stored under <workspace>/.cache/libero-plus
so nothing writes large files to / or ~/.cache.
EOF
}

KEEP_ARCHIVES=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --keep-archives)
            KEEP_ARCHIVES=1
            shift
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

WORKSPACE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OPENPI_DIR="$WORKSPACE_ROOT/openpi"
EXPECTED_OPENPI_COMMIT="215abfb217dbac7d5f1273282331b9b1866c0479"

LIBERO_PLUS_REPO_URL="https://github.com/sylvestf/LIBERO-plus"
LIBERO_PLUS_COMMIT="4976dc30028e805ff8094b55501d532c48fec182"
LIBERO_PLUS_TARBALL_URL="https://codeload.github.com/sylvestf/LIBERO-plus/tar.gz/${LIBERO_PLUS_COMMIT}"
ASSETS_ZIP_URL="${HF_ENDPOINT:-https://huggingface.co}/datasets/Sylvest/LIBERO-plus/resolve/main/assets.zip"
ASSETS_ZIP_EXPECTED_BYTES=6395849578
ASSETS_STRIP_PREFIX="inspire/hdd/project/embodied-multimodality/public/syfei/libero_new/release/dataset/LIBERO-plus-0/assets/"

CACHE_ROOT="$WORKSPACE_ROOT/.cache/libero-plus"
WORK_TMP="$CACHE_ROOT/tmp"
DOWNLOAD_DIR="$CACHE_ROOT/downloads"
LIBERO_PLUS_DIR="$WORKSPACE_ROOT/tools/libero-plus"
VENV_DIR="$WORKSPACE_ROOT/tools/libero-plus-env"
MAGICK_DIR="$WORKSPACE_ROOT/tools/magick"
ASSETS_SENTINEL="$LIBERO_PLUS_DIR/libero/libero/assets/.assets_extracted_ok"

mkdir -p "$WORK_TMP" "$DOWNLOAD_DIR" "$WORKSPACE_ROOT/.cache/uv" "$CACHE_ROOT/pip" "$CACHE_ROOT/xdg" "$CACHE_ROOT/hf" "$CACHE_ROOT/libero_config"
export TMPDIR="$WORK_TMP"
export TEMP="$WORK_TMP"
export TMP="$WORK_TMP"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$WORKSPACE_ROOT/.cache/uv}"
export PIP_CACHE_DIR="$CACHE_ROOT/pip"
export XDG_CACHE_HOME="$CACHE_ROOT/xdg"
export HF_HOME="$CACHE_ROOT/hf"
export LIBERO_CONFIG_PATH="$CACHE_ROOT/libero_config"

if [[ -d "$OPENPI_DIR/.git" ]] || [[ -f "$OPENPI_DIR/.git" ]]; then
    actual_commit="$(git -C "$OPENPI_DIR" rev-parse HEAD)"
    if [[ "$actual_commit" != "$EXPECTED_OPENPI_COMMIT" ]]; then
        echo "ERROR: openpi/ HEAD is $actual_commit, expected $EXPECTED_OPENPI_COMMIT" >&2
        exit 1
    fi
    if [[ -n "$(git -C "$OPENPI_DIR" status --short)" ]]; then
        echo "ERROR: openpi/ has uncommitted modifications; aborting to preserve zero pollution." >&2
        exit 1
    fi
fi

# Resolve uv in project convention order: tools/bin/uv -> PATH -> ~/.local/bin/uv -> bootstrap
uv_bin="$WORKSPACE_ROOT/tools/bin/uv"
if [[ ! -x "$uv_bin" ]]; then
    uv_bin="$(command -v uv || true)"
fi
if [[ -z "$uv_bin" && -x "$HOME/.local/bin/uv" ]]; then
    uv_bin="$HOME/.local/bin/uv"
fi
if [[ -z "$uv_bin" ]]; then
    command -v curl >/dev/null || { echo "curl is required to install uv." >&2; exit 1; }
    uv_installer="$WORK_TMP/uv-install.sh"
    uv_bin="$WORKSPACE_ROOT/tools/bin/uv"
    mkdir -p "$WORKSPACE_ROOT/tools/bin"
    echo "Installing uv into $WORKSPACE_ROOT/tools/bin ..."
    curl -fsSL --retry 3 --connect-timeout 10 --max-time 120 https://astral.sh/uv/install.sh -o "$uv_installer"
    UV_INSTALL_DIR="$WORKSPACE_ROOT/tools/bin" UV_NO_MODIFY_PATH=1 sh "$uv_installer"
    rm -f "$uv_installer"
fi

# 1. Fetch sylvestf/LIBERO-plus source
TASK_CLS_JSON="$LIBERO_PLUS_DIR/libero/libero/benchmark/task_classification.json"
if [[ ! -f "$TASK_CLS_JSON" ]]; then
    echo "[1/5] Downloading LIBERO-plus source ($LIBERO_PLUS_COMMIT)..."
    SRC_TAR="$DOWNLOAD_DIR/LIBERO-plus-${LIBERO_PLUS_COMMIT}.tar.gz"
    if [[ ! -s "$SRC_TAR" ]]; then
        curl -fL --retry 3 --retry-delay 2 -o "${SRC_TAR}.part" "$LIBERO_PLUS_TARBALL_URL"
        mv "${SRC_TAR}.part" "$SRC_TAR"
    fi
    rm -rf "$WORK_TMP/src_extract"
    mkdir -p "$WORK_TMP/src_extract"
    tar -xzf "$SRC_TAR" -C "$WORK_TMP/src_extract"
    rm -rf "$LIBERO_PLUS_DIR"
    mkdir -p "$(dirname "$LIBERO_PLUS_DIR")"
    mv "$WORK_TMP/src_extract/LIBERO-plus-${LIBERO_PLUS_COMMIT}" "$LIBERO_PLUS_DIR"
    rm -rf "$WORK_TMP/src_extract"
    if [[ "$KEEP_ARCHIVES" -eq 0 ]]; then
        rm -f "$SRC_TAR"
    fi
else
    echo "[1/5] LIBERO-plus source already present at $LIBERO_PLUS_DIR"
fi

# 2. Download and extract Sylvest/LIBERO-plus assets.zip stripping upstream prefix
if [[ ! -f "$ASSETS_SENTINEL" ]]; then
    echo "[2/5] Downloading and extracting LIBERO-plus assets (~6.0 GiB compressed)..."
    ASSETS_ZIP="$DOWNLOAD_DIR/assets.zip"
    python3 - "$ASSETS_ZIP_URL" "$ASSETS_ZIP" "$ASSETS_ZIP_EXPECTED_BYTES" <<'PY'
import concurrent.futures
import os
import sys
import time
import urllib.request
import zipfile

url, dst, expected_str = sys.argv[1], sys.argv[2], sys.argv[3]
expected = int(expected_str)

def is_valid_zip(path, expected_bytes):
    if not os.path.exists(path) or os.path.getsize(path) != expected_bytes:
        return False
    try:
        with zipfile.ZipFile(path, "r") as zf:
            return len(zf.infolist()) > 0
    except Exception:
        return False

if os.path.exists(dst):
    if is_valid_zip(dst, expected):
        print(f"Reusing cached {dst} ({expected} bytes)", flush=True)
        sys.exit(0)
    print(f"Removing incomplete/corrupt cached {dst}", flush=True)
    os.remove(dst)

req = urllib.request.Request(url, method="HEAD")
with urllib.request.urlopen(req, timeout=30) as resp:
    content_length = int(resp.headers.get("Content-Length", "0") or "0")
    accept_ranges = resp.headers.get("Accept-Ranges", "")
if content_length and content_length != expected:
    raise SystemExit(f"Unexpected assets.zip Content-Length={content_length}, expected {expected}")

total = expected
part_path = dst + ".part"
num_workers = 8 if "bytes" in accept_ranges.lower() else 1

if num_workers == 1:
    copied = 0
    for attempt in range(25):
        try:
            mode = "ab" if copied > 0 else "wb"
            headers = {"Range": f"bytes={copied}-{total - 1}"} if copied > 0 else {}
            r = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(r, timeout=120) as resp, open(part_path, mode) as out:
                last_report = time.monotonic()
                while copied < total:
                    chunk = resp.read(min(4 * 1024 * 1024, total - copied))
                    if not chunk:
                        break
                    out.write(chunk)
                    copied += len(chunk)
                    if time.monotonic() - last_report >= 10:
                        pct = 100.0 * copied / total
                        print(f"Downloaded {copied / (1024**3):.2f} / {total / (1024**3):.2f} GiB ({pct:.1f}%)", flush=True)
                        last_report = time.monotonic()
            if copied == total:
                break
            raise EOFError(f"Stream closed early at {copied}/{total}")
        except Exception as exc:
            if attempt == 24:
                raise
            print(f"Retrying single-stream download ({attempt + 1}/25) at {copied}/{total}: {exc}", flush=True)
            time.sleep(min(10, 2 ** min(attempt, 4)))
    if copied != total:
        raise SystemExit(f"Single-stream size mismatch: {copied} != {total}")
else:
    chunk_size = (total + num_workers - 1) // num_workers
    with open(part_path, "wb") as f:
        f.truncate(total)
    progress = [0] * num_workers

    def fetch_slice(idx):
        start = idx * chunk_size
        end = min(total - 1, (idx + 1) * chunk_size - 1)
        if start > end:
            return
        expected_len = end - start + 1
        for attempt in range(25):
            try:
                while progress[idx] < expected_len:
                    offset = start + progress[idx]
                    r = urllib.request.Request(url, headers={"Range": f"bytes={offset}-{end}"})
                    with urllib.request.urlopen(r, timeout=60) as resp, open(part_path, "r+b") as out:
                        if resp.status != 206:
                            raise RuntimeError(f"Slice {idx} expected HTTP 206 for Range, got {resp.status}")
                        out.seek(offset)
                        while progress[idx] < expected_len:
                            to_read = min(2 * 1024 * 1024, expected_len - progress[idx])
                            buf = resp.read(to_read)
                            if not buf:
                                break
                            out.write(buf)
                            progress[idx] += len(buf)
                    if progress[idx] < expected_len:
                        raise EOFError(
                            f"Slice {idx} closed early: {progress[idx]}/{expected_len} bytes"
                        )
                return
            except Exception as exc:
                if attempt == 24:
                    raise
                print(
                    f"Slice {idx} retry {attempt + 1}/25 at {progress[idx]}/{expected_len}: {exc}",
                    flush=True,
                )
                time.sleep(min(10, 2 ** min(attempt, 4)))
        if progress[idx] != expected_len:
            raise SystemExit(f"Slice {idx} incomplete: {progress[idx]} != {expected_len}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as pool:
        futures = [pool.submit(fetch_slice, i) for i in range(num_workers)]
        last_report = time.monotonic()
        while not all(f.done() for f in futures):
            time.sleep(2)
            if time.monotonic() - last_report >= 10:
                done_bytes = sum(progress)
                pct = 100.0 * done_bytes / total
                print(f"Downloaded {done_bytes / (1024**3):.2f} / {total / (1024**3):.2f} GiB ({pct:.1f}%)", flush=True)
                last_report = time.monotonic()
        for f in futures:
            f.result()
    done_bytes = sum(progress)
    if done_bytes != total:
        raise SystemExit(f"Downloaded byte sum mismatch: {done_bytes} != {total}")

actual = os.path.getsize(part_path)
if actual != expected or not is_valid_zip(part_path, expected):
    raise SystemExit(f"Downloaded zip verification failed (size={actual}, expected={expected})")
os.replace(part_path, dst)
print(f"Verified assets.zip: {actual} bytes", flush=True)
PY

    python3 - "$ASSETS_ZIP" "$LIBERO_PLUS_DIR/libero/libero/assets" "$ASSETS_STRIP_PREFIX" "$ASSETS_SENTINEL" <<'PY'
import os
import sys
import time
import zipfile

zip_path, out_root, prefix, sentinel = sys.argv[1:5]
os.makedirs(out_root, exist_ok=True)
extracted = 0
skipped = 0
last_report = time.monotonic()
with zipfile.ZipFile(zip_path, "r") as zf:
    infos = zf.infolist()
    total = len(infos)
    for idx, info in enumerate(infos, 1):
        name = info.filename
        if name.startswith(prefix):
            rel = name[len(prefix):]
        elif "/assets/" in name:
            rel = name.split("/assets/", 1)[1]
        else:
            rel = name
        rel = rel.lstrip("/")
        if not rel or info.is_dir():
            continue
        target = os.path.normpath(os.path.join(out_root, rel))
        if not target.startswith(os.path.normpath(out_root) + os.sep):
            raise SystemExit(f"Unsafe path in zip: {name}")
        os.makedirs(os.path.dirname(target), exist_ok=True)
        if os.path.exists(target) and os.path.getsize(target) == info.file_size:
            skipped += 1
        else:
            with zf.open(info, "r") as src, open(target, "wb") as dst:
                while True:
                    buf = src.read(1024 * 1024)
                    if not buf:
                        break
                    dst.write(buf)
            extracted += 1
        if time.monotonic() - last_report >= 10:
            print(f"Extracting assets: {idx}/{total} entries ({extracted} written, {skipped} reused)", flush=True)
            last_report = time.monotonic()

with open(sentinel, "w", encoding="utf-8") as f:
    f.write(f"extracted={extracted} skipped={skipped}\n")
print(f"Assets ready at {out_root} (extracted={extracted}, skipped={skipped})", flush=True)
PY
    if [[ "$KEEP_ARCHIVES" -eq 0 ]]; then
        rm -f "$ASSETS_ZIP"
    fi
else
    echo "[2/5] LIBERO-plus assets already extracted at $LIBERO_PLUS_DIR/libero/libero/assets"
fi

# 3. Stage user-space libMagickWand if system lacks libMagickWand-6.Q16.so.6
MAGICK_WAND_SO="$MAGICK_DIR/usr/lib/libMagickWand-6.Q16.so.6"
if [[ ! -e "$MAGICK_WAND_SO" ]] && ! ldconfig -p 2>/dev/null | grep -q "libMagickWand-6.Q16.so.6"; then
    echo "[3/5] Staging user-space libmagickwand-6.q16-6 into $MAGICK_DIR..."
    DEB_WORK="$WORK_TMP/magick_debs"
    rm -rf "$DEB_WORK" "$MAGICK_DIR"
    mkdir -p "$DEB_WORK" "$MAGICK_DIR"
    PKGS="$(
        apt-cache depends --recurse --no-recommends --no-suggests \
            --no-conflicts --no-breaks --no-replaces --no-enhances \
            libmagickwand-6.q16-6 \
        | grep -E '^[a-zA-Z0-9]' \
        | grep -v ':i386$' \
        | sort -u
    )"
    (
        cd "$DEB_WORK"
        for pkg in $PKGS; do
            apt-get download "$pkg" >/dev/null 2>&1 || true
        done
        for deb in ./*.deb; do
            [[ -f "$deb" ]] && dpkg-deb -x "$deb" "$MAGICK_DIR"
        done
    )
    if [[ -f "$MAGICK_DIR/usr/lib/x86_64-linux-gnu/libMagickWand-6.Q16.so.6" ]]; then
        ln -sf "x86_64-linux-gnu/libMagickWand-6.Q16.so.6" "$MAGICK_DIR/usr/lib/libMagickWand-6.Q16.so.6"
    fi
    if [[ -f "$MAGICK_DIR/usr/lib/x86_64-linux-gnu/libMagickCore-6.Q16.so.6" ]]; then
        ln -sf "x86_64-linux-gnu/libMagickCore-6.Q16.so.6" "$MAGICK_DIR/usr/lib/libMagickCore-6.Q16.so.6"
    fi
    rm -rf "$DEB_WORK"
else
    echo "[3/5] ImageMagick Wand library already available."
fi

# 4. Build isolated Python 3.8 venv tools/libero-plus-env
echo "[4/5] Building isolated Python 3.8 environment at $VENV_DIR..."
PYTHON38_BIN="$(command -v python3.8 || "$uv_bin" python find 3.8)"
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    "$uv_bin" venv --python "$PYTHON38_BIN" "$VENV_DIR"
fi

BUILD_CONSTRAINT_FILE="$WORKSPACE_ROOT/pipeline/ops/libero_build_constraints.txt"
if [[ -f "$BUILD_CONSTRAINT_FILE" ]]; then
    export UV_BUILD_CONSTRAINT="$BUILD_CONSTRAINT_FILE"
fi

FILTERED_LP_REQS="$WORK_TMP/libero_plus_requirements.txt"
EXTRA_LP_REQS="$WORK_TMP/libero_plus_extra_requirements.txt"
LOCK_FILE="$WORKSPACE_ROOT/tools/libero_plus_requirements.lock"
python3 - "$OPENPI_DIR/examples/libero/requirements.txt" "$LIBERO_PLUS_DIR/requirements.txt" "$FILTERED_LP_REQS" "$EXTRA_LP_REQS" <<'PY'
import re
import sys

openpi_req, lp_req, filtered_out, extra_out = sys.argv[1:5]
name_re = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")

def norm(pkg):
    return re.sub(r"[-_.]+", "-", pkg).lower()

seen = set()
with open(openpi_req, "r", encoding="utf-8") as f:
    for line in f:
        s = line.strip()
        if not s or s.startswith(("#", "-")):
            continue
        m = name_re.match(s)
        if m:
            seen.add(norm(m.group(1)))

filtered_lines = []
with open(lp_req, "r", encoding="utf-8") as f:
    for raw in f:
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("-e ") or s == ".":
            continue
        if s.startswith("-"):
            filtered_lines.append(raw)
            continue
        m = name_re.match(s)
        if m:
            pkg = norm(m.group(1))
            if pkg in seen:
                continue
            seen.add(pkg)
        filtered_lines.append(raw)

with open(filtered_out, "w", encoding="utf-8") as f:
    f.writelines(filtered_lines)

extras = []
for pkg in ("usd-core", "wand", "scikit-image", "opencv-python"):
    if norm(pkg) not in seen:
        extras.append(pkg + "\n")
with open(extra_out, "w", encoding="utf-8") as f:
    f.writelines(extras)
PY

"$uv_bin" pip compile --python "$VENV_DIR/bin/python" \
    "$OPENPI_DIR/examples/libero/requirements.txt" \
    "$FILTERED_LP_REQS" \
    "$EXTRA_LP_REQS" \
    "$OPENPI_DIR/packages/openpi-client/pyproject.toml" \
    --extra-index-url https://download.pytorch.org/whl/cu113 \
    --index-strategy unsafe-best-match \
    --output-file "$LOCK_FILE"

"$uv_bin" pip sync --python "$VENV_DIR/bin/python" "$LOCK_FILE" \
    --extra-index-url https://download.pytorch.org/whl/cu113 \
    --index-strategy unsafe-best-match

"$uv_bin" pip install --python "$VENV_DIR/bin/python" --no-deps \
    -e "$OPENPI_DIR/packages/openpi-client"

# LIBERO-plus has no top-level libero/__init__.py; expose via .pth so `import libero` resolves it cleanly.
SITE_PACKAGES="$("$VENV_DIR/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
echo "$LIBERO_PLUS_DIR" > "$SITE_PACKAGES/libero_plus.pth"

if command -v patchelf >/dev/null 2>&1 && patchelf --help 2>&1 | grep -q -- '--clear-execstack'; then
    find "$VENV_DIR/lib" -name "*.so*" -type f -exec patchelf --clear-execstack {} + 2>/dev/null || true
fi

# 5. Configure LIBERO_CONFIG_PATH and verify imports + Wand + EGL/OffScreenRenderEnv
echo "[5/5] Verifying tools/libero-plus-env..."
cat > "$CACHE_ROOT/libero_config/config.yaml" <<YAML
benchmark_root: $LIBERO_PLUS_DIR/libero/libero
bddl_files: $LIBERO_PLUS_DIR/libero/libero/bddl_files
init_states: $LIBERO_PLUS_DIR/libero/libero/init_files
datasets: $LIBERO_PLUS_DIR/libero/datasets
assets: $LIBERO_PLUS_DIR/libero/libero/assets
YAML

if [[ -d "$MAGICK_DIR/usr/lib" ]]; then
    export LD_LIBRARY_PATH="$MAGICK_DIR/usr/lib:$MAGICK_DIR/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export MAGICK_HOME="$MAGICK_DIR/usr"
    CODER_DIR="$(find "$MAGICK_DIR/usr/lib" -maxdepth 4 -type d -path '*/modules-Q16*/coders' | head -n 1 || true)"
    FILTER_DIR="$(find "$MAGICK_DIR/usr/lib" -maxdepth 4 -type d -path '*/modules-Q16*/filters' | head -n 1 || true)"
    CONFIG_DIR="$(find "$MAGICK_DIR" -maxdepth 5 -type d -name 'config-Q16*' | head -n 1 || true)"
    [[ -n "$CODER_DIR" ]] && export MAGICK_CODER_MODULE_PATH="$CODER_DIR"
    [[ -n "$FILTER_DIR" ]] && export MAGICK_CODER_FILTER_PATH="$FILTER_DIR"
    [[ -n "$CONFIG_DIR" ]] && export MAGICK_CONFIGURE_PATH="$CONFIG_DIR"
fi

"$uv_bin" pip check --python "$VENV_DIR/bin/python"
PYTHONPATH="$LIBERO_PLUS_DIR" "$VENV_DIR/bin/python" -B -c '
import io
import numpy as np
from PIL import Image
import wand.image
from libero.libero import benchmark

buf = io.BytesIO()
Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)).save(buf, format="PNG")
with wand.image.Image(blob=buf.getvalue()) as img:
    img.motion_blur(radius=3, sigma=1, angle=45)
    assert len(img.make_blob()) > 0

bdict = benchmark.get_benchmark_dict()
suite = bdict["libero_spatial"]()
print("LIBERO-plus verified: libero_spatial n_tasks =", suite.n_tasks)
'

echo "Done: tools/libero-plus-env is ready."
