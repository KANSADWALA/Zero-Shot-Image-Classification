"""
cifar100c.py
============
CIFAR-100-C (Hendrycks & Dietterich, ICLR 2019): the standard corruption
benchmark built from the 10,000 CIFAR-100 test images.

The archive (~2.9 GB) is downloaded automatically from Zenodo the first time
it is needed, with resume support, and extracted to ``data/CIFAR-100-C``.
If the automatic download is refused, save CIFAR-100-C.tar into ``data/``
yourself (any browser) and run again: an archive found there is used as is.

Layout after extraction:
    data/CIFAR-100-C/<corruption>.npy   uint8 [50000, 32, 32, 3]
    data/CIFAR-100-C/labels.npy         int   [50000]

Each array holds five blocks of 10,000 images (severity 1..5), every block in
the original CIFAR-100 test order.

Standalone use (download + verify only):
    python cifar100c.py
"""

import os
import hashlib
import shutil
import subprocess
import tarfile
import urllib.request
import urllib.error

import numpy as np
from tqdm import tqdm

from config import CIFAR100C_DIR, CIFAR100C_URLS, CIFAR100C_MD5

# The 15 benchmark corruptions followed by the 4 "extra" ones shipped with the
# archive (commonly held out for validation).
CIFAR100C_MAIN = [
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness",
    "contrast", "elastic_transform", "pixelate", "jpeg_compression",
]
CIFAR100C_EXTRA = ["speckle_noise", "gaussian_blur", "spatter", "saturate"]
CIFAR100C_ALL = CIFAR100C_MAIN + CIFAR100C_EXTRA

IMAGES_PER_SEVERITY = 10000
MIN_ARCHIVE_BYTES = 100 * 1024 * 1024   # anything smaller is an error page, not the dataset
N_SEVERITIES = 5


# ---------------------------------------------------------------------------
# DOWNLOAD
# ---------------------------------------------------------------------------

def _is_complete(root):
    """True when every expected .npy file is present."""
    names = CIFAR100C_ALL + ["labels"]
    return all(os.path.isfile(os.path.join(root, f"{n}.npy")) for n in names)


def _md5(path, chunk=1 << 20):
    h = hashlib.md5()
    total = os.path.getsize(path)
    with open(path, "rb") as f, tqdm(total=total, unit="B", unit_scale=True,
                                     desc="Verifying checksum") as bar:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
            bar.update(len(block))
    return h.hexdigest()


# Zenodo rejects some script user agents with HTTP 403, so several are tried.
_USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "pytorch/vision",
    "Wget/1.21.4",
    "curl/8.7.1",
]


def _stream(url, part, user_agent, retries=3):
    """
    Download ``url`` into ``part`` (resuming if it exists).

    Returns True when the file is complete, False when the server refused this
    URL / user agent (so the caller should try another combination).
    """
    for attempt in range(1, retries + 1):
        done = os.path.getsize(part) if os.path.exists(part) else 0
        headers = {"User-Agent": user_agent, "Accept": "*/*"}
        if done:
            headers["Range"] = f"bytes={done}-"
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=60) as response:
                resumed = response.status == 206
                if done and not resumed:
                    done = 0                       # server ignored the range: restart
                remaining = int(response.headers.get("Content-Length", 0))
                total = done + remaining if remaining else None
                with open(part, "ab" if resumed else "wb") as f, tqdm(
                        total=total, initial=done, unit="B", unit_scale=True,
                        desc="Downloading CIFAR-100-C") as bar:
                    while True:
                        block = response.read(1 << 20)
                        if not block:
                            break
                        f.write(block)
                        bar.update(len(block))
            if total is None or os.path.getsize(part) >= total:
                return True
            print(f"  Download ended early (attempt {attempt}/{retries}), resuming...")
        except urllib.error.HTTPError as e:
            if e.code == 416 and done:             # range past the end: already complete
                return True
            print(f"  Server answered HTTP {e.code} ({e.reason})")
            return False                           # refused: try another URL / agent
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            print(f"  Connection problem (attempt {attempt}/{retries}): {e}")
    return False


def _curl(url, part):
    """Fallback: the system ``curl`` (ships with Windows 10+, macOS and Linux)."""
    exe = shutil.which("curl")
    if exe is None:
        return False
    print("  Trying the system curl...")
    result = subprocess.run([exe, "-L", "--fail", "--retry", "5", "-C", "-",
                             "-o", part, url])
    return result.returncode == 0 and os.path.exists(part) and os.path.getsize(part) > 0


def _looks_like_tar(path):
    try:
        return os.path.getsize(path) > MIN_ARCHIVE_BYTES and tarfile.is_tarfile(path)
    except OSError:
        return False


def _download(urls, dest):
    """Fetch the archive to ``dest``, trying every URL and user agent in turn."""
    part = dest + ".part"
    for url in urls:
        for user_agent in _USER_AGENTS:
            print(f"  Source: {url}")
            if _stream(url, part, user_agent) and _looks_like_tar(part):
                os.replace(part, dest)
                return
            if os.path.exists(part) and not _looks_like_tar(part) \
                    and os.path.getsize(part) < MIN_ARCHIVE_BYTES:
                os.remove(part)                    # an error page, not the archive
        if _curl(url, part) and _looks_like_tar(part):
            os.replace(part, dest)
            return
    raise RuntimeError(
        "Could not download CIFAR-100-C automatically.\n"
        "  1. Open this link in a web browser:\n"
        f"       {urls[0]}\n"
        "  2. Save the file as:\n"
        f"       {os.path.abspath(dest)}\n"
        "  3. Run python main.py again; it will verify and extract the file.")


def ensure_cifar100c(root=CIFAR100C_DIR, url=None, keep_archive=False):
    """
    Make sure CIFAR-100-C is available locally, downloading it if necessary.

    Returns:
        str: directory containing the .npy files
    """
    if _is_complete(root):
        return root

    parent = os.path.dirname(os.path.abspath(root))
    os.makedirs(parent, exist_ok=True)
    archive = os.path.join(parent, "CIFAR-100-C.tar")

    if not os.path.exists(archive):
        print(f"CIFAR-100-C not found in {root}. Downloading (~2.9 GB, one time)...")
        _download([url] if url else list(CIFAR100C_URLS), archive)
    else:
        print(f"Using the archive already present at {archive}")

    if CIFAR100C_MD5:
        digest = _md5(archive)
        if digest != CIFAR100C_MD5:
            print(f"  [WARN] Archive checksum {digest} differs from the expected "
                  f"{CIFAR100C_MD5}. Continuing; the files are validated after extraction.")

    print("Extracting CIFAR-100-C...")
    os.makedirs(root, exist_ok=True)
    with tarfile.open(archive) as tar:
        members = [m for m in tar.getmembers()
                   if m.isfile() and m.name.endswith(".npy")]
        for member in tqdm(members, desc="Extracting"):
            # Flatten: write every .npy directly into root, ignoring archive paths
            target = os.path.join(root, os.path.basename(member.name))
            with tar.extractfile(member) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)

    if not _is_complete(root):
        missing = [n for n in CIFAR100C_ALL + ["labels"]
                   if not os.path.isfile(os.path.join(root, f"{n}.npy"))]
        raise RuntimeError(
            f"CIFAR-100-C extraction is incomplete; missing: {missing}. "
            f"Delete {archive} and run again to re-download.")

    if not keep_archive:
        os.remove(archive)
    print(f"CIFAR-100-C ready in {root}")
    return root


# ---------------------------------------------------------------------------
# LOADING
# ---------------------------------------------------------------------------

def load_labels(root=CIFAR100C_DIR):
    """Labels of the 10,000 test images (identical for every severity block)."""
    labels = np.load(os.path.join(root, "labels.npy"))
    return np.asarray(labels[:IMAGES_PER_SEVERITY]).astype(int)


def load_corruption(corruption, severity, root=CIFAR100C_DIR):
    """
    Images of one corruption at one severity.

    Args:
        corruption (str): one of CIFAR100C_ALL
        severity (int): 1..5

    Returns:
        np.ndarray: uint8 [10000, 32, 32, 3], in CIFAR-100 test order
    """
    if not 1 <= severity <= N_SEVERITIES:
        raise ValueError(f"severity must be 1..{N_SEVERITIES}, got {severity}")
    data = np.load(os.path.join(root, f"{corruption}.npy"), mmap_mode="r")
    expected = (IMAGES_PER_SEVERITY * N_SEVERITIES, 32, 32, 3)
    if data.shape != expected:
        raise RuntimeError(f"{corruption}.npy has shape {data.shape}, expected {expected}. "
                           f"The file is probably corrupt; delete {root} and run again.")
    start = (severity - 1) * IMAGES_PER_SEVERITY
    return np.ascontiguousarray(data[start:start + IMAGES_PER_SEVERITY])


if __name__ == "__main__":
    directory = ensure_cifar100c()
    labels = load_labels(directory)
    print(f"Labels: {labels.shape}, {len(np.unique(labels))} classes")
    for name in CIFAR100C_ALL:
        print(f"  {name:18s} severity 1 -> {load_corruption(name, 1, directory).shape}")
