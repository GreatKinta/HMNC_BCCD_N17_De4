"""Tải (git clone) và giải nén bộ dữ liệu SGCC, in kích thước và SHA-256."""
import hashlib, shutil, struct, subprocess, zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
URL = "https://github.com/henryRDlab/ElectricityTheftDetection"
PARTS = ["data.z01", "data.z02", "data.zip"]

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def unzip_split():
    """Giải nén zip chia phần chỉ bằng Python (kho chỉ chứa 1 tệp data.csv), chạy được trên Windows/Linux."""
    blob = b"".join((HERE / p).read_bytes() for p in PARTS)
    i = blob.find(b"PK\x03\x04")                      # phần đầu cục bộ của tệp nén
    crc_ok = struct.unpack("<I", blob[i + 14:i + 18])[0]
    n, m = struct.unpack("<HH", blob[i + 26:i + 30])
    out = zlib.decompressobj(-15).decompress(memoryview(blob)[i + 30 + n + m:])
    assert not crc_ok or zlib.crc32(out) == crc_ok, "Sai CRC: tệp tải về bị hỏng"
    (HERE / "data.csv").write_bytes(out)

if __name__ == "__main__":
    if not all((HERE / p).exists() for p in PARTS):
        tmp = HERE / "_repo"
        subprocess.run(["git", "clone", "--depth", "1", URL, str(tmp)], check=True)
        for p in PARTS:
            shutil.copy(tmp / p, HERE / p)
        shutil.rmtree(tmp)
    if not (HERE / "data.csv").exists():
        unzip_split()
    for p in PARTS + ["data.csv"]:
        print(f"{p}\t{(HERE / p).stat().st_size}\t{sha256(HERE / p)}")
