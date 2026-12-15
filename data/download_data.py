"""Tải dữ liệu SGCC (Đề 4), hỗ trợ giải nén và in kích thước + mã băm SHA-256.

Nguồn gốc theo đề bài (Mục 4.5, trang 17):
    https://github.com/henryRDlab/ElectricityTheftDetection
    Gồm 3 tệp nén chia nhiều phần: data.zip, data.z01, data.z02.
    Hoặc bản sao trên Kaggle: "SGCC Electricity Theft Detection" (đặt file CSV vào data/data.csv).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import shutil
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import requests

DATA_DIR = Path(__file__).resolve().parent
GITHUB_RAW_BASE = (
    "https://raw.githubusercontent.com/henryRDlab/ElectricityTheftDetection/master"
)
ARCHIVE_PARTS = ("data.zip", "data.z01", "data.z02")


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Tính mã băm SHA-256 của một tệp."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path) -> None:
    """Tải tệp theo luồng từ URL về đường dẫn đích."""
    print(f"[Tải] {url} -> {dest.name} ...")
    resp = requests.get(url, stream=True, timeout=60)
    resp.raise_for_status()
    total = int(resp.headers.get("content-length", 0))
    downloaded = 0
    with dest.open("wb") as f:
        for chunk in resp.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)
                downloaded += len(chunk)
    mb = downloaded / (1024 * 1024)
    total_str = f" / {total / (1024 * 1024):.2f} MB" if total else ""
    print(f"      Hoàn tất: {mb:.2f} MB{total_str}")


def find_existing_csv() -> Path | None:
    """Tìm tệp CSV đã có sẵn trong thư mục data/."""
    csv_files = sorted(DATA_DIR.glob("*.csv"))
    return csv_files[0] if csv_files else None


def extract_split_zip_pure_python(data_dir: Path) -> Path | None:
    """Giải nén trực tiếp tệp split-ZIP chuẩn PKZIP (.z01 + .z02 + .zip) bằng Python thuần và kiểm CRC-32."""
    parts = [data_dir / "data.z01", data_dir / "data.z02", data_dir / "data.zip"]
    if not all(p.exists() for p in parts):
        return None

    with parts[0].open("rb") as f0:
        header_buf = f0.read(128)

    if not header_buf.startswith(b"PK\x07\x08PK\x03\x04"):
        return None

    _, _, _, comp_method, _, _, expected_crc, comp_size, uncomp_size, fn_len, ex_len = (
        struct.unpack("<4sHHHHHIIIHH", header_buf[4:34])
    )
    if comp_method != 8:  # 8 = DEFLATE
        return None

    filename = header_buf[34 : 34 + fn_len].decode("utf-8", errors="replace")
    out_path = data_dir / Path(filename).name
    data_start = 34 + fn_len + ex_len

    print(f"[Giải nén Python thuần] Đang giải nén {out_path.name} ({uncomp_size / (1024 * 1024):.2f} MB) ...")
    decomp = zlib.decompressobj(-zlib.MAX_WBITS)
    remaining = comp_size
    actual_crc = 0
    written = 0

    with out_path.open("wb") as out_f:
        for idx, part_path in enumerate(parts):
            with part_path.open("rb") as pf:
                if idx == 0:
                    pf.seek(data_start)
                while remaining > 0:
                    chunk = pf.read(min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    remaining -= len(chunk)
                    plain = decomp.decompress(chunk)
                    if plain:
                        out_f.write(plain)
                        actual_crc = zlib.crc32(plain, actual_crc)
                        written += len(plain)
        tail = decomp.flush()
        if tail:
            out_f.write(tail)
            actual_crc = zlib.crc32(tail, actual_crc)
            written += len(tail)

    if written != uncomp_size or (actual_crc & 0xFFFFFFFF) != expected_crc:
        out_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Giải nén thất bại: kích thước {written}/{uncomp_size}, "
            f"CRC {actual_crc & 0xFFFFFFFF:#x}/{expected_crc:#x}"
        )
    return out_path


def try_extract_split_zip(zip_path: Path) -> bool:
    """Giải nén tệp zip nhiều phần (ưu tiên Python thuần kiểm CRC-32, dự phòng 7z/tar)."""
    try:
        out = extract_split_zip_pure_python(zip_path.parent)
        if out is not None and out.exists():
            return True
    except Exception as exc:
        print(f"[Cảnh báo] Giải nén Python thuần gặp lỗi: {exc}")

    seven_zip = shutil.which("7z") or shutil.which("7za")
    if seven_zip:
        print(f"[Giải nén] Đang dùng {seven_zip} để giải nén {zip_path.name} ...")
        res = subprocess.run(
            [seven_zip, "x", "-y", f"-o{DATA_DIR}", str(zip_path)],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0:
            return True
        print("[Cảnh báo] 7z trả về lỗi:", res.stderr.strip())

    tar_bin = shutil.which("tar")
    if tar_bin:
        print(f"[Giải nén] Thử dùng {tar_bin} để giải nén {zip_path.name} ...")
        res = subprocess.run(
            [tar_bin, "-xf", str(zip_path), "-C", str(DATA_DIR)],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and find_existing_csv() is not None:
            return True

    return False


def print_metadata(path: Path) -> None:
    """In thông tin bắt buộc cho README.md và Mục B1.2 của báo cáo."""
    size_bytes = path.stat().st_size
    digest = sha256_file(path)
    today = dt.date.today().strftime("%d/%m/%Y")
    print("\n================ THÔNG TIN XÁC THỰC DỮ LIỆU (GHI VÀO README.md) ================")
    print(f"Ngày kiểm tra / tải : {today}")
    print(f"Đường dẫn tệp       : {path}")
    print(f"Kích thước          : {size_bytes:,} bytes ({size_bytes / (1024 * 1024):.2f} MB)")
    print(f"Mã băm SHA-256      : {digest}")
    print("================================================================================\n")


def main() -> int:
    existing_csv = find_existing_csv()
    if existing_csv is not None:
        print(f"[OK] Đã tìm thấy tệp CSV sẵn có: {existing_csv.name}")
        print_metadata(existing_csv)
        return 0

    print("[Thông tin] Chưa thấy tệp CSV trong data/. Đang tải 3 tệp nén từ GitHub SGCC...")
    for part in ARCHIVE_PARTS:
        dest = DATA_DIR / part
        if dest.exists() and dest.stat().st_size > 0:
            print(f"[Bỏ qua] Đã tồn tại {part} ({dest.stat().st_size:,} bytes)")
        else:
            download_file(f"{GITHUB_RAW_BASE}/{part}", dest)

    zip_path = DATA_DIR / "data.zip"
    extracted = try_extract_split_zip(zip_path)
    csv_path = find_existing_csv()

    if extracted and csv_path is not None:
        print(f"[OK] Giải nén thành công -> {csv_path.name}")
        print_metadata(csv_path)
        return 0

    print(
        "\n[HƯỚNG DẪN GIẢI NÉN THỦ CÔNG]\n"
        "Python zipfile chuẩn không hỗ trợ giải nén tệp zip chia nhiều phần (.zip/.z01/.z02).\n"
        "Bạn đã tải đủ 3 tệp vào thư mục data/. Hãy làm 1 trong 2 cách sau:\n"
        "  Cách 1: Dùng 7-Zip hoặc WinRAR giải nén tệp data/data.zip ngay tại thư mục data/.\n"
        "  Cách 2: Tải tệp CSV từ Kaggle ('SGCC Electricity Theft Detection') và đặt vào data/data.csv.\n"
        "Sau đó chạy lại: python data/download_data.py để in kích thước và SHA-256."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
