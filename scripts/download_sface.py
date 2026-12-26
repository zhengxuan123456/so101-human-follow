"""下载可选的本地人脸识别模型与 OpenCV Zoo 许可证。

来源 https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface
只有手动运行本脚本才会联网。模型与许可证均校验成功后再保存。
"""
from __future__ import annotations

import argparse
import hashlib
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path


MODEL_NAME = "face_recognition_sface_2021dec.onnx"
MODEL_SIZE = 38_696_353
MODEL_URL = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/" + MODEL_NAME
LICENSE_URL = "https://raw.githubusercontent.com/opencv/opencv_zoo/main/models/face_recognition_sface/LICENSE"
# SHA-256 from the official Git LFS pointer and adjacent Apache-2.0 license.
MODEL_SHA256 = "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"
LICENSE_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"


def fetch(url: str, size: int, digest: str) -> bytes:
    with urllib.request.urlopen(url, timeout=30) as response:
        data = response.read(size + 1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise RuntimeError(f"Size or SHA-256 mismatch for {url}")
    return data


def ranged_model() -> bytes:
    """Slow or broken streaming connections can retry short individual reads."""
    chunk = 1 << 20

    def part(start: int) -> bytes:
        end = min(start + chunk, MODEL_SIZE) - 1
        request = urllib.request.Request(MODEL_URL, headers={"Range": f"bytes={start}-{end}"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(request, timeout=30) as response:
                    if response.headers.get("Content-Range") != f"bytes {start}-{end}/{MODEL_SIZE}":
                        raise RuntimeError("Server did not return the requested model range.")
                    data = response.read(end-start+2)
                if len(data) == end-start+1:
                    return data
            except (OSError, HTTPException):
                if attempt == 2:
                    raise
        raise RuntimeError("Incomplete model range.")

    with ThreadPoolExecutor(max_workers=5) as pool:
        model = b"".join(pool.map(part, range(0, MODEL_SIZE, chunk)))
    if len(model) != MODEL_SIZE or hashlib.sha256(model).hexdigest() != MODEL_SHA256:
        raise RuntimeError("SFace model integrity check failed.")
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "models" / MODEL_NAME)
    parser.add_argument("--ranged", action="store_true", help="直接分段下载模型，适用于整包下载较慢的网络。")
    args = parser.parse_args()
    out = args.output.resolve()
    license_text = fetch(LICENSE_URL, 11358, LICENSE_SHA256)
    if args.ranged:
        model = ranged_model()
    else:
        try:
            model = fetch(MODEL_URL, MODEL_SIZE, MODEL_SHA256)
        except (OSError, HTTPException, RuntimeError):
            model = ranged_model()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_name(out.name + ".LICENSE").write_bytes(license_text)
    out.write_bytes(model)
    print(f"Verified SFace ONNX and Apache-2.0 license in {out}")


if __name__ == "__main__":
    main()
