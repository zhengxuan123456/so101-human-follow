"""从 OpenMMLab 的 RTMPose CPU 包提取单独的 RTMDet-nano 人体检测模型。

来源 https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose
仅手动执行，下载内容验证通过后才写出 ONNX 与上游项目的 Apache-2.0 许可证。
"""

from __future__ import annotations

import argparse
import hashlib
import io
from pathlib import Path
import urllib.request
import zipfile


ARCHIVE_URL = "https://download.openmmlab.com/mmpose/v1/projects/rtmpose/rtmpose-cpu.zip"
ARCHIVE_SHA256 = "54e1d48a8946c87d66e96f81438344fec6e471cb3e44b71dfa04be6e879f3528"
LICENSE_URL = "https://raw.githubusercontent.com/open-mmlab/mmpose/main/LICENSE"
LICENSE_SHA256 = "aa2c6f3408169b96e5547c875deb481c91502514c1885fa0acb4b596c8909cb9"
MODEL_NAME = "rtmdet-nano-person.onnx"
MODEL_SHA256 = "b8585adb6d1352796f6e86337e09c3459b830645a7e7192d9381670bea2facbd"


def _download(url: str, digest: str, limit: int) -> bytes:
    with urllib.request.urlopen(url, timeout=90) as response:
        data = response.read(limit + 1)
    if len(data) > limit or hashlib.sha256(data).hexdigest() != digest:
        raise RuntimeError(f"SHA-256 check failed for {url}")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "models" / MODEL_NAME)
    output = parser.parse_args().output.resolve()
    archive = _download(ARCHIVE_URL, ARCHIVE_SHA256, 54_564_140)
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        model = bundle.read("rtmpose-ort/rtmdet-nano/end2end.onnx")
    if hashlib.sha256(model).hexdigest() != MODEL_SHA256:
        raise RuntimeError("RTMDet-nano model SHA-256 check failed")
    license_text = _download(LICENSE_URL, LICENSE_SHA256, 11_400)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_name(output.name + ".LICENSE").write_bytes(license_text)
    output.write_bytes(model)
    print(f"Saved verified RTMDet-nano model and project license in {output.parent}")


if __name__ == "__main__":
    main()
