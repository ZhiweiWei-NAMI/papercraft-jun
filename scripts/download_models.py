#!/usr/bin/env python3
"""Download or verify compact open-source vision weights into ./weights/ (<= 8 GB total).

In CV_ENGINE=lite mode (default for fast local CI), zero model weights are required.
In CV_ENGINE=gpu mode, this script verifies/downloads compact ungated open-source weights:
  - Matting: ZhengPeng7/BiRefNet (MIT) + optional briaai/RMBG-1.4 (nonprofit)
  - Dense semantic features: facebook/dinov2-base (reuses ~/.cache/huggingface/hub cache when present)
  - Local keypoints + matcher: kornia ALIKED (aliked-n16) + LightGlue (aliked_lightglue)
  - Monocular depth: depth-anything/Depth-Anything-V2-Base-hf & Depth-Anything-V2-Small-hf
"""

from __future__ import annotations

import argparse
import os
import shutil
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HF_ENDPOINT = os.getenv("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")

HF_FILE_SPECS: Dict[str, Tuple[str, List[str]]] = {
    "birefnet": (
        "ZhengPeng7/BiRefNet",
        ["config.json", "BiRefNet_config.py", "birefnet.py", "handler.py", "model.safetensors"],
    ),
    "rmbg_1_4": (
        "briaai/RMBG-1.4",
        ["config.json", "MyConfig.py", "MyPipe.py", "briarmbg.py", "utilities.py", "preprocessor_config.json", "model.safetensors"],
    ),
    "depth_anything_v2_base": (
        "depth-anything/Depth-Anything-V2-Base-hf",
        ["config.json", "preprocessor_config.json", "model.safetensors"],
    ),
    "depth_anything_v2_small": (
        "depth-anything/Depth-Anything-V2-Small-hf",
        ["config.json", "preprocessor_config.json", "model.safetensors"],
    ),
    "dinov2_base": (
        "facebook/dinov2-base",
        ["config.json", "preprocessor_config.json", "model.safetensors"],
    ),
}

TORCH_HUB_SPECS: Dict[str, str] = {
    "aliked-n16.pth": "kornia/aliked/resolve/main/aliked-n16.pth",
    "aliked_lightglue_v0-1_arxiv-pth": "kornia/lightglue/resolve/main/aliked_lightglue.pth",
}

NONPROFIT_MODELS = ("birefnet", "rmbg_1_4", "dinov2_base", "depth_anything_v2_base")
COMMERCIAL_MODELS = ("birefnet", "dinov2_base", "depth_anything_v2_small")


def _link_cached_dinov2(dest_dir: Path) -> bool:
    """Reuse ~/.cache/huggingface/hub/models--facebook--dinov2-base without re-downloading 346 MB."""
    hub_root = Path.home() / ".cache" / "huggingface" / "hub" / "models--facebook--dinov2-base" / "snapshots"
    if not hub_root.exists():
        return False
    snaps = sorted(hub_root.iterdir())
    if not snaps:
        return False
    snap = snaps[0]
    if not ((snap / "config.json").exists() and (snap / "model.safetensors").exists()):
        return False
    dest_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("config.json", "model.safetensors"):
        dst = dest_dir / fn
        src = (snap / fn).resolve()
        if not dst.exists():
            try:
                dst.symlink_to(src)
            except OSError:
                shutil.copy2(src, dst)
    return True


def _download_file(url: str, dest: Path, timeout_sec: float = 180.0) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp, open(tmp, "wb") as f:
            shutil.copyfileobj(resp, f, length=256 * 1024)
        tmp.replace(dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify or download CV_ENGINE=gpu open-source vision weights")
    parser.add_argument("--license-mode", default=os.getenv("LICENSE_MODE", "nonprofit"))
    parser.add_argument("--weights-dir", default=os.getenv("WEIGHTS_DIR", str(ROOT / "weights")))
    parser.add_argument("--hf-endpoint", default=DEFAULT_HF_ENDPOINT)
    parser.add_argument("--check-only", action="store_true", help="Print status without downloading")
    args = parser.parse_args()

    weights_dir = Path(args.weights_dir).resolve()
    weights_dir.mkdir(parents=True, exist_ok=True)
    mode = args.license_mode.strip().lower()
    active_keys = COMMERCIAL_MODELS if mode == "commercial" else NONPROFIT_MODELS
    endpoint = args.hf_endpoint.rstrip("/")

    print(f"License mode: {mode} | Weights dir: {weights_dir} | HF endpoint: {endpoint}")
    for key in active_keys:
        repo, files = HF_FILE_SPECS[key]
        target_dir = weights_dir / key
        if not args.check_only and key == "dinov2_base":
            _link_cached_dinov2(target_dir)

        missing = [fn for fn in files if not (target_dir / fn).exists() or (target_dir / fn).stat().st_size == 0]
        status = "present" if not missing else f"missing {len(missing)} file(s)"
        print(f"  - {key} ({repo}): [{status}]")
        if not args.check_only and missing:
            for fn in missing:
                url = f"{endpoint}/{repo}/resolve/main/{fn}"
                print(f"      downloading {url} -> {target_dir / fn}", flush=True)
                _download_file(url, target_dir / fn)

    ckpt_dir = weights_dir / "torch_hub" / "checkpoints"
    for fname, rel_url in TORCH_HUB_SPECS.items():
        dst = ckpt_dir / fname
        present = dst.exists() and dst.stat().st_size > 0
        print(f"  - kornia/{fname}: [{'present' if present else 'missing'}]")
        if not args.check_only and not present:
            url = f"{endpoint}/{rel_url}"
            print(f"      downloading {url} -> {dst}", flush=True)
            _download_file(url, dst)

    total_bytes = sum(
        p.resolve().stat().st_size
        for p in weights_dir.rglob("*")
        if p.is_file() or (p.is_symlink() and p.resolve().is_file())
    )
    print(f"Total weights footprint (incl. linked cache): {total_bytes / (1024**3):.2f} GB (limit 8.00 GB)")


if __name__ == "__main__":
    main()
