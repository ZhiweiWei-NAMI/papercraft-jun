"""Single-process CUDA ModelRegistry singleton (CV_ENGINE=lite|gpu, LICENSE_MODE=nonprofit|commercial).

INVARIANT: Never import torch or initialize CUDA at module import time or inside a fork child process.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional


class CVEngineMode(str, Enum):
    LITE = "lite"
    GPU = "gpu"


class LicenseMode(str, Enum):
    NONPROFIT = "nonprofit"
    COMMERCIAL = "commercial"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    rel_path: str
    est_vram_gb: float


NONPROFIT_SPECS = [
    ModelSpec("matting", "rmbg_1_4/model.safetensors", 0.55),
    ModelSpec("birefnet", "birefnet/model.safetensors", 1.25),
    ModelSpec("dinov2", "dinov2_base/model.safetensors", 0.45),
    ModelSpec("aliked_lg", "torch_hub/checkpoints/aliked_lightglue_v0-1_arxiv-pth", 0.25),
    ModelSpec("depth", "depth_anything_v2_base/model.safetensors", 0.55),
]
COMMERCIAL_SPECS = [
    ModelSpec("matting", "birefnet/model.safetensors", 1.25),
    ModelSpec("dinov2", "dinov2_base/model.safetensors", 0.45),
    ModelSpec("aliked_lg", "torch_hub/checkpoints/aliked_lightglue_v0-1_arxiv-pth", 0.25),
    ModelSpec("depth", "depth_anything_v2_small/model.safetensors", 0.25),
]
MAX_VRAM_GB = 18.0


class ModelRegistry:
    """Process-local singleton managing CV models under lite (0 MB VRAM) or gpu (<=18 GB VRAM)."""

    _instance: Optional["ModelRegistry"] = None

    def __init__(
        self, engine_mode: Optional[CVEngineMode] = None, license_mode: Optional[LicenseMode] = None, weights_dir: Optional[Path] = None
    ) -> None:
        raw_eng, raw_lic = os.getenv("CV_ENGINE", "lite").strip().lower(), os.getenv("LICENSE_MODE", "nonprofit").strip().lower()
        self.engine_mode = engine_mode or CVEngineMode(raw_eng if raw_eng in {"lite", "gpu"} else "lite")
        self.license_mode = license_mode or LicenseMode(raw_lic if raw_lic in {"nonprofit", "commercial"} else "nonprofit")
        self.weights_dir = weights_dir or (Path(__file__).resolve().parent.parent.parent / "weights")
        self._owner_pid: Optional[int] = None
        self._loaded = False
        self._models: Dict[str, Any] = {}
        self._neural_modules: Dict[str, Any] = {}
        self._birefnet_only: Optional[Dict[str, Any]] = None
        self._gpu_lock = threading.Lock()
        self._device: Optional[str] = None

    @classmethod
    def instance(cls) -> "ModelRegistry":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset_for_tests(cls) -> None:
        if cls._instance is not None:
            cls._instance.unload_all()
        cls._instance = None

    def active_specs(self) -> List[ModelSpec]:
        return NONPROFIT_SPECS if self.license_mode == LicenseMode.NONPROFIT else COMMERCIAL_SPECS

    def estimated_vram_gb(self) -> float:
        return 0.0 if self.engine_mode == CVEngineMode.LITE else round(sum(s.est_vram_gb for s in self.active_specs()), 2)

    def missing_weights(self) -> List[Path]:
        return [self.weights_dir / s.rel_path for s in self.active_specs() if not (self.weights_dir / s.rel_path).exists()]

    def _assert_same_process(self) -> None:
        if self._owner_pid is not None and os.getpid() != self._owner_pid:
            raise RuntimeError("ModelRegistry CUDA context accessed from forked child process (FORBIDDEN)")

    def _check_vram_cap(self, label: str) -> None:
        import torch
        if (alloc_gb := torch.cuda.memory_allocated(0) / (1024**3)) > MAX_VRAM_GB:
            self.unload_all()
            raise RuntimeError(f"{label} {alloc_gb:.2f} GB exceeded {MAX_VRAM_GB:.1f} GB")

    def _load_birefnet_model(self, device: Any) -> Any:
        from transformers import AutoModelForImageSegmentation
        return AutoModelForImageSegmentation.from_pretrained(str(self.weights_dir / "birefnet"), trust_remote_code=True).to(device).half().eval()

    def ensure_loaded(self, *, allow_missing_weights: bool = False) -> None:
        if self._loaded:
            self._assert_same_process()
            return
        self._owner_pid = os.getpid()
        if self.engine_mode == CVEngineMode.LITE:
            self._device, self._loaded = "cpu", True
            return

        if (est_gb := self.estimated_vram_gb()) > MAX_VRAM_GB:
            raise RuntimeError(f"Estimated VRAM {est_gb:.2f} GB exceeds {MAX_VRAM_GB:.1f} GB guardrail")
        if (missing := self.missing_weights()) and not allow_missing_weights:
            raise FileNotFoundError(f"Missing {len(missing)} GPU model weights under {self.weights_dir} (e.g. {', '.join(str(p) for p in missing[:4])}). Run `make download-models` or set CV_ENGINE=lite.")

        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("CV_ENGINE=gpu requested, but PyTorch is not installed. Run `./install.sh --gpu` or set CV_ENGINE=lite.") from exc
        if not torch.cuda.is_available():
            raise RuntimeError("CV_ENGINE=gpu requested, but CUDA GPU is not available")

        self._device = "cuda:0"
        with torch.inference_mode():
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            for spec in self.active_specs():
                wp = self.weights_dir / spec.rel_path
                self._models[spec.name] = {"spec": spec, "weight_path": wp if wp.exists() else None, "dtype": dtype}
        self._check_vram_cap("CUDA memory_allocated=")
        self._loaded = True

    def load_neural_modules(self) -> Dict[str, Any]:
        """Load local open-source PyTorch vision models onto cuda:0 under torch.inference_mode()."""
        self.ensure_loaded()
        if self.engine_mode != CVEngineMode.GPU:
            raise RuntimeError("load_neural_modules requires CV_ENGINE=gpu")
        self._assert_same_process()
        if self._neural_modules:
            return self._neural_modules

        import kornia.feature as KF
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation, AutoModelForImageSegmentation, Dinov2Model

        device = torch.device("cuda:0")
        torch.cuda.reset_peak_memory_stats(0)
        torch.hub.set_dir(str(self.weights_dir / "torch_hub"))
        with torch.inference_mode():
            birefnet = self._birefnet_only["birefnet"] if (self._birefnet_only and "birefnet" in self._birefnet_only) else self._load_birefnet_model(device)
            rmbg_dir = self.weights_dir / "rmbg_1_4"
            rmbg = AutoModelForImageSegmentation.from_pretrained(str(rmbg_dir), trust_remote_code=True).to(device).eval() if (rmbg_dir / "model.safetensors").exists() else None
            dinov2 = Dinov2Model.from_pretrained(str(self.weights_dir / "dinov2_base")).to(device).half().eval()
            depth_dir = self.weights_dir / "depth_anything_v2_small" if (self.license_mode == LicenseMode.COMMERCIAL and (self.weights_dir / "depth_anything_v2_small").exists()) else self.weights_dir / "depth_anything_v2_base"
            depth_proc = AutoImageProcessor.from_pretrained(str(depth_dir))
            depth_mdl = AutoModelForDepthEstimation.from_pretrained(str(depth_dir)).to(device).half().eval()
            aliked, lightglue = KF.ALIKED.from_pretrained("aliked-n16", device=device).eval(), KF.LightGlueMatcher("aliked").to(device).eval()
        self._check_vram_cap("Loaded neural stack VRAM")
        self._neural_modules = {"device": device, "birefnet": birefnet, "rmbg": rmbg, "dinov2": dinov2, "depth_model": depth_mdl, "depth_processor": depth_proc, "aliked": aliked, "lightglue": lightglue}
        self._birefnet_only = {"device": device, "birefnet": birefnet}
        return self._neural_modules

    @property
    def gpu_lock(self) -> threading.Lock:
        return self._gpu_lock

    def load_birefnet_only(self) -> Dict[str, Any]:
        """Lightweight GPU loader for interactive sheet preview & point-zoom segmentation (~1.25 GB VRAM)."""
        self.ensure_loaded()
        if self.engine_mode != CVEngineMode.GPU:
            raise RuntimeError("load_birefnet_only requires CV_ENGINE=gpu")
        self._assert_same_process()
        with self._gpu_lock:
            if self._neural_modules and "birefnet" in self._neural_modules:
                return {"device": self._neural_modules["device"], "birefnet": self._neural_modules["birefnet"]}
            if self._birefnet_only is None:
                import torch
                device = torch.device("cuda:0")
                with torch.inference_mode():
                    self._birefnet_only = {"device": device, "birefnet": self._load_birefnet_model(device)}
            return self._birefnet_only

    def get_model(self, name: str) -> Any:
        self.ensure_loaded()
        return self._models.get(name)

    def _vram_mb(self, *, peak: bool) -> float:
        if self.engine_mode == CVEngineMode.LITE or not self._loaded:
            return 0.0
        try:
            import torch
            if torch.cuda.is_available():
                return round((torch.cuda.max_memory_allocated if peak else torch.cuda.memory_allocated)(0) / (1024**2), 2)
        except Exception:
            pass
        return 0.0

    def vram_allocated_mb(self) -> float:
        return self._vram_mb(peak=False)

    def vram_peak_mb(self) -> float:
        return self._vram_mb(peak=True)

    def unload_all(self) -> None:
        self._neural_modules.clear()
        self._birefnet_only = None
        self._models.clear()
        self._loaded = False
        if self.engine_mode == CVEngineMode.GPU:
            try:
                import gc, torch
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
