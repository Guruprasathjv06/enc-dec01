"""Hardware detection and adaptive training configuration for TranslitAI."""

from __future__ import annotations

import ctypes
import json
import os
import platform
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List

import torch


@dataclass
class LanguageSpec:
    code: str
    name: str
    native_name: str
    script: str
    aksharantar_key: str
    unicode_range: tuple[int, int]
    sample_roman: str


# Comprehensive Indian language registry aligned with AI4Bharat Aksharantar
LANGUAGE_REGISTRY: List[LanguageSpec] = [
    LanguageSpec("ta", "Tamil", "தமிழ்", "Tamil", "tam", (0x0B80, 0x0BFF), "vanakkam"),
    LanguageSpec("hi", "Hindi", "हिन्दी", "Devanagari", "hin", (0x0900, 0x097F), "namaste"),
    LanguageSpec("te", "Telugu", "తెలుగు", "Telugu", "tel", (0x0C00, 0x0C7F), "namaskaram"),
    LanguageSpec("ml", "Malayalam", "മലയാളം", "Malayalam", "mal", (0x0D00, 0x0D7F), "namaskaram"),
    LanguageSpec("kn", "Kannada", "ಕನ್ನಡ", "Kannada", "kan", (0x0C80, 0x0CFF), "namaskara"),
    LanguageSpec("bn", "Bengali", "বাংলা", "Bengali", "ben", (0x0980, 0x09FF), "namaskar"),
    LanguageSpec("gu", "Gujarati", "ગુજરાતી", "Gujarati", "guj", (0x0A80, 0x0AFF), "namaste"),
    LanguageSpec("mr", "Marathi", "मराठी", "Devanagari", "mar", (0x0900, 0x097F), "namaskar"),
    LanguageSpec("pa", "Punjabi", "ਪੰਜਾਬੀ", "Gurmukhi", "pan", (0x0A00, 0x0A7F), "sat sri akal"),
    LanguageSpec("or", "Odia", "ଓଡ଼ିଆ", "Odia", "ori", (0x0B00, 0x0B7F), "namaskar"),
    LanguageSpec("as", "Assamese", "অসমীয়া", "Bengali-Assamese", "asm", (0x0980, 0x09FF), "nomoskar"),
    LanguageSpec("ur", "Urdu", "اردو", "Perso-Arabic", "urd", (0x0600, 0x06FF), "aadaab"),
    LanguageSpec("sa", "Sanskrit", "संस्कृतम्", "Devanagari", "san", (0x0900, 0x097F), "namaskarah"),
    LanguageSpec("ne", "Nepali", "नेपाली", "Devanagari", "nep", (0x0900, 0x097F), "namaste"),
    LanguageSpec("kok", "Konkani", "कोंकणी", "Devanagari", "kok", (0x0900, 0x097F), "namaskar"),
    LanguageSpec("mai", "Maithili", "मैथिली", "Devanagari", "mai", (0x0900, 0x097F), "pranam"),
    LanguageSpec("sd", "Sindhi", "سنڌي", "Perso-Arabic", "sid", (0x0600, 0x06FF), "salaam"),
    LanguageSpec("mni", "Manipuri", "ꯃꯩꯇꯩꯂꯣꯟ", "Meetei Mayek", "mni", (0xABC0, 0xABFF), "khurumjari"),
    LanguageSpec("brx", "Bodo", "बड़ो", "Devanagari", "brx", (0x0900, 0x097F), "kulumwbai"),
    LanguageSpec("kas", "Kashmiri", "كٲشُر", "Perso-Arabic", "kas", (0x0600, 0x06FF), "aadaab"),
    LanguageSpec("doi", "Dogri", "डोगरी", "Devanagari", "doi", (0x0900, 0x097F), "namaste"),
]

LANGUAGE_BY_CODE: Dict[str, LanguageSpec] = {lang.code: lang for lang in LANGUAGE_REGISTRY}


def _get_windows_ram_gb() -> tuple[float, float]:
    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        mem = MEMORYSTATUSEX()
        mem.dwLength = ctypes.sizeof(mem)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
            total = round(mem.ullTotalPhys / (1024**3), 2)
            avail = round(mem.ullAvailPhys / (1024**3), 2)
            return total, avail
    try:
        import psutil  # type: ignore

        vm = psutil.virtual_memory()
        return round(vm.total / (1024**3), 2), round(vm.available / (1024**3), 2)
    except Exception:
        return 0.0, 0.0


def detect_hardware() -> Dict[str, Any]:
    """Inspect OS, CPU, RAM, storage, and CUDA GPU compatibility."""
    total_ram_gb, avail_ram_gb = _get_windows_ram_gb()
    disk = shutil.disk_usage(Path.cwd())
    cuda_available = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else "None (CPU-only)"
    gpu_memory_gb = 0.0
    if cuda_available:
        props = torch.cuda.get_device_properties(0)
        gpu_memory_gb = round(props.total_memory / (1024**3), 2)

    cpu_model = platform.processor() or platform.machine() or "Unknown CPU"
    return {
        "os": platform.platform(),
        "python_version": sys.version.split()[0],
        "cpu_model": cpu_model,
        "cpu_cores": os.cpu_count() or 1,
        "total_ram_gb": total_ram_gb,
        "available_ram_gb": avail_ram_gb,
        "disk_free_gb": round(disk.free / (1024**3), 2),
        "pytorch_version": torch.__version__,
        "cuda_available": cuda_available,
        "gpu_model": gpu_name,
        "gpu_memory_gb": gpu_memory_gb,
        "device": "cuda" if cuda_available else "cpu",
    }


@dataclass
class TrainingConfig:
    d_model: int = 128
    num_heads: int = 4
    num_encoder_layers: int = 3
    num_decoder_layers: int = 3
    d_ff: int = 512
    dropout: float = 0.1
    max_seq_len: int = 64
    batch_size: int = 128
    learning_rate: float = 5e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    epochs: int = 15
    early_stopping_patience: int = 4
    use_amp: bool = False
    num_workers: int = 0
    pin_memory: bool = False
    temperature: float = 0.5
    max_train_per_lang: int = 15000
    max_val_per_lang: int = 1000
    max_test_per_lang: int = 1000
    device: str = "cpu"
    seed: int = 42

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def select_training_config(hardware: Dict[str, Any], smoke_test: bool = False) -> TrainingConfig:
    """Automatically choose architecture & training hyperparameters for detected hardware."""
    if smoke_test:
        return TrainingConfig(
            d_model=128,
            num_heads=4,
            num_encoder_layers=3,
            num_decoder_layers=3,
            d_ff=512,
            batch_size=64,
            epochs=2,
            max_train_per_lang=400,
            max_val_per_lang=80,
            max_test_per_lang=80,
            use_amp=bool(hardware["cuda_available"]),
            num_workers=0,
            device=hardware["device"],
        )

    if hardware["cuda_available"]:
        gpu_gb = hardware.get("gpu_memory_gb", 4.0)
        batch = 256 if gpu_gb >= 8.0 else 128
        return TrainingConfig(
            d_model=128,
            num_heads=4,
            num_encoder_layers=3,
            num_decoder_layers=3,
            d_ff=512,
            batch_size=batch,
            epochs=20,
            use_amp=True,
            num_workers=2,
            pin_memory=True,
            max_train_per_lang=50000,
            max_val_per_lang=2000,
            max_test_per_lang=2000,
            device="cuda",
        )

    # CPU-only mode: preserve the 128/4/3/3/512 architecture (~1.5M params)
    # while sizing batch_size and per-language budget to fit CPU throughput & ~3GB free RAM.
    avail_ram = hardware.get("available_ram_gb", 4.0)
    batch_size = 128
    max_train = 2000
    return TrainingConfig(
        d_model=128,
        num_heads=4,
        num_encoder_layers=3,
        num_decoder_layers=3,
        d_ff=512,
        dropout=0.05,
        batch_size=batch_size,
        learning_rate=0.001,
        epochs=14,
        early_stopping_patience=5,
        use_amp=False,
        num_workers=0,
        pin_memory=False,
        max_train_per_lang=max_train,
        max_val_per_lang=300,
        max_test_per_lang=300,
        device="cpu",
    )


def write_hardware_report(
    hardware: Dict[str, Any],
    config: TrainingConfig,
    output_path: Path = Path("docs/hardware_report.md"),
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# TranslitAI Local Hardware & Training Configuration Report",
        "",
        "## Detected Local Hardware",
        "",
        f"- **Operating System**: `{hardware['os']}`",
        f"- **Python Version**: `{hardware['python_version']}`",
        f"- **CPU Model**: `{hardware['cpu_model']}`",
        f"- **CPU Logical Cores**: `{hardware['cpu_cores']}`",
        f"- **Total RAM**: `{hardware['total_ram_gb']} GB`",
        f"- **Available RAM (at detection)**: `{hardware['available_ram_gb']} GB`",
        f"- **Available Disk Space**: `{hardware['disk_free_gb']} GB`",
        f"- **PyTorch Version**: `{hardware['pytorch_version']}`",
        f"- **NVIDIA CUDA Available**: `{hardware['cuda_available']}`",
        f"- **GPU Model**: `{hardware['gpu_model']}`",
        f"- **GPU Memory**: `{hardware['gpu_memory_gb']} GB`",
        f"- **Selected Compute Device**: `{hardware['device']}`",
        "",
        "## Automatically Selected Training Configuration",
        "",
        "```json",
        json.dumps(config.to_dict(), indent=2),
        "```",
        "",
        "## Computational Requirement Estimate & Limitations",
        "",
    ]
    if hardware["cuda_available"]:
        lines.append(
            "- CUDA GPU detected: mixed precision (`AMP`) and GPU-accelerated batching are enabled."
        )
    else:
        lines.extend(
            [
                "- **CPU-Only Execution**: No NVIDIA CUDA GPU is present (`torch.cuda.is_available() == False`).",
                "- **Model Sizing**: A `d_model=128`, `num_heads=4`, `3+3` layer Transformer has ~1.3M–1.5M parameters (~6 MB float32 weights), which fits comfortably in CPU L3 cache and RAM.",
                "- **Dataset & Epoch Budget**: Because CPU throughput is significantly lower than GPU throughput and available RAM is constrained, training uses `num_workers=0`, `batch_size={}` and caps per-language training samples to `{}` balanced across languages with temperature sampling (`T={}`).".format(
                    config.batch_size, config.max_train_per_lang, config.temperature
                ),
            ]
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
