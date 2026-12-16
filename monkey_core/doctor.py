"""Runtime diagnostics CLI (CUDA GPU, ONNX/PyTorch device, Ollama models, lexicon, cache)."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import os
from collections.abc import Sequence
from pathlib import Path

import aiohttp
from pydantic import BaseModel

from monkey_core import __version__

REQUIRED_LEXICON_FILES: tuple[str, ...] = (
    "stopwords_en.txt",
    "stopwords_zh.txt",
    "chinese_positive.txt",
    "chinese_negative.txt",
)


class CheckResult(BaseModel):
    """Outcome of a single runtime health check."""

    name: str
    ok: bool
    detail: str


class DoctorReport(BaseModel):
    """Aggregated Monkey NG runtime diagnostics report."""

    version: str
    all_ok: bool
    checks: list[CheckResult]


def check_cuda_and_device(preferred_device: str = "auto") -> CheckResult:
    """Resolve the compute device and summarize torch/ONNX availability without requiring GPU libraries."""
    torch_version = "not installed"
    cuda_available: bool | None = None
    try:
        torch = importlib.import_module("torch")
        torch_version = str(getattr(torch, "__version__", "unknown"))
        cuda_available = bool(torch.cuda.is_available())
    except ImportError:
        cuda_available = None

    onnx_providers: list[str] | None = None
    try:
        onnxruntime = importlib.import_module("onnxruntime")
        onnx_providers = [str(provider) for provider in onnxruntime.get_available_providers()]
    except ImportError:
        onnx_providers = None

    if preferred_device == "cpu":
        resolved = "cpu"
    elif preferred_device == "cuda":
        resolved = "cuda"
    else:
        resolved = "cuda" if cuda_available else "cpu"

    ok = not (preferred_device == "cuda" and not cuda_available)
    if cuda_available is None:
        cuda_summary = "unknown (torch missing)"
    else:
        cuda_summary = "available" if cuda_available else "unavailable"
    if onnx_providers is None:
        onnx_summary = "onnxruntime not installed"
    else:
        onnx_summary = ", ".join(onnx_providers) or "no providers"
    detail = (
        f"resolved device={resolved} (preferred={preferred_device}); "
        f"torch={torch_version}, cuda={cuda_summary}; "
        f"onnx providers: {onnx_summary}"
    )
    return CheckResult(name="device", ok=ok, detail=detail)


def check_lexicon_dir(lexicon_dir: str | Path) -> CheckResult:
    """Verify the lexicon directory exists and contains all required lexicon files."""
    path = Path(lexicon_dir)
    if not path.is_dir():
        return CheckResult(name="lexicon", ok=False, detail=f"Lexicon directory not found: {path}")
    missing = [name for name in REQUIRED_LEXICON_FILES if not (path / name).is_file()]
    if missing:
        return CheckResult(name="lexicon", ok=False, detail=f"Missing lexicon files: {', '.join(missing)}")
    detail = f"All {len(REQUIRED_LEXICON_FILES)} lexicon files present in {path}"
    return CheckResult(name="lexicon", ok=True, detail=detail)


def check_cache_dir(cache_dir: str | Path) -> CheckResult:
    """Ensure the cache directory can be created and is writable."""
    path = Path(cache_dir)
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return CheckResult(name="cache", ok=False, detail=f"Cannot create cache directory {path}: {exc}")
    if not os.access(path, os.W_OK):
        return CheckResult(name="cache", ok=False, detail=f"Cache directory not writable: {path}")
    return CheckResult(name="cache", ok=True, detail=f"Writable cache directory: {path}")


async def check_ollama(
    base_url: str, expected_models: Sequence[str] = (), timeout_s: float = 5.0
) -> CheckResult:
    """Query Ollama /api/tags and verify expected model names (exact or prefix) are present."""
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        timeout = aiohttp.ClientTimeout(total=timeout_s)
        async with aiohttp.ClientSession(timeout=timeout) as session, session.get(url) as response:
            if response.status != 200:
                return CheckResult(name="ollama", ok=False, detail=f"HTTP {response.status} from {url}")
            data = await response.json()
    except (aiohttp.ClientError, TimeoutError, OSError) as exc:
        return CheckResult(name="ollama", ok=False, detail=f"Unreachable: {exc}")

    models = [model.get("name", "") for model in data.get("models", [])]
    if expected_models:
        missing = [
            expected
            for expected in expected_models
            if not any(name == expected or name.startswith(expected) for name in models)
        ]
        if missing:
            available = ", ".join(models) or "none"
            detail = f"Missing expected models: {', '.join(missing)}; available: {available}"
            return CheckResult(name="ollama", ok=False, detail=detail)
    available = ", ".join(models) or "none"
    return CheckResult(name="ollama", ok=True, detail=f"{len(models)} model(s) available at {url}: {available}")


async def run_doctor(
    *,
    ollama_base_url: str | None = None,
    lexicon_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    device: str | None = None,
    expected_models: Sequence[str] = (),
) -> DoctorReport:
    """Run all four runtime health checks and aggregate them into a DoctorReport."""
    base_url = ollama_base_url if ollama_base_url is not None else os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
    lexicon = Path(lexicon_dir) if lexicon_dir is not None else Path(os.environ.get("MONKEY_LEXICON_DIR", "./lexicon"))
    cache = Path(cache_dir) if cache_dir is not None else Path(os.environ.get("MONKEY_CACHE_DIR", "./.monkey_cache"))
    preferred_device = device if device is not None else os.environ.get("MONKEY_DEVICE", "auto")

    checks: list[CheckResult] = [
        check_cuda_and_device(preferred_device),
        check_lexicon_dir(lexicon),
        check_cache_dir(cache),
        await check_ollama(base_url, expected_models),
    ]
    return DoctorReport(version=__version__, all_ok=all(check.ok for check in checks), checks=checks)


def format_doctor_report(report: DoctorReport) -> str:
    """Render a DoctorReport as human-readable [OK]/[FAIL] lines."""
    lines = [f"Monkey NG doctor (v{report.version})"]
    for check in report.checks:
        tag = "OK" if check.ok else "FAIL"
        lines.append(f"[{tag}] {check.name}: {check.detail}")
    lines.append("ALL CHECKS PASSED" if report.all_ok else "SOME CHECKS FAILED")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: run the diagnostics and exit 0 only when every check passes."""
    parser = argparse.ArgumentParser(prog="monkey-doctor", description="Run Monkey NG runtime health checks.")
    parser.add_argument("--json", action="store_true", help="Emit the report as JSON instead of text lines.")
    args = parser.parse_args(argv)
    report = asyncio.run(run_doctor())
    if args.json:
        print(report.model_dump_json(indent=2))
    else:
        print(format_doctor_report(report))
    return 0 if report.all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
