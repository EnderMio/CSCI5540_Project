"""Read-only host inventory, plus an opt-in Linux CUDA check. No model downloads or installs."""
import argparse
import importlib.metadata
import json
import platform
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def capture(args):
    try:
        p = subprocess.run(args, capture_output=True, timeout=30)
        raw = p.stdout + p.stderr
        encoding = 'utf-16-le' if raw.count(b'\x00') > len(raw) // 10 else 'utf-8'
        return {'returncode': p.returncode, 'output': raw.decode(encoding, errors='replace').strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {'returncode': -1, 'output': str(exc)}


def inspect(runtime=False):
    result = dict(checked_at=datetime.now(timezone.utc).isoformat(), os=platform.platform(),
                  python=platform.python_version(), runtime_checked=runtime)
    result['gpu'] = capture(['nvidia-smi', '--query-gpu=name,memory.total,memory.free,driver_version,compute_cap,power.limit',
                             '--format=csv'])
    result['docker'] = capture(['docker', 'version']) if shutil.which('docker') else {'available': False}
    if platform.system() == 'Windows':
        result['wsl'] = capture(['wsl.exe', '--list', '--verbose'])
    errors = []
    if result['gpu']['returncode'] or 'RTX 5060,' not in result['gpu']['output']:
        errors.append('Expected a physical RTX 5060; inspect nvidia-smi output.')
    if runtime:
        if platform.system() != 'Linux':
            errors.append('Run --runtime inside Linux/WSL2 with GPU access; native Windows is not this vLLM runtime.')
        else:
            try:
                import torch
                result['packages'] = {name: importlib.metadata.version(name)
                                      for name in ['torch', 'vllm', 'arctic-inference', 'numpy', 'aiohttp', 'transformers',
                                                   'flashinfer-python', 'flashinfer-cubin', 'flashinfer-jit-cache']}
                result['cuda'] = dict(version=torch.version.cuda, available=torch.cuda.is_available(),
                                      architectures=torch.cuda.get_arch_list())
                if not torch.cuda.is_available():
                    raise RuntimeError('CUDA is not available in PyTorch')
                result['cuda'].update(name=torch.cuda.get_device_name(0), capability=torch.cuda.get_device_capability(0))
                x = torch.ones((32, 32), device='cuda')
                value = (x @ x).sum().item()
                torch.cuda.synchronize()
                if value != 32768:
                    raise RuntimeError('CUDA matrix test returned unexpected output')
                # vLLM 0.32 uses the stable libtorch extension through this supported dispatch module.
                from vllm import _custom_ops
                from vllm.utils.flashinfer import has_flashinfer
                import flashinfer
                from arctic_inference import suffix_decoding
                sample = torch.arange(1, 257, device='cuda', dtype=torch.float16).reshape(2, 128) / 128
                output = torch.empty_like(sample)
                weight = torch.ones(128, device='cuda', dtype=torch.float16)
                _custom_ops.rms_norm(output, sample, weight, 1e-5)
                torch.cuda.synchronize()
                expected = (sample.float() * torch.rsqrt(sample.float().square().mean(-1, keepdim=True) + 1e-5)).half()
                torch.testing.assert_close(output, expected, rtol=0.002, atol=0.002)
                result['cuda']['vllm_rms_norm_passed'] = True
                if not has_flashinfer():
                    raise RuntimeError('FlashInfer GPU kernels are unavailable')
                flashinfer_output = flashinfer.rmsnorm(sample, weight, eps=1e-5)
                torch.cuda.synchronize()
                torch.testing.assert_close(flashinfer_output, expected, rtol=0.002, atol=0.002)
                result['cuda']['flashinfer_rms_norm_passed'] = True
                result['native_imports'] = ['vllm._custom_ops', 'flashinfer', 'arctic_inference.suffix_decoding']
                if not result['packages']['torch'].split('+')[0] == '2.13.0' or result['packages']['vllm'] != '0.32.0':
                    errors.append('Runtime differs from the pinned 4060 comparison stack.')
                result['cuda']['small_kernel_passed'] = True
            except Exception as exc:
                errors.append(f'{type(exc).__name__}: {exc}')
    result['errors'] = errors
    result['status'] = 'failed' if errors else ('runtime_precheck_passed_smoke_still_required' if runtime else 'host_inventory_only')
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runtime', action='store_true')
    ap.add_argument('--out', default='results/rtx5060/preflight.json')
    a = ap.parse_args()
    result = inspect(a.runtime)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return bool(result['errors'])


if __name__ == '__main__':
    raise SystemExit(main())
