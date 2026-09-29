import modal
import subprocess
import sys
from pathlib import Path

REMOTE_DIR = "/code"
REPO_ROOT = (subprocess.run(["git", "rev-parse", "--show-toplevel"], check=True, capture_output=True, text=True,
            ).stdout.strip()
            if modal.is_local() else REMOTE_DIR)
SHARED_DIR = Path(__file__).resolve().parents[2] if modal.is_local() else Path(REMOTE_DIR)


bench_image = (
  modal.Image.from_registry("nvidia/cuda:13.2.0-devel-ubuntu24.04", add_python="3.12")
  .entrypoint([])
  .uv_pip_install("nvidia-cudnn-cu13==9.26.0.51", "nvidia-cudnn-frontend==1.29.0")
  .add_local_file("kernel.cu", f"{REMOTE_DIR}/kernel.cu")
  .add_local_file("Makefile", f"{REMOTE_DIR}/Makefile")
  .add_local_dir(f"{REPO_ROOT}/benchmark", f"{REMOTE_DIR}/benchmark")
)
test_image = (
  modal.Image.from_registry("nvidia/cuda:13.2.0-devel-ubuntu24.04", add_python="3.12")
  .entrypoint([])
  .uv_pip_install("torch", "numpy", index_url="https://download.pytorch.org/whl/cu130")
  .uv_pip_install("nvidia-cudnn-cu13==9.26.0.51", "nvidia-cudnn-frontend==1.29.0")
  .add_local_file("kernel.cu", f"{REMOTE_DIR}/kernel.cu")
  .add_local_file("Makefile", f"{REMOTE_DIR}/Makefile")
  .add_local_file(f"{SHARED_DIR}/test.py", f"{REMOTE_DIR}/test.py")
  .add_local_dir(f"{REPO_ROOT}/benchmark", f"{REMOTE_DIR}/benchmark")
  .add_local_dir(f"{REPO_ROOT}/testing", f"{REMOTE_DIR}/testing")
)
app = modal.App(name="b200-bf16-mha-cudnn")


def run_kernel(args):
  try:
    subprocess.run(args, cwd=REMOTE_DIR, check=True)
  except subprocess.CalledProcessError as e:
    raise RuntimeError(f"{' '.join(args)} failed with exit code {e.returncode}") from e


@app.function(gpu="B200", image=bench_image, timeout=180)
def benchmark():
  print("Booting on B200 ...\n", flush=True)
  print("Compiling and Running Benchmark ...\n", flush=True)
  print("-" * 40, flush=True)

  run_kernel(["make", "run"])


@app.function(gpu="B200", image=test_image, timeout=300)
def test():
  print("Booting on B200 ...\n", flush=True)
  print("Compiling and Running Test ...\n", flush=True)
  print("-" * 40, flush=True)

  run_kernel(["make", "MODE=TEST", "run"])


@app.local_entrypoint()
def main(mode: str):
  if mode == "benchmark":
    benchmark.remote()
  elif mode == "test":
    test.remote()
  else:
    sys.exit(1)
