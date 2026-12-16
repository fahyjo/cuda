import modal
import subprocess
import sys

REMOTE_DIR = "/code"
REPO_ROOT = (subprocess.run(["git", "rev-parse", "--show-toplevel"], check=True, capture_output=True, text=True,
            ).stdout.strip()
            if modal.is_local() else REMOTE_DIR)


bench_image = (
  modal.Image.from_registry("nvidia/cuda:13.2.0-devel-ubuntu24.04", add_python="3.12")
  .entrypoint([])
  .uv_pip_install("torch", "numpy", index_url="https://download.pytorch.org/whl/cu130")
  .uv_pip_install("nvidia-ml-py")
  .add_local_file("kernel.py", f"{REMOTE_DIR}/kernel.py")
  .add_local_file("Makefile", f"{REMOTE_DIR}/Makefile")
  .add_local_dir(f"{REPO_ROOT}/benchmark", f"{REMOTE_DIR}/benchmark")
)
app = modal.App(name="b200-transformer-fwd-torch")


def run_kernel(args):
  try:
    subprocess.run(args, cwd=REMOTE_DIR, check=True)
  except subprocess.CalledProcessError as e:
    raise RuntimeError(f"{' '.join(args)} failed with exit code {e.returncode}") from e


@app.function(gpu="B200", image=bench_image, timeout=3600)
def benchmark():
  print("Booting on B200 ...\n", flush=True)
  print("Running Benchmark ...\n", flush=True)
  print("-" * 40, flush=True)

  run_kernel(["make", "run"])


@app.local_entrypoint()
def main(mode: str):
  if mode == "benchmark":
    benchmark.remote()
  else:
    sys.exit(1)
