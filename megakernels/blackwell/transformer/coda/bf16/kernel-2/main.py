import modal
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent.parent.parent
LOCAL_DIR = Path.cwd()
REMOTE_DIR = "/code"


image = (
  modal.Image.from_registry("nvidia/cuda:13.2.0-devel-ubuntu24.04", add_python="3.12")
  .entrypoint([])
  .add_local_file("kernel.cu", f"{REMOTE_DIR}/kernel.cu")
  .add_local_file("Makefile", f"{REMOTE_DIR}/Makefile")
  .add_local_dir(f"{REPO_ROOT}/benchmark", f"{REMOTE_DIR}/benchmark")
)
app = modal.App(name="b200-coda-2-bf16", image=image)


def run_kernel():
  try:
    out = subprocess.run(["make", "run"], cwd=REMOTE_DIR, check=True, capture_output=True, text=True)
    print(out.stdout)
    if out.stderr:
      print(out.stderr)
  except subprocess.CalledProcessError as e:
    print("Error\n")
    print(e.stderr)
    print(e.stdout)
    sys.exit(1)


@app.function(gpu="B200", timeout=180)
def benchmark():
  print("Booting on B200 ...\n")
  print("Compiling and Running Benchmark ...\n")
  print("-" * 40)

  run_kernel()


@app.local_entrypoint()
def main(mode: str):
  if mode == "benchmark":
    benchmark.remote()

  else:
    sys.exit(1)
