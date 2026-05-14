import modal
import subprocess
import sys
import gzip
from pathlib import Path

LOCAL_DIR = Path(__file__).parent.parent
REMOTE_DIR = "/root/kernels/b200/gemm/bf16"

image = (
  modal.Image.from_registry("nvidia/cuda:13.2.0-devel-ubuntu24.04", add_python="3.12")
  .entrypoint([])
  .add_local_file("kernel.cu", f"{REMOTE_DIR}/kernel.cu")
  .add_local_file("Makefile", f"{REMOTE_DIR}/Makefile")
  .add_local_dir("../../../../benchmark/profile", "/root/benchmark/profile")
)
app = modal.App("b200-gemm-bf16", image=image)


@app.function(gpu="B200", timeout=90)
def benchmark():
  print("Booting on B200 ...\n")

  print("Compiling and Running Benchmark ...\n")
  print("-" * 40)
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


@app.function(gpu="B200", timeout=90)
def profile():
  print("Booting on B200 ...\n")

  print("Compiling and Running Profile ...\n")
  print("-" * 40)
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
  
  with open(f"{REMOTE_DIR}/profile.json", "rb") as f:
    return gzip.compress(f.read())


@app.local_entrypoint()
def main(mode: str):
  if mode == "benchmark":
    benchmark.remote()
  
  elif mode == "profile":
    profile_bytes = profile.remote()
    out_path = LOCAL_DIR / "out" / "profile.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_bytes(gzip.decompress(profile_bytes))
    print(f"Saved profile to {out_path}")
