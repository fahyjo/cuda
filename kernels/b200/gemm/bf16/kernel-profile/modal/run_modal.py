import modal
import subprocess
import sys
import gzip


WORKDIR = "/root/kernels/b200/gemm/bf16/kernel-profile"

image = (
  modal.Image.from_registry("nvidia/cuda:13.0.2-cudnn-devel-ubuntu24.04", add_python="3.12")
  .entrypoint([])
  .add_local_file("kernel-profile.cu", f"{WORKDIR}/kernel.cu")
  .add_local_dir("../../../../../benchmark/profile", "/root/benchmark/profile")
)
app = modal.App("b200-gemm-bf16", image=image)

@app.function(gpu="B200", timeout=90)
def run():
  print("Booting on B200")

  compile_cmd = [
    "nvcc",
    "kernel.cu",
    "-O3",
    "--use_fast_math",
    "-gencode", "arch=compute_100a,code=sm_100a",
    "--expt-relaxed-constexpr",
    "--std=c++20",
    "-lcuda",
    "-o", "kernel.out"
  ]

  print("Compiling")

  try:
    subprocess.run(compile_cmd, cwd=WORKDIR, check=True, capture_output=True, text=True)
  except subprocess.CalledProcessError as e:
    print("Compilation Failed")
    print(e.stderr)
    sys.exit(1)

  print("Compilation Successful.\nRunning Benchmark ...\n")
  print("-" * 40)

  try:
    result = subprocess.run(["./kernel.out"], cwd=WORKDIR, check=True, capture_output=True, text=True)
    print(result.stdout)
    if result.stderr:
      print(result.stderr)
  except subprocess.CalledProcessError as e:
    print("Runtime Error")
    print(e.stderr)
    print(e.stdout)
    sys.exit(1)

  with open(f"{WORKDIR}/profile.json", "rb") as f:
    return gzip.compress(f.read())

@app.local_entrypoint()
def main():
  profile_gz = run.remote()
  if profile_gz:
    with open("profile.json", "wb") as f:
      f.write(gzip.decompress(profile_gz))
    print("Profile written to profile.json")