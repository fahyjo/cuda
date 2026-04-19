import modal
import subprocess
import sys


image = (
  modal.Image.from_registry("nvidia/cuda:13.0.2-cudnn-devel-ubuntu24.04", add_python="3.12")
  .entrypoint([])
  .add_local_file("kernel.cu", "/root/kernel.cu")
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
    subprocess.run(compile_cmd, cwd="/root", check=True, capture_output=True, text=True)
  except subprocess.CalledProcessError as e:
    print("Compilation Failed")
    print(e.stderr)
    sys.exit(1)
  
  print("Compilation Successful.\nRunning Benchmark ...\n")
  print("-" * 40)

  try:
    result = subprocess.run(["./kernel.out"], cwd="/root", check=True, capture_output=True, text=True)
    print(result.stdout)
    if result.stderr:
      print(result.stderr)
  except subprocess.CalledProcessError as e:
    print("Runtime Error")
    print(e.stderr)
    print(e.stdout)