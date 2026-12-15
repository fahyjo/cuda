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
  .add_local_file("kernel.cu", f"{REMOTE_DIR}/kernel.cu")
  .add_local_file("Makefile", f"{REMOTE_DIR}/Makefile")
  .add_local_file("common.cuh", f"{REMOTE_DIR}/common.cuh")
  .add_local_file("tasks/down_residual_norm.cuh", f"{REMOTE_DIR}/tasks/down_residual_norm.cuh")
  .add_local_file("tasks/gate_up_scale_swiglu.cuh", f"{REMOTE_DIR}/tasks/gate_up_scale_swiglu.cuh")
  .add_local_file("tasks/lm_head.cuh", f"{REMOTE_DIR}/tasks/lm_head.cuh")
  .add_local_file("tasks/multi_head_attention.cuh", f"{REMOTE_DIR}/tasks/multi_head_attention.cuh")
  .add_local_file("tasks/out_residual_norm.cuh", f"{REMOTE_DIR}/tasks/out_residual_norm.cuh")
  .add_local_file("tasks/qkv_scale_norm_rope.cuh", f"{REMOTE_DIR}/tasks/qkv_scale_norm_rope.cuh")
  .add_local_file("tasks/rms_norm.cuh", f"{REMOTE_DIR}/tasks/rms_norm.cuh")
  .add_local_dir(f"{REPO_ROOT}/benchmark", f"{REMOTE_DIR}/benchmark")

)
test_image = (
  modal.Image.from_registry("nvidia/cuda:13.2.0-devel-ubuntu24.04", add_python="3.12")
  .entrypoint([])
  .uv_pip_install("torch", "numpy", index_url="https://download.pytorch.org/whl/cu130")
  .add_local_file("kernel.cu", f"{REMOTE_DIR}/kernel.cu")
  .add_local_file("Makefile", f"{REMOTE_DIR}/Makefile")
  .add_local_file("common.cuh", f"{REMOTE_DIR}/common.cuh")
  .add_local_file("tasks/down_residual_norm.cuh", f"{REMOTE_DIR}/tasks/down_residual_norm.cuh")
  .add_local_file("tasks/gate_up_scale_swiglu.cuh", f"{REMOTE_DIR}/tasks/gate_up_scale_swiglu.cuh")
  .add_local_file("tasks/lm_head.cuh", f"{REMOTE_DIR}/tasks/lm_head.cuh")
  .add_local_file("tasks/multi_head_attention.cuh", f"{REMOTE_DIR}/tasks/multi_head_attention.cuh")
  .add_local_file("tasks/out_residual_norm.cuh", f"{REMOTE_DIR}/tasks/out_residual_norm.cuh")
  .add_local_file("tasks/qkv_scale_norm_rope.cuh", f"{REMOTE_DIR}/tasks/qkv_scale_norm_rope.cuh")
  .add_local_file("tasks/rms_norm.cuh", f"{REMOTE_DIR}/tasks/rms_norm.cuh")
  .add_local_file("test.py", f"{REMOTE_DIR}/test.py")
  .add_local_dir(f"{REPO_ROOT}/benchmark", f"{REMOTE_DIR}/benchmark")
  .add_local_dir(f"{REPO_ROOT}/testing", f"{REMOTE_DIR}/testing")
)
app = modal.App(name="b200-transformer-fwd")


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
