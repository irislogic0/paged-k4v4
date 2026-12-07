import subprocess
import modal

image = (
	modal.Image.debian_slim(python_version="3.11")
	.pip_install("torch", "triton", "transformers", "accelerate")
	.add_local_dir(".", remote_path="/root/repo")
)

app = modal.App("paged-k4v4-speed-h100", image=image)

@app.function(gpu="H100", timeout=600)
def run_speed():
	code = """
import torch
from benchmarks.bench_h100_v31 import bench_kernel_h100
print("GPU:", torch.cuda.get_device_name(0))
bench_kernel_h100()
"""
	subprocess.run(
		["python", "-c", code],
		cwd="/root/repo",
		env={"PYTHONPATH": "/root/repo", "PATH": "/usr/local/bin:/usr/bin:/bin"},
		check=True,
	)

@app.local_entrypoint()
def main():
	run_speed.remote()
