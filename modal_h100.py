import subprocess
import modal

image = (
	modal.Image.debian_slim(python_version="3.11")
	.pip_install("torch", "triton", "transformers", "accelerate")
	.add_local_dir(".", remote_path="/root/repo")
)

app = modal.App("paged-k4v4-h100-bench", image=image)

@app.function(gpu="H100", timeout=1800)
def run_on_h100():
	subprocess.run(
		["python", "benchmarks/bench_h100_v31.py"],
		cwd="/root/repo",
		env={"PYTHONPATH": "/root/repo", "PATH": "/usr/local/bin:/usr/bin:/bin"},
		check=True,
	)

@app.local_entrypoint()
def main():
	run_on_h100.remote()
