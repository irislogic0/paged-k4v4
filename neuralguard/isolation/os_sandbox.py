import multiprocessing
import os
import resource
from typing import Any, Callable, Dict

def _sandbox_worker(func: Callable[..., Any], kwargs: Dict[str, Any], max_mem_mb: int, max_cpu_sec: int, queue: multiprocessing.Queue):
    try:
        # Twarde ograniczenia jądra Linux (ulimit / rlimit)
        mem_bytes = max_mem_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        resource.setrlimit(resource.RLIMIT_CPU, (max_cpu_sec, max_cpu_sec))
        resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))  # Zakaz tworzenia podprocesów (fork bomb protection)
        os.chdir("/tmp")
        res = func(**kwargs)
        queue.put(("OK", res))
    except Exception as exc:
        queue.put(("ERR", str(exc)))

def run_in_os_sandbox(func: Callable[..., Any], kwargs: Dict[str, Any], max_mem_mb: int = 256, max_cpu_sec: int = 3, timeout_sec: float = 4.0) -> Any:
    """Uruchamia narzędzie agenta w izolowanym podprocesie OS z limitami pamięci, CPU i zakazem forkowania."""
    q: multiprocessing.Queue = multiprocessing.Queue()
    proc = multiprocessing.Process(target=_sandbox_worker, args=(func, kwargs, max_mem_mb, max_cpu_sec, q))
    proc.start()
    proc.join(timeout=timeout_sec)

    if proc.is_alive():
        proc.terminate()
        proc.join()
        raise TimeoutError(f"[OS SANDBOX] Przekroczono limit czasu wykonania ({timeout_sec}s) — proces zabity.")

    if q.empty():
        raise RuntimeError("[OS SANDBOX] Proces narzędzia został zatrzymany przez limity jądra OS (RAM/CPU/NPROC).")

    status, payload = q.get()
    if status == "ERR":
        raise RuntimeError(f"[OS SANDBOX ERROR] {payload}")
    return payload
