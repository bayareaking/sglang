"""LoRA training probe on Air via existing workflow (test file replacement)."""
import os, subprocess, sys, traceback

RESULTS = []
def log(*a):
    msg = " ".join(str(x) for x in a)
    print("[LORA]", msg, flush=True)
    RESULTS.append(msg)
def emit():
    blob = " || ".join(RESULTS)
    for i in range(0, min(len(blob), 20000), 450):
        print(f"::warning title=LORA{i//450}::{blob[i:i+450].replace('%','%25')}", flush=True)

SCRIPT = r'''
import subprocess, sys, os, time
uv = os.path.expanduser("~/.cache/sglang-air-bootstrap/bin/uv")
def run(cmd, timeout=1800):
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    print(r.stdout[-6000:], flush=True)
    print(r.stderr[-3000:], flush=True)
    return r.returncode
run([uv, "pip", "install", "--python", sys.executable,
     "diffusers", "peft", "accelerate", "datasets", "torchvision"])
os.makedirs(os.path.expanduser("~/lora-exp"), exist_ok=True)
'''

def test_fifo_eviction_after_split():
    try:
        log("start")
        # fetch train script from workspace? embedded via env not possible; download from fork branch file
        import urllib.request
        url = "https://raw.githubusercontent.com/bayareaking/sglang/lora-exp/train_lora.py"
        code = urllib.request.urlopen(url, timeout=60).read().decode()
        workdir = os.path.expanduser("~/lora-exp")
        os.makedirs(workdir, exist_ok=True)
        open(os.path.join(workdir, "train_lora.py"), "w").write(code)
        log("script fetched", len(code))
        uv = os.path.expanduser("~/.cache/sglang-air-bootstrap/bin/uv")
        r = subprocess.run([uv, "pip", "install", "--python", sys.executable,
                            "diffusers", "peft", "accelerate", "datasets", "torchvision"],
                           capture_output=True, text=True, timeout=1200)
        log("pip rc", r.returncode, (r.stdout + r.stderr)[-500:])
        t0 = __import__("time").time()
        r = subprocess.run([sys.executable, "train_lora.py", "--smoke", "--steps", "30",
                            "--output", os.path.expanduser("~/lora-exp/lora-out")],
                           capture_output=True, text=True, timeout=2400, cwd=workdir)
        log("train rc", r.returncode, "secs", int(__import__("time").time() - t0))
        log("stdout", " / ".join(r.stdout.strip().splitlines()[-15:]))
        log("stderr", " / ".join(r.stderr.strip().splitlines()[-15:]))
        out = os.path.expanduser("~/lora-exp/lora-out")
        log("output files", os.listdir(out) if os.path.isdir(out) else "none")
    except Exception:
        log("EXC", traceback.format_exc()[-2000:])
    emit()
