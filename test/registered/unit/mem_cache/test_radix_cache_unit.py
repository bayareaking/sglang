"""MLX profile probe, run on the Air via the existing macbook-air workflow.

The workflow checks out fix/radix-split-creation-time and runs
pytest -k fifo_eviction_after_split, so this file replaces
test/registered/unit/mem_cache/test_radix_cache_unit.py on that branch
(not the PR branch) and the probe test carries the matching name.
"""

import gc
import os
import statistics
import subprocess
import sys
import time
import traceback

MODELS = ["mlx-community/Qwen3-4B-4bit", "mlx-community/DeepSeek-R1-Distill-Qwen-7B-4bit"]
MODEL = MODELS[0]
PROMPT = "Explain how a radix tree cache helps LLM serving, in detail."


_RESULTS = []
def log(*a):
    msg = " ".join(str(x) for x in a)
    print("[MLXPROF]", msg, flush=True)
    _RESULTS.append(msg)
def emit():
    blob = " || ".join(_RESULTS)
    for i in range(0, min(len(blob), 7200), 900):
        chunk = blob[i:i+900].replace("%", "%25")
        print(f"::warning title=MLXPROF{i//900}::{chunk}", flush=True)


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))]


def summarize(name, times_ms):
    log(
        f"{name}: n={len(times_ms)} mean={statistics.mean(times_ms):.2f}ms "
        f"p50={pct(times_ms, 0.5):.2f}ms p95={pct(times_ms, 0.95):.2f}ms"
    )


def install_mlx():
    uv = os.path.expanduser("~/.cache/sglang-air-bootstrap/bin/uv")
    cmd = [uv, "pip", "install", "--python", sys.executable, "mlx", "mlx-lm"]
    log("install:", " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
    log("install rc", r.returncode, (r.stdout + r.stderr)[-500:])


def phase_raw(model_name):
    global MODEL; MODEL = model_name
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    log("mlx", mx.__version__, "device", mx.device_info())
    t0 = time.time()
    model, tok = load(MODEL)
    log(f"raw load {time.time()-t0:.1f}s active_mem={mx.get_active_memory()/1e9:.2f}GB")
    ids = list(
        tok.apply_chat_template(
            [{"role": "user", "content": PROMPT}], add_generation_prompt=True
        )
    )
    log("prompt tokens", len(ids))
    sampler = make_sampler(temp=0.0)
    # warmup
    for _ in stream_generate(model, tok, mx.array(ids), max_tokens=8, sampler=sampler):
        pass
    t0 = time.time()
    first = None
    n = 0
    last = None
    for resp in stream_generate(
        model, tok, mx.array(ids), max_tokens=128, sampler=sampler
    ):
        if first is None:
            first = time.time() - t0
        n += 1
        last = resp
    dt = time.time() - t0
    log(
        f"raw mlx-lm: tokens={n} ttft={first*1000:.0f}ms total={dt:.2f}s "
        f"decode_tok_s={(n-1)/(dt-first):.1f} prompt_tps={getattr(last,'prompt_tps',None)} "
        f"gen_tps={getattr(last,'generation_tps',None)}"
    )
    # long prompt prefill
    long_ids = (ids * 40)[:1024]
    t0 = time.time()
    for resp in stream_generate(
        model, tok, mx.array(long_ids), max_tokens=4, sampler=sampler
    ):
        log(f"raw long-prompt(1024) ttft={time.time()-t0:.2f}s")
        break
    del model
    gc.collect()
    mx.clear_cache()
    log(f"raw released active_mem={mx.get_active_memory()/1e9:.2f}GB")
    return ids


def phase_sglang(ids, model_name):
    global MODEL; MODEL = model_name
    os.environ["SGLANG_USE_MLX"] = "1"
    import mlx.core as mx
    import torch

    log("torch", torch.__version__, "mps", torch.backends.mps.is_available())
    from sglang.srt.hardware_backend.mlx.model_runner import MlxModelRunner

    t0 = time.time()
    runner = MlxModelRunner(
        model_path=MODEL,
        trust_remote_code=True,
        disable_radix_cache=True,
        mem_fraction_static=0.7,
    )
    runner.init_cache_pools(req_to_token_pool=None)
    log(f"sglang runner load {time.time()-t0:.1f}s active_mem={mx.get_active_memory()/1e9:.2f}GB")

    def prefill(rid, token_ids):
        return runner.prefill(
            req_id=rid,
            new_token_ids=list(token_ids),
            full_token_ids=list(token_ids),
            prefix_slot_ids=[],
            new_slot_ids=[],
            req_pool_idx=0,
        )

    # warmup + B=1 decode with graph-build vs eval split
    prefill("warm", ids)
    for _ in range(8):
        runner.decode_batch(["warm"])
    runner.remove_request("warm")

    t0 = time.time()
    prefill("r1", ids)
    log(f"sglang prefill({len(ids)} tok) {(time.time()-t0)*1000:.0f}ms")
    build_ms, eval_ms = [], []
    t0 = time.time()
    for _ in range(128):
        tb = time.time()
        pending = runner.decode_batch_start(["r1"])
        build_ms.append((time.time() - tb) * 1000)
        te = time.time()
        runner.eval_pending(pending)
        runner.decode_batch_finalize(pending)
        eval_ms.append((time.time() - te) * 1000)
    dt = time.time() - t0
    log(f"sglang B=1 decode 128 tok {dt:.2f}s tok_s={128/dt:.1f}")
    summarize("sglang B=1 graph-build", build_ms)
    summarize("sglang B=1 eval+finalize", eval_ms)
    runner.remove_request("r1")

    # long prompt prefill
    long_ids = (ids * 40)[:1024]
    t0 = time.time()
    prefill("long", long_ids)
    log(f"sglang prefill(1024 tok) {time.time()-t0:.2f}s")
    # decode at long context
    step_ms = []
    for _ in range(32):
        ts = time.time()
        runner.decode_batch(["long"])
        step_ms.append((time.time() - ts) * 1000)
    summarize("sglang B=1 decode@ctx~1050", step_ms)
    runner.remove_request("long")

    # B=4 decode
    rids = [f"b{i}" for i in range(4)]
    for rid in rids:
        prefill(rid, ids)
    for _ in range(4):
        runner.decode_batch(rids)
    build_ms, eval_ms = [], []
    t0 = time.time()
    for _ in range(64):
        tb = time.time()
        pending = runner.decode_batch_start(rids)
        build_ms.append((time.time() - tb) * 1000)
        te = time.time()
        runner.eval_pending(pending)
        runner.decode_batch_finalize(pending)
        eval_ms.append((time.time() - te) * 1000)
    dt = time.time() - t0
    log(f"sglang B=4 decode 64 steps {dt:.2f}s agg_tok_s={256/dt:.1f}")
    summarize("sglang B=4 graph-build", build_ms)
    summarize("sglang B=4 eval+finalize", eval_ms)
    for rid in rids:
        runner.remove_request(rid)
    runner.clear()
    gc.collect()
    mx.clear_cache()


def phase_micro():
    """Cost of the per-layer KV concatenate in _batched_decode."""
    import mlx.core as mx

    for seq in (256, 1024, 4096):
        for batch in (1, 4):
            # Qwen3-4B: 36 layers, 8 kv heads, head_dim 128, bf16
            ks = [
                mx.random.normal((1, 8, seq, 128)).astype(mx.bfloat16)
                for _ in range(36)
            ]
            mx.eval(*ks)
            # current path: per layer concatenate B slices along batch
            t0 = time.time()
            for _ in range(20):
                outs = []
                for k in ks:
                    parts = [k] * batch
                    outs.append(mx.concatenate(parts, axis=0))
                mx.eval(*outs)
            dt = (time.time() - t0) / 20 * 1000
            log(f"micro kv-concat seq={seq} B={batch}: {dt:.2f}ms/step (36 layers K only)")


def test_fifo_eviction_after_split_mlx_profile():
    try:
        import psutil

        log("free GB", psutil.virtual_memory().available / 1e9)
    except Exception:
        pass
    install_mlx()
    for model_name in MODELS:
        log("=== MODEL", model_name)
        ids = None
        for name, fn in [
            ("raw", lambda m=model_name: phase_raw(m)),
            ("sglang", lambda m=model_name: phase_sglang(ids, m)),
        ]:
            try:
                out = fn()
                if name == "raw":
                    ids = out
            except Exception:
                log(f"phase {name} {model_name} FAILED", traceback.format_exc()[-700:])
    try:
        phase_micro()
    except Exception:
        log("micro FAILED", traceback.format_exc()[-500:])
    log("done")
    emit()
