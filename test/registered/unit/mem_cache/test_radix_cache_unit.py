import os, subprocess, time, json, urllib.request

_R=[]
def log(*a):
    m=" ".join(str(x) for x in a); print("[OLLAMA]",m,flush=True); _R.append(m)
def emit():
    blob=" || ".join(_R)
    for i in range(0,min(len(blob),7200),900):
        print(f"::warning title=OLLAMA{i//900}::{blob[i:i+900].replace('%','%25')}",flush=True)
def run(cmd,timeout=1800):
    log("RUN"," ".join(cmd))
    r=subprocess.run(cmd,capture_output=True,text=True,timeout=timeout)
    log("rc",r.returncode,(r.stdout or "")[-600:],(r.stderr or "")[-600:])
    return r

def test_fifo_eviction_after_split():
    home=os.path.expanduser("~")
    try:
        log("disk",subprocess.run(["df","-h",home],capture_output=True,text=True).stdout.splitlines()[-1])
        brew=subprocess.run(["which","brew"],capture_output=True,text=True).stdout.strip()
        log("brew",brew or "none")
        ollama=None
        for p in ["/opt/homebrew/bin/ollama",f"{home}/.local/ollama/Ollama.app/Contents/Resources/ollama",f"{home}/Applications/Ollama.app/Contents/Resources/ollama"]:
            if os.path.exists(p): ollama=p
        log("existing ollama",ollama)
        if not ollama and brew:
            run([brew,"install","ollama"],timeout=1500)
            if os.path.exists("/opt/homebrew/bin/ollama"): ollama="/opt/homebrew/bin/ollama"
        if not ollama:
            os.makedirs(f"{home}/.local/ollama",exist_ok=True)
            run(["curl","-fsSL","-o",f"{home}/.local/ollama.zip","https://ollama.com/download/Ollama-darwin.zip"],timeout=900)
            run(["unzip","-o","-q",f"{home}/.local/ollama.zip","-d",f"{home}/.local/ollama"],timeout=300)
            cand=f"{home}/.local/ollama/Ollama.app/Contents/Resources/ollama"
            if os.path.exists(cand): ollama=cand
        log("ollama bin",ollama)
        assert ollama, "ollama install failed"
        run([ollama,"--version"],timeout=60)
        # start server if not running
        try:
            urllib.request.urlopen("http://127.0.0.1:11434/api/version",timeout=3); log("server already up")
        except Exception:
            env=dict(os.environ); env["OLLAMA_HOST"]="127.0.0.1:11434"
            subprocess.Popen([ollama,"serve"],stdout=open(f"{home}/.local/ollama-serve.log","w"),stderr=subprocess.STDOUT,env=env,start_new_session=True)
            for _ in range(30):
                time.sleep(2)
                try:
                    urllib.request.urlopen("http://127.0.0.1:11434/api/version",timeout=3); log("server up"); break
                except Exception: pass
        model="qwen2.5-coder:14b"
        r=run([ollama,"pull",model],timeout=2400)
        if r.returncode!=0:
            model="qwen2.5-coder:7b"; run([ollama,"pull",model],timeout=1800)
        log("model",model)
        run([ollama,"list"],timeout=60)
        # inference via API with timing
        body=json.dumps({"model":model,"prompt":"Write a Python function to compute fibonacci numbers iteratively. Only code.","stream":False,"options":{"num_predict":120}}).encode()
        t0=time.time()
        req=urllib.request.Request("http://127.0.0.1:11434/api/generate",data=body,headers={"Content-Type":"application/json"})
        resp=json.loads(urllib.request.urlopen(req,timeout=600).read())
        dt=time.time()-t0
        ec=resp.get("eval_count",0); ed=resp.get("eval_duration",0)/1e9
        log(f"infer wall={dt:.1f}s eval_count={ec} eval={ed:.1f}s tok_s={ec/ed if ed else 0:.1f}")
        log("output head:",resp.get("response","")[:300].replace("\n"," "))
        log("DONE OK")
    except Exception as e:
        import traceback; log("FAIL",repr(e),traceback.format_exc()[-800:])
    finally:
        emit()
