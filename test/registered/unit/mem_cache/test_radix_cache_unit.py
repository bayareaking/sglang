import os,subprocess,time,json,urllib.request
_R=[]
def log(*a):
 m=" ".join(str(x) for x in a); _R.append(m)
def test_fifo_eviction_after_split():
 ollama="/opt/homebrew/bin/ollama"
 log("version",subprocess.run([ollama,"--version"],capture_output=True,text=True).stdout.strip())
 log("list",subprocess.run([ollama,"list"],capture_output=True,text=True).stdout.replace("\n",";"))
 try: urllib.request.urlopen("http://127.0.0.1:11434/api/version",timeout=3); log("server up")
 except Exception:
  subprocess.Popen([ollama,"serve"],stdout=open(os.path.expanduser("~/.local/ollama-serve.log"),"w"),stderr=subprocess.STDOUT,start_new_session=True)
  time.sleep(5); log("server started")
 body=json.dumps({"model":"qwen2.5-coder:14b","prompt":"Write Python fibonacci iterative, only code.","stream":False,"options":{"num_predict":100}}).encode()
 t0=time.time(); resp=json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:11434/api/generate",data=body,headers={"Content-Type":"application/json"}),timeout=600).read())
 ec=resp.get("eval_count",0); ed=resp.get("eval_duration",0)/1e9
 log(f"wall={time.time()-t0:.1f}s eval_count={ec} tok_s={ec/ed if ed else 0:.1f} prompt_eval={resp.get('prompt_eval_count')}")
 log("ps",subprocess.run([ollama,"ps"],capture_output=True,text=True).stdout.replace("\n",";"))
 blob=" || ".join(_R)
 for i in range(0,len(blob),900): print(f"::warning title=OLL2-{i//900}::{blob[i:i+900].replace('%','%25')}",flush=True)
