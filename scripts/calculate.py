"""Offline logical accounting. No NPU, SSH, installs, dynamic eval, or implicit peaks."""
import argparse,csv,json,math
from pathlib import Path
def num(x,name,integer=False,positive=False):
 if isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) or x<0 or (positive and x<=0) or (integer and int(x)!=x):raise ValueError(f"{name}: expected {'positive' if positive else 'nonnegative'} finite {'integer' if integer else 'number'}")
 return int(x) if integer else x
def work(c):
 p=c["params"];kind=c["kind"];parts={};flops=0;remote=None;algorithm=None
 def v(k,positive=True):return num(p[k],k,True,positive)
 def add(name,elements,size=1):parts[name]=num(elements,name)*num(size,name+"_size",positive=True)
 if kind=="prefill":
  from prefill import account
  return account(c)
 if kind=="generic":
  for row in p["components"]:
   name=row["name"]
   if name in parts:raise ValueError("duplicate component "+name)
   if ("bytes" in row)==("elements" in row):raise ValueError("component requires bytes OR elements")
   size=num(row["bytes"],name) if "bytes" in row else num(row["elements"],name)*num(row["bytes_per_element"],name,positive=True)
   parts[name]=size*num(row.get("accesses",1),name+"_accesses",True,True)
  flops=num(p.get("cube_flops",0),"cube_flops")
 elif kind=="gmm":
  if ("counts" in p)==("cumsum" in p):raise ValueError("provide counts OR cumsum")
  seq=[num(z,"GLIST",True) for z in p.get("counts",p.get("cumsum",[]))]
  if not seq:raise ValueError("empty GLIST")
  counts=seq if "counts" in p else [seq[0]]+[a-b for a,b in zip(seq[1:],seq)]
  if any(z<0 for z in counts):raise ValueError("cumsum must be monotonic")
  M=sum(counts);E=sum(z>0 for z in counts);K=v("K");N=v("N");sg=v("scale_group")
  if M>v("capacity") or M==0:raise ValueError("effective M must be positive and <= capacity")
  if K%sg or K%32 or N%32:raise ValueError("unaligned GMM packing/scale requires explicit physical model")
  add("X_FP8",M*K);add("active_W_FP4",E*K*N,.5);add("Y_BF16",M*N,2)
  add("scaleX_E8M0",M*(K//sg));add("active_scaleW_E8M0",E*N*(K//sg));add("GLIST_INT64",len(seq),8)
  flops=2*M*K*N
 elif kind=="gbsa":
  T=v("T");hq=v("Hq");hk=v("Hkv");dk=v("Dk");dv=v("Dv")
  lengths=[num(z,"selected_length",True) for z in p["selected_lengths"]]
  if len(lengths)!=T:raise ValueError("one selected length per query required")
  if hq%hk:raise ValueError("GQA head ratio must be integral")
  S=sum(lengths);ib=v("input_bytes");ob=v("output_bytes")
  add("Q",T*hq*dk,ib);add("O",T*hq*dv,ob);add("selected_K",S*hk*dk,ib);add("selected_V",S*hk*dv,ib)
  flops=2*hq*S*(dk+dv)
 elif kind=="li":
  T=v("T");hq=v("Hq");hk=v("Hkv");D=v("D")
  if p["k_read_model"]!="request_shared_logical" or not p.get("reuse_evidence"):raise ValueError("LI request-sharing definition and evidence required")
  lengths=[num(z,"request_k_length",True) for z in p["request_k_lengths"]];visible=[num(z,"visible_length",True) for z in p["visible_lengths"]]
  if not lengths or len(visible)!=T:raise ValueError("LI lengths incomplete")
  owners=[num(z,"query_request_id",True) for z in p["query_request_ids"]]
  if len(owners)!=T or any(z>=len(lengths) for z in owners):raise ValueError("LI query/request mapping incomplete")
  if any(z>lengths[o] for z,o in zip(visible,owners)):raise ValueError("query visible length exceeds its request")
  add("Q",T*hq*D,v("q_bytes"));add("logical_request_K",sum(lengths)*hk*D,v("k_bytes"))
  add("score_weights",T*hq,v("weight_bytes"));add("indices",T*v("topk"),v("index_bytes"))
  flops=2*hq*D*sum(visible)
 elif kind=="recurrent":
  B=v("B");T=v("T");hk=v("HK");hv=v("HV");K=v("K");V=v("V")
  if T<B or hv%hk:raise ValueError("invalid recurrent token/head contract")
  if v("initial_reads_per_request")!=1 or v("state_writes_per_token")!=1:raise ValueError("unsupported state contract; use generic")
  add("Q",T*hk*K,v("activation_bytes"));add("K",T*hk*K,v("activation_bytes"));add("V",T*hv*V,v("activation_bytes"))
  add("g_beta",2*T*hv,v("gate_bytes"));add("A_log_dt_bias",2*hv,4)
  add("initial_states",B*hv*K*V,v("state_bytes"));add("per_token_states",T*hv*K*V,v("state_bytes"));add("Y",T*hv*V,v("activation_bytes"))
 elif kind=="tgr":
  if p.get("need_backward") is not False:raise ValueError("only need_backward=false contract supported")
  M=v("M");C=v("C");H=v("H");R=v("R");D=C*H
  add("X",M*D,2);add("Wdown",R*D,2);add("Wup",D*R,2);add("Wgate",C*D,2);add("gamma",D,4);add("mixed",M*H,2);add("inject",M*C,2)
  flops=2*M*(D*R+R*D+D*C)
 elif kind in ["dispatch","combine"]:
  if p["transport_model"]!="per_expert_slot_verified":raise ValueError("verify transport path before applying per-slot model")
  m=p["route_slots"];rank=v("rank",False);n=len(m)
  if n<2 or rank>=n or any(len(row)!=n for row in m):raise ValueError("square route matrix/rank invalid")
  m=[[num(z,"route_slots",True) for z in row] for row in m]
  slot=v("width")+(v("scale_bytes_per_slot",False) if kind=="dispatch" else v("width"))
  tx=sum(m[rank][j] for j in range(n) if j!=rank)*slot;rx=sum(m[i][rank] for i in range(n) if i!=rank)*slot
  remote={"tx_bytes":tx,"rx_bytes":rx,"per_peer_tx_bytes":[m[rank][j]*slot if j!=rank else 0 for j in range(n)],"per_peer_rx_bytes":[m[i][rank]*slot if i!=rank else 0 for i in range(n)]}
 elif kind in ["allgather","reducescatter"]:
  if v("tp")!=2:raise ValueError("adapter validated only for symmetric TP2")
  D=v("local_rows")*v("width")*v("element_bytes");remote={"tx_bytes":D,"rx_bytes":D};algorithm=2*D
 else:raise ValueError("unsupported kind "+kind)
 return parts,flops,remote,algorithm
def calculate(c):
 if not c.get("id") or not c.get("evidence"):raise ValueError("id and nonempty workload evidence required")
 engine=c["engine"];kind=c["kind"];h=c.get("hardware",{})
 if engine not in ["cube","mixed","vector","communication"]:raise ValueError("unknown engine")
 if kind=="generic" and engine=="communication":raise ValueError("generic IO does not define remote traffic; use a verified communication adapter")
 expected={"gmm":"cube","gbsa":"cube","li":"cube","tgr":"mixed","recurrent":"vector","dispatch":"communication","combine":"communication","allgather":"communication","reducescatter":"communication"}
 if kind in expected and engine!=expected[kind]:raise ValueError("engine/adapter mismatch")
 parts,F,remote,algorithm=work(c)
 if engine in ["vector","communication"] and F:raise ValueError("non-Cube implementation cannot claim Cube FLOPs")
 t=c.get("duration_us")
 if t is not None:
  t=num(t,"duration_us",positive=True)
  m=c.get("measurement",{})
  if m.get("scope")!="complete_device_operation" or not m.get("statistic") or not m.get("protocol"):raise ValueError("duration requires complete-device scope, statistic and protocol")
 out={"id":c["id"],"kind":kind,"engine":engine,"logical_components_bytes":parts,"logical_bytes":sum(parts.values()) if parts else None,"effective_cube_flops":F if engine in ["cube","mixed"] else None,"duration_us":t,"logical_MBU_pct":None,"cube_MFU_pct":None,"communication_utilization_pct":None,"notes":[],"source_case":c}
 for key in ["hbm_GBps","cube_TFLOPS","communication_GBps"]:
  if key in h:
   num(h[key],key,positive=True)
   evidence={"hbm_GBps":"hbm_evidence","cube_TFLOPS":"cube_evidence","communication_GBps":"communication_evidence"}[key]
   if not h.get(evidence) or h.get("peak_status") not in ["confirmed","conditional"]:raise ValueError("peak requires evidence and confirmed/conditional status")
 if parts:
  D=sum(parts.values())
  out["effective_logical_GBps"]=D/(t*1000) if t else None
  out["theoretical_memory_us"]=D/(h["hbm_GBps"]*1000) if h.get("hbm_GBps") else None
  if t and out["theoretical_memory_us"] is not None:out["logical_MBU_pct"]=out["theoretical_memory_us"]/t*100
  out["notes"].append("Logical IO, not measured HBM traffic; workspace/repeated physical reads excluded unless listed.")
  if out["logical_MBU_pct"] is not None and out["logical_MBU_pct"]>100:out["notes"].append("Logical MBU exceeds100: retained, not a physical-HBM utilization claim.")
 if engine in ["cube","mixed"]:
  if h.get("cube_TFLOPS") and not h.get("cube_path"):raise ValueError("Cube peak requires matched dtype/execution path")
  out["effective_cube_TFLOPS"]=F/(t*1e6) if t else None
  out["theoretical_cube_us"]=F/(h["cube_TFLOPS"]*1e6) if h.get("cube_TFLOPS") else None
  if t and out["theoretical_cube_us"] is not None:out["cube_MFU_pct"]=out["theoretical_cube_us"]/t*100
  if not h.get("cube_TFLOPS"):out["notes"].append("Cube MFU N/A: matched Cube peak missing.")
 else:out["notes"].append("Cube MFU N/A: no Cube matmul in this implementation.")
 if remote is not None:
  out["remote_payload"]=remote;out["effective_remote_tx_GBps"]=remote["tx_bytes"]/(t*1000) if t else None
  out["algorithm_bytes"]=algorithm;out["algorithm_GBps"]=algorithm/(t*1000) if algorithm and t else None
  out["theoretical_payload_us"]=remote["tx_bytes"]/(h["communication_GBps"]*1000) if h.get("communication_GBps") else None
  if t and out["theoretical_payload_us"] is not None:out["communication_utilization_pct"]=out["theoretical_payload_us"]/t*100
  out["notes"].append("Logical remote payload excludes self/padding/protocol; Tx/Rx separate; normalization conditional on matching topology/direction.")
  if not h.get("communication_GBps"):out["notes"].append("Communication utilization N/A: matching endpoint peak unknown; HBM peak not substituted.")
 out["peak_status"]=h.get("peak_status","unknown")
 out["batch_per_dp"]=num(c["batch_per_dp"],"batch_per_dp",True,True) if "batch_per_dp" in c else None
 out["params_json"]=json.dumps(c["params"],ensure_ascii=False,separators=(",",":"))
 out["workload_evidence"]=c["evidence"]
 out["measurement_protocol"]=c.get("measurement",{}).get("protocol")
 for key in ["hbm_GBps","cube_TFLOPS","cube_path","communication_GBps"]:out[key]=h.get(key)
 out["remote_tx_bytes"]=remote["tx_bytes"] if remote else None
 out["remote_rx_bytes"]=remote["rx_bytes"] if remote else None
 if kind=="prefill":
  from prefill import extend
  extend(c,out)
 return out
def main():
 p=argparse.ArgumentParser();p.add_argument("--input",required=True);p.add_argument("--json-out",required=True);p.add_argument("--csv-out");a=p.parse_args()
 doc=json.loads(Path(a.input).read_text(encoding="utf-8-sig"));cases=doc["cases"]
 if not cases or len({c["id"] for c in cases})!=len(cases):raise ValueError("cases must be nonempty and IDs unique")
 rows=[calculate(c) for c in cases]
 path=Path(a.json_out);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps({"schema_version":1,"results":rows},ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
 if a.csv_out:
  keys=["id","kind","engine","batch_per_dp","logical_bytes","effective_cube_flops","duration_us","theoretical_memory_us","theoretical_cube_us","theoretical_payload_us","effective_logical_GBps","effective_cube_TFLOPS","effective_remote_tx_GBps","logical_MBU_pct","cube_MFU_pct","communication_utilization_pct","peak_status","hbm_GBps","cube_TFLOPS","cube_path","communication_GBps","remote_tx_bytes","remote_rx_bytes","algorithm_bytes","params_json","workload_evidence","measurement_protocol","notes"]
  keys.extend(["role","tokens","gm_scenario_bytes","gm_scenario_pct","dispatch_bytes","combine_bytes"])
  path=Path(a.csv_out);path.parent.mkdir(parents=True,exist_ok=True)
  with path.open("w",encoding="utf-8-sig",newline="") as f:
   w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
   for r in rows:w.writerow({k:("N/A" if r.get(k) is None else "; ".join(r[k]) if k=="notes" else r[k]) for k in keys})
 print(f"Calculated {len(rows)} cases; no hardware workloads launched.")
if __name__=="__main__":main()

