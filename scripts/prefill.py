"""Fixed Qwen TP2/DP2/EP4 case study. Explicit opt-in, never infer from a name."""
from math import isfinite

ROLES = ['mega','union','qli','moe_tgr','gdn_tgr','chunk32','mxmm','bfmm','conv','rs']
ENGINES = ['mixed','mixed','mixed','mixed','mixed','mixed','cube','cube','vector','communication']

def account(c):
    p = c['params']
    role = p['role']
    if p.get('signature') != 'qwen-c8-tp2-dp2-ep4-balanced-v2' or c['engine'] != ENGINES[ROLES.index(role)]:
        raise ValueError('verify signature and engine')
    t = p['tokens']
    if type(t) is not int or t not in (256,512,1024,2048,4096):
        raise ValueError('unsupported token shape')
    h = t//2
    a = 2560*1280+640*2560
    if role=='mega':
        return dict(activation=10240*h,router=80*h,weights_scales=128*a*17//32,metadata=25168),20*h*a,None,None
    if role=='union':
        u = p.get('union_groups_mean')
        parts={}
        if u is not None:
            if type(u) not in (float,int) or not isfinite(u) or not 512<=u<=4104:
                raise ValueError('invalid full-topk union scenario')
            parts=dict(qo=t*12288,kv=t//8*4096*u)
        return parts,12288*(2048*t+6*(t//4)),None,None
    if role=='qli':
        l=p['prefix_tokens']
        if type(l) is not int or l<2048 or l%4:
            raise ValueError('expected aligned long prefix')
        return dict(query_outputs=t*2592,compressed_k=132*((l+t)//4),meta=5232),1024*sum((l+i)//4 for i in range(1,t+1)),None,None
    if role.endswith('_tgr'):
        return dict(io=25608*h,weights=13230080),2*h*(2*10240*320+4*10240),None,None
    if role=='chunk32':
        return dict(qkvo=16384*t,gates_aux=336*t,state=1572864,indices=8*(2+t//16)),24*t*(6*128**2+10*32*128),None,None
    if role=='mxmm':
        return dict(mx_inputs=(t+8192)*2560*33//32,output=2*t*8192),2*t*2560*8192,None,None
    if role=='bfmm':
        return dict(inputs=2*(t+2560)*3072,output=2*t*2560),2*t*3072*2560,None,None
    if role=='conv':
        return dict(io=20480*t,history_weights=102400,controls=13),0,None,None
    b=h*5120
    return {},0,dict(tx_bytes=b,rx_bytes=b),b

def extend(c,r):
    p=c['params']
    r['role']=p['role']
    r['tokens']=p['tokens']
    r['notes'].append('Conditional Qwen scenario. Verify shapes, route, dtype, prefix, auxiliary outputs and source.')
    if p['role']=='union':
        r['notes'].append('Missing union_count: MBU N/A.' if not r['logical_bytes'] else 'Union IO scenario, not physical traffic.')
    if p['role']!='mega':
        return
    h=p['tokens']//2
    gm=r['logical_bytes']+2*h*10*(2640+2560+660+5120)
    r['gm_scenario_bytes']=gm
    t=r['duration_us']
    bw=r.get('hbm_GBps')
    if t and bw:
        r['gm_scenario_pct']=gm/(10*t*bw)
    r['notes'].append('GM scenario assumes one write/read per intermediate. Tx requires MTE, BF16 return and explicit mode.')
    if p.get('dedup_mode') is None:
        return
    mode=p['dedup_mode']
    if type(mode)!=int or mode not in range(4) or p.get('return_mode')!='MTE_BF16' or type(p.get('weights_prefetch'))!=bool:
        raise ValueError('explicit MTE_BF16 return, prefetch bool and dedup_mode 0..3 required')
    x=(3*h if mode&2 else h*10*3//4)*(2656+64*int(bool(mode&1 or p['weights_prefetch'])))
    y=(3*h if mode&1 else h*10*3//4)*5120
    r.update(dispatch_bytes=x,combine_bytes=y,remote_tx_bytes=x+y)
    if t:
        r['effective_remote_tx_GBps']=(x+y)/(1000*t)
    if r['communication_GBps']:
        r['theoretical_payload_us']=(x+y)/(1000*r['communication_GBps'])
        if t:
            r['communication_utilization_pct']=100*r['theoretical_payload_us']/t
