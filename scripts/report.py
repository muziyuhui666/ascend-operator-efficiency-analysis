"""Read calculate.py JSON and export tables and per-metric SVGs."""
from pathlib import Path
import json,html,argparse,collections,csv
def render(source,out,excel=False):
    rows=json.loads(source.read_text(encoding='utf-8-sig'))['results']
    out.mkdir(exist_ok=True,parents=True)
    cols=['id','kind','role','tokens','batch_per_dp','duration_us','theoretical_memory_us','theoretical_cube_us','logical_MBU_pct','gm_scenario_pct','cube_MFU_pct','effective_remote_tx_GBps','communication_utilization_pct','peak_status','workload_evidence','params_json','notes']
    def safe(v):
        if isinstance(v,list):return ' | '.join(v)
        if isinstance(v,str) and v.lstrip().startswith(('=','+','-','@')):return "'"+v
        return v
    table=[cols]+[[safe(r.get(k)) for k in cols] for r in rows]
    with (out/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows(table)
    tag='SYNTHETIC / ' if any('Synthetic' in str(r.get('workload_evidence')) for r in rows) else ''
    for axis in ('tokens','batch_per_dp'):
        for metric in cols[5:13]:
            series=collections.defaultdict(dict)
            for r in rows:
                x=r.get(axis)
                if x is None:continue
                name=r['source_case'].get('series') or r.get('role') or r['id']
                if x in series[name]:raise ValueError('duplicate point: use a unique series for each protocol')
                series[name][x]=r.get(metric)
            series={n:d for n,d in series.items() if any(y is not None for y in d.values())}
            if not series:continue
            svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="{80+230*len(series)}" font-family="Arial" fill="#183756"><rect width="100%" height="100%" fill="white"/><text x="35" y="37" font-size="23">{tag}{metric} / {axis} · see summary for assumptions</text>']
            for j,(n,d) in enumerate(series.items()):
                y0=264+230*j
                svg.append(f'<text x="32" y="{y0-165}" font-size="18">{html.escape(n)}</text>')
                peak=max(y or 0 for y in d.values()) or 1
                for z in range(3):
                    y=y0-70*z
                    svg.append(f'<path d="M110 {y}h930" stroke="#dbe6ee"/><text x="12" y="{y+5}">{peak*z/2:.4g}</text>')
                prev=None
                for i,(x,v) in enumerate(sorted(d.items())):
                    X=110+920*(x-min(d))/max(1,max(d)-min(d))
                    if len(d)<=8 or x in (min(d),max(d)) or x%20==0 and max(d)-x>3:
                        svg.append(f'<text x="{X}" y="{y0+20}" text-anchor="middle">{x}</text>')
                    if v is None:
                        prev=None
                        continue
                    Y=y0-140*v/peak
                    if prev:svg.append(f'<path d="M{prev} L{X} {Y}" stroke="#147778" stroke-width="2.4"/>')
                    svg.append(f'<circle cx="{X}" cy="{Y}" r="3" fill="#147778"><title>{x} / {v:.5g}</title></circle>')
                    prev=f'{X} {Y}'
            (out/f'{axis}_{metric}.svg').write_text(''.join(svg)+'</svg>',encoding='utf8')
    if excel:
        from openpyxl import Workbook
        from openpyxl.styles import PatternFill,Font
        from openpyxl.utils import get_column_letter
        w=Workbook()
        s=w.active
        s.title='Efficiency'
        for row in table:s.append(row)
        for cell in s[1]:
            cell.fill=PatternFill('solid',fgColor='183756')
            cell.font=Font(color='FFFFFF',bold=True)
            s.column_dimensions[get_column_letter(cell.column)].width=max(19,len(cell.value)+5)
        s.freeze_panes='D2'
        s.auto_filter.ref=s.dimensions
        w.save(out/'summary.xlsx')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--xlsx',action='store_true')
    a=p.parse_args()
    render(a.source,a.out,a.xlsx)
