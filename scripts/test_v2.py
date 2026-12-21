import csv,json,tempfile,unittest
from pathlib import Path
from calculate import calculate
from profile_ops import run
from report import render
from xml.etree import ElementTree

class V2(unittest.TestCase):
    def setUp(self):
        data=Path(__file__).resolve().parents[1]/'assets/prefill-token4096-cases.json'
        self.cases=json.loads(data.read_text(encoding='utf8'))['cases']
    def test_work(self):
        rows=list(map(calculate,self.cases))
        self.assertEqual([r['logical_bytes'] for r in rows],[355394128,None,14812272,65675264,65675264,70060048,99549184,61865984,83988493,None])
        self.assertEqual(rows[0]['effective_cube_flops'],201326592000)
        self.assertEqual(rows[0]['gm_scenario_bytes'],805134928)
        self.assertIsNone(rows[0]['remote_tx_bytes'])
        self.assertIsNone(rows[8]['cube_MFU_pct'])
        self.assertEqual(rows[9]['remote_tx_bytes'],10485760)
    def test_modes(self):
        c=self.cases[0]
        for mode,b in enumerate([119439360,73236480,94961664,48168960]):
            c['params'].update(dedup_mode=mode,weights_prefetch=False,return_mode='MTE_BF16')
            self.assertEqual(calculate(c)['remote_tx_bytes'],b)
            self.assertIsNone(calculate(c)['communication_utilization_pct'])
        c['params']['return_mode']='unknown'
        with self.assertRaises(ValueError):calculate(c)
    def test_union(self):
        c=self.cases[1]
        c['params']['union_groups_mean']=512
        self.assertEqual(calculate(c)['logical_bytes'],1124073472)
        c['params']['union_groups_mean']=4104
        self.assertGreater(calculate(c)['logical_MBU_pct'],100)
    def test_signature(self):
        c=self.cases[2]
        c['params']['signature']='unknown'
        with self.assertRaises(ValueError):calculate(c)
    def test_timeline(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x.csv'
            p.write_text('x,rank,step,role,Name,Duration(us),Start Time(us),sync_id,aic_mac_ratio\n'+
                '4,0,0,R,K,12,100,A,0.5\n4,1,0,R,K,2,110,A,0.6\n4,1,1,R,K,1,300,A,0.3\n4,0,2,R,K,12,100,A,0.5\n4,1,2,R,K,2,310,A,0.6\n')
            run(p,p.parent,{'0','1'},20)
            with (p.parent/'rank_skew.csv').open(encoding='utf-8-sig') as f:r=list(csv.DictReader(f))
            self.assertEqual([i['status'] for i in r],['matched','missing_or_duplicate','outside_window'])
            self.assertEqual(float(r[0]['end_span_us']),0)
    def test_export(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'data.json'
            p.write_text(json.dumps(dict(results=list(map(calculate,self.cases)))),encoding='utf8')
            render(p,p.parent)
            ElementTree.parse(p.parent/'tokens_cube_MFU_pct.svg')

if __name__=='__main__':unittest.main()
