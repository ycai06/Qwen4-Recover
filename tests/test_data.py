import unittest,json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
from recover import build,score

class Dataset(unittest.TestCase):
    def test_snapshots(self):
        for name,flag,size in [('train',False,480),('test',True,80)]:
            rows=build(flag)
            self.assertEqual(rows,[json.loads(x) for x in (root/'data'/f'{name}.jsonl').read_text().splitlines()])
            self.assertEqual(len(set(r['id'] for r in rows)),size)
            self.assertEqual(len(set(json.dumps(r['messages'][:-1]) for r in rows)),size)
    def test_actions(self):
        for r in build(False)+build(True):
            a,b=[json.loads(m['content']) for m in r['messages'] if m['role']=='assistant']
            if r['kind']=='ambiguous':
                self.assertEqual(b,dict(action='ask',field='target'))
            else:
                self.assertEqual(a==b,r['kind']=='control')
                self.assertEqual(dict(a,target=b['target']),b)
    def test_score(self):
        rows=build(True)
        self.assertEqual(set(score(rows,{r['id']:'bad' for r in rows}).values()),{'0/16'})
