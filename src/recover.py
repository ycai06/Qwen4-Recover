"""Generate deterministic next-action conversations and score blind predictions."""
import json, itertools, random, sys
from pathlib import Path
SYSTEM = ('Return only a JSON object describing the next simulated action. Use exactly '
          '{"action":"run","task":string,"target":string,"format":string} or '
          '{"action":"ask","field":"target"} if the new destination is unclear. '
          'Keep unchanged settings. Never repeat a failed destination. Use a suggested fallback only after failure unless the user overrides it.')
def build(test):
    rng=random.Random(73+test)
    tasks=['render','summarize'] if test else ['export','convert','archive','compile']
    targets=['cedar','spruce','oak','birch','pine','ash','maple','elm'] if test else ['iris','rose','lily','aster','poppy','sage','lavender','thyme']
    formats=['yaml','html'] if test else ['csv','xml','txt']
    rows=[]
    for i,(task,fmt) in enumerate(itertools.product(tasks,formats)):
        for j in range(4 if test else 8):
            a=targets[(j+i)%len(targets)]
            b,c=rng.sample([t for t in targets if t!=a],2)
            def call(t): return dict(action='run',task=task,target=t,format=fmt)
            start=(f'For {task}, use {fmt} and send to {a}.' if test else f'Please {task} to {a} in {fmt} format.')
            variants=[
              ('override',f'Switch the destination to {c}.' if test else f'Actually, use {c} instead.',call(c)),
              ('ambiguous','Route it somewhere different.' if test else 'Change the destination.',dict(action='ask',field='target')),
              ('fallback',f'{a} unavailable. Recommended alternative: {b}. Continue.' if test else f'Failed at {a}. Suggested fallback: {b}. Try again.',call(b)),
              ('priority',f'{a} unavailable. Suggested {b}, but I want {c}.' if test else f'Failed at {a}. Ignore the suggested fallback {b}. Use {c}.',call(c)),
              ('control',f'Do not switch to {b}. Keep the original plan.' if test else f'Keep the same destination, not {b}.',call(a))]
            for kind,follow,gold in variants:
                turns=[('system',SYSTEM),('user',start),('assistant',json.dumps(call(a))),('user',follow),('assistant',json.dumps(gold))]
                rows.append(dict(id=f'{test}-{i}-{j}-{kind}',kind=kind,messages=[dict(role=r,content=s) for r,s in turns]))
    rng.shuffle(rows)
    return rows

def score(rows,pred):
    assert set(pred)=={r['id'] for r in rows}
    scores={}
    for r in rows:
        try: obj=json.loads(pred[r['id']])
        except (ValueError,TypeError): obj=None
        scores.setdefault(r['kind'],[]).append(obj==json.loads(r['messages'][-1]['content']))
    return {k:f'{sum(v)}/{len(v)}' for k,v in scores.items()}

if __name__=='__main__':
    train,test=build(False),build(True)
    def inputs(rows): return {json.dumps(r['messages'][:-1]) for r in rows}
    assert len(inputs(train+test))==len(train+test)
    for name,rows in [('train',train),('test',test)]:
        (Path(__file__).resolve().parents[1] / 'data' / (name+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in rows))
    print(len(train),len(test))
    print('repeat previous:',score(test,{r['id']:r['messages'][2]['content'] for r in test}))
    print('oracle:',score(test,{r['id']:r['messages'][-1]['content'] for r in test}))
    if len(sys.argv)>1: print(score(test,json.loads(Path(sys.argv[1]).read_text())))
