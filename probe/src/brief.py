"""short lines from the judge's output: % : each load, worst mixture, W, F, flow, near, volume, squeeze"""
import sys,json
for l in open(sys.argv[1]):
    d=json.loads(l); n=d.get('scene') or d.get('march')
    if 'single' not in d and 'flow' not in d: print('%-18s h %.1f'%(n,d['h']),d.get('cannot') or d.get('crash','march')[-200:]); continue
    p=lambda v: ' '.join('%.1f'%(100*x) for x in (v if isinstance(v,list) else [v])) if v is not None and v!=[] else '-'
    print('%-18s h %.1f'%(n,d['h']),'P',p(d.get('single')),'| mix',p(d.get('mix')),'| W',p(d.get('W')),'F',p(d.get('F')),'| flow %.1f near %.1f'%(100*max(d['flow']),100*max(d['near'] or [0])),'vol %.2f'%(100*d.get('vol',0)),'sq',p(max(d.get('squeeze',[0]))),'n',d['info']['unknowns'],d['info']['dropped'])
