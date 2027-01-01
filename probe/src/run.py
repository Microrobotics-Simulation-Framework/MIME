"""run.py: THE command. One scene (the sheet's format) in, one json out; told, free and soft scenes.
python run.py SCENE.json[:NAME] --point FLAGSHIP|HARD --dt .05 [--H .25] [--rule plain|two] [--passes 2] [--T 1.] --out out.json [--at points.json: a list of [x, y]]
json: t (ends of the steps); told: F (what each body puts into the water at the step's end: x, y, torque, body by body);
free: q, V (places and speeds), gap, halved; soft: P (mean over the step), drive, V, c, W, gap, halved; flow (with --at): speeds [u, v] of the flow at the points at each step's end, bodies included; always book (energy, step by step: E = E_water + E_rigid + E_matter + stored; loss = the water's, over the step; work = put in from outside), alarm (loss summed again)."""
import sys, json
def main():
    f, _, n = sys.argv[1].partition(':'); d = json.load(open(f)); d = d.get('scenes', d); d = d[n] if n else d; drop = lambda k: [a for i, a in enumerate(sys.argv) if a != k and (i == 0 or sys.argv[i-1] != k)]
    if 'rest' in d: import soft as m; sys.argv = drop('--point') if '--rule' not in sys.argv else sys.exit('STOP soft: plain rule only')
    elif d['move']['kind'] == 'free': import free as m; sys.exit('STOP free: plain rule only') if 'two' in sys.argv else None; sys.argv = drop('--rule')
    else: import march as m
    m.main()
if __name__ == '__main__': main()
