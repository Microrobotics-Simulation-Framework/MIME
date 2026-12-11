"""rt: the run context that the round-1 drivers kept as script globals. JOB (the job's dict), put (one JSON record a line),
EXACT (the exact-status flag Geo reads), BCO (the constraint scale). start() fills them in place, so every layer that imported
them sees the run's values."""
import json, time, resource

JOB = {}
SKIN = {}               # int3 (lead89, F0): the current build's skin margins against wl86's two lines (declared.check_cells), in every record
OVERRIDE = {}           # int (lead87): the current build's named departures from the registry (engine.declared.set_override)
EXACT = [False]
BCO = [1.0]
_S = dict(fh=None, T0=time.time(), echo=True)


def start(job, out_path=None, echo=True):
    """begin a run: job is a dict or a path to a JSON file; out_path receives the records (None: print only)"""
    JOB.clear(); JOB.update(job if isinstance(job, dict) else json.load(open(job)))
    if _S['fh'] is not None:
        _S['fh'].close()
    _S['fh'] = open(out_path, 'w') if out_path else None; _S['T0'] = time.time(); _S['echo'] = echo
    EXACT[0] = False; BCO[0] = 1.0; OVERRIDE.clear(); SKIN.clear()


def put(**k):
    k['t'] = round(time.time() - _S['T0'], 1); k['tag'] = JOB.get('tag')
    if OVERRIDE:                                   # int (lead87): a comparison arm's named departures, in every record
        k['override'] = dict(OVERRIDE)
    if SKIN:                                       # int3 (F0, 11 Dec): the skin is NOT ENFORCED, and every record says so
        k['skin'] = dict(SKIN)
    k['rss_gb'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576, 2)
    s = json.dumps(k, default=float)
    if _S['fh'] is not None:
        _S['fh'].write(s + '\n'); _S['fh'].flush()
    if _S['echo']:
        print(s[:900], flush=True)
