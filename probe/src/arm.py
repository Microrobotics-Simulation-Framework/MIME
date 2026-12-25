"""Runs a list of cases of model.run and writes one JSON line each to out/res.jsonl."""
import sys, json, os, traceback
import model

def main():
    n = int(sys.argv[1]); gap = float(sys.argv[2]); lams = [float(v) for v in sys.argv[3].split(",")]
    kw = {}
    for t in sys.argv[4:]:
        k, v = t.split("=")
        kw[k] = (v == "1") if k in ("plant", "lapack", "two", "side") else (float(v) if k in ("sigma", "fx", "kap") else v)
    os.makedirs("out", exist_ok=True)
    with open("out/res.jsonl", "a") as f:
        for lam in lams:
            try:
                o = model.run(n=n, lam=lam, gap=gap, **kw)
            except Exception as ex:
                o = dict(n=n, lam=lam, gap=gap, error=traceback.format_exc()[-800:], **{k: str(v) for k, v in kw.items()})
            f.write(json.dumps(o) + "\n"); f.flush()
            print(json.dumps(o), flush=True)

main()
