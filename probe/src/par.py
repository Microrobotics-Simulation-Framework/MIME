import sys, subprocess, time
n, jobs, run, bad = (int(sys.argv[1]), list(sys.argv[2:]), [], 0)
while jobs or run:
    while jobs and len(run) < n:
        j = jobs.pop(0)
        run.append((j, subprocess.Popen([sys.executable, '-B'] + j.split())))
    time.sleep(1)
    for r in list(run):
        if r[1].poll() is not None:
            run.remove(r)
            bad = max(bad, abs(r[1].returncode))
            print('done', r[1].returncode, r[0], flush=True)
sys.exit(min(bad, 125))
