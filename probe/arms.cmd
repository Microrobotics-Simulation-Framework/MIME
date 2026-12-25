s-H0-10	python sol3.py o64.json sweep 10 H0 f64 gen > log64.txt 2>&1 ; python sol3.py o32.json sweep 10 H0 f32 gen > log32.txt 2>&1 ; tail -3 log64.txt log32.txt
s-H0-1	python sol3.py o64.json sweep 1 H0 f64 gen > log64.txt 2>&1 ; python sol3.py o32.json sweep 1 H0 f32 gen > log32.txt 2>&1 ; tail -3 log64.txt log32.txt
s-H0-1e-2	python sol3.py o64.json sweep 1e-2 H0 f64 gen > log64.txt 2>&1 ; python sol3.py o32.json sweep 1e-2 H0 f32 gen > log32.txt 2>&1 ; tail -3 log64.txt log32.txt
s-H0-1e-4	python sol3.py o64.json sweep 1e-4 H0 f64 gen > log64.txt 2>&1 ; python sol3.py o32.json sweep 1e-4 H0 f32 gen > log32.txt 2>&1 ; tail -3 log64.txt log32.txt
s-H0-1e-6	python sol3.py o64.json sweep 1e-6 H0 f64 gen > log64.txt 2>&1 ; python sol3.py o32.json sweep 1e-6 H0 f32 gen > log32.txt 2>&1 ; tail -3 log64.txt log32.txt
s-H0-1e-9	python sol3.py o64.json sweep 1e-9 H0 f64 gen > log64.txt 2>&1 ; python sol3.py o32.json sweep 1e-9 H0 f32 gen > log32.txt 2>&1 ; tail -3 log64.txt log32.txt
s-H0-1e-12	python sol3.py o64.json sweep 1e-12 H0 f64 gen > log64.txt 2>&1 ; python sol3.py o32.json sweep 1e-12 H0 f32 gen > log32.txt 2>&1 ; tail -3 log64.txt log32.txt
s-H0-0	python sol3.py o64.json sweep 0 H0 f64 gen > log64.txt 2>&1 ; python sol3.py o32.json sweep 0 H0 f32 gen > log32.txt 2>&1 ; tail -3 log64.txt log32.txt
s-H1-10	python sol3.py o64.json sweep 10 H1 f64 gen > log64.txt 2>&1 ; python sol3.py o32.json sweep 10 H1 f32 gen > log32.txt 2>&1 ; tail -3 log64.txt log32.txt
s-H1-1	python sol3.py o64.json sweep 1 H1 f64 gen > log64.txt 2>&1 ; python sol3.py o32.json sweep 1 H1 f32 gen > log32.txt 2>&1 ; tail -3 log64.txt log32.txt
s-H1-1e-2	python sol3.py o64.json sweep 1e-2 H1 f64 gen > log64.txt 2>&1 ; python sol3.py o32.json sweep 1e-2 H1 f32 gen > log32.txt 2>&1 ; tail -3 log64.txt log32.txt
s-H1-1e-4	python sol3.py o64.json sweep 1e-4 H1 f64 gen > log64.txt 2>&1 ; python sol3.py o32.json sweep 1e-4 H1 f32 gen > log32.txt 2>&1 ; tail -3 log64.txt log32.txt
s-H1-1e-6	python sol3.py o64.json sweep 1e-6 H1 f64 gen > log64.txt 2>&1 ; python sol3.py o32.json sweep 1e-6 H1 f32 gen > log32.txt 2>&1 ; tail -3 log64.txt log32.txt
s-H1-1e-9	python sol3.py o64.json sweep 1e-9 H1 f64 gen > log64.txt 2>&1 ; python sol3.py o32.json sweep 1e-9 H1 f32 gen > log32.txt 2>&1 ; tail -3 log64.txt log32.txt
s-H1-1e-12	python sol3.py o64.json sweep 1e-12 H1 f64 gen > log64.txt 2>&1 ; python sol3.py o32.json sweep 1e-12 H1 f32 gen > log32.txt 2>&1 ; tail -3 log64.txt log32.txt
s-H1-0	python sol3.py o64.json sweep 0 H1 f64 gen > log64.txt 2>&1 ; python sol3.py o32.json sweep 0 H1 f32 gen > log32.txt 2>&1 ; tail -3 log64.txt log32.txt
s-V0-1	python sol3.py o64.json sweep 1 V0 f64 gen > log64.txt 2>&1 ; python sol3.py o32.json sweep 1 V0 f32 gen > log32.txt 2>&1 ; tail -3 log64.txt log32.txt
s-V0-1e-4	python sol3.py o64.json sweep 1e-4 V0 f64 gen > log64.txt 2>&1 ; python sol3.py o32.json sweep 1e-4 V0 f32 gen > log32.txt 2>&1 ; tail -3 log64.txt log32.txt
s-V0-1e-9	python sol3.py o64.json sweep 1e-9 V0 f64 gen > log64.txt 2>&1 ; python sol3.py o32.json sweep 1e-9 V0 f32 gen > log32.txt 2>&1 ; tail -3 log64.txt log32.txt
s-V0-0	python sol3.py o64.json sweep 0 V0 f64 gen > log64.txt 2>&1 ; python sol3.py o32.json sweep 0 V0 f32 gen > log32.txt 2>&1 ; tail -3 log64.txt log32.txt
s-V1-1	python sol3.py o64.json sweep 1 V1 f64 gen > log64.txt 2>&1 ; python sol3.py o32.json sweep 1 V1 f32 gen > log32.txt 2>&1 ; tail -3 log64.txt log32.txt
s-V1-1e-4	python sol3.py o64.json sweep 1e-4 V1 f64 gen > log64.txt 2>&1 ; python sol3.py o32.json sweep 1e-4 V1 f32 gen > log32.txt 2>&1 ; tail -3 log64.txt log32.txt
s-V1-0	python sol3.py o64.json sweep 0 V1 f64 gen > log64.txt 2>&1 ; python sol3.py o32.json sweep 0 V1 f32 gen > log32.txt 2>&1 ; tail -3 log64.txt log32.txt
ax-x	python sol3.py o_1.json sweep 1 H0 f64 x > log_1.txt 2>&1 ; python sol3.py o_1e-4.json sweep 1e-4 H0 f64 x > log_1e-4.txt 2>&1 ; python sol3.py o_0.json sweep 0 H0 f64 x > log_0.txt 2>&1 ; tail -2 log_*.txt
ax-y	python sol3.py o_1.json sweep 1 H0 f64 y > log_1.txt 2>&1 ; python sol3.py o_1e-4.json sweep 1e-4 H0 f64 y > log_1e-4.txt 2>&1 ; python sol3.py o_0.json sweep 0 H0 f64 y > log_0.txt 2>&1 ; tail -2 log_*.txt
ax-z	python sol3.py o_1.json sweep 1 H0 f64 z > log_1.txt 2>&1 ; python sol3.py o_1e-4.json sweep 1e-4 H0 f64 z > log_1e-4.txt 2>&1 ; python sol3.py o_0.json sweep 0 H0 f64 z > log_0.txt 2>&1 ; tail -2 log_*.txt
ax-ymid	python sol3.py o_1.json sweep 1 H0 f64 ymid > log_1.txt 2>&1 ; python sol3.py o_1e-4.json sweep 1e-4 H0 f64 ymid > log_1e-4.txt 2>&1 ; python sol3.py o_0.json sweep 0 H0 f64 ymid > log_0.txt 2>&1 ; tail -2 log_*.txt
bend	python sol3.py o.json bend 0.3333333333333333 > log.txt 2>&1 ; tail -5 log.txt
ref-body	python sol3.py o.json ref > log.txt 2>&1 ; tail -5 log.txt
ref-node	python ctl3.py o.json ref > log.txt 2>&1 ; tail -5 log.txt
ctl-1e-2	python ctl3.py o.json spin 1e-2 > log.txt 2>&1 ; tail -5 log.txt
ctl-1e-4	python ctl3.py o.json spin 1e-4 > log.txt 2>&1 ; tail -5 log.txt
ctl-1e-6	python ctl3.py o.json spin 1e-6 > log.txt 2>&1 ; tail -5 log.txt
