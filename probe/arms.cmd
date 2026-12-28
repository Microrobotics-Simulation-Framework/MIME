r6bld-v1	for w in 1 2 4; do python cmp.py mid$w.json 1 0 200 "(8,6,6)" quick 1 "dict(workers=$w)"; done; python cmp.py plain4.json 1 0 200 "(8,6,6)" plain 1
r6bld-v2	python keep.py keep.json
