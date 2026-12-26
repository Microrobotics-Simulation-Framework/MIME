r5lck-b-corner-0	mkdir -p out && python t1v.py corner 1 0 128 3 12
r5lck-b-corner-1e4	mkdir -p out && python t1v.py corner 1 1e4 128 3 12
r5lck-b-rbox-0	mkdir -p out && python t1v.py rbox 1 0 128 3 12
r5lck-b-rbox-1e4	mkdir -p out && python t1v.py rbox 1 1e4 128 3 12
r5lck-b-disc-1e4	mkdir -p out && python t1v.py disc 1 1e4 128 3 12
r5lck-b-shift-0	mkdir -p out && python t1v.py shift 1 0 128 3 12
r5lck-b-shift-1e4	mkdir -p out && python t1v.py shift 1 1e4 128 3 12
r5lck-b-gapbox-0	mkdir -p out && python t1v.py gapbox 1 0 128 3 12
r5lck-b-gapbox-1e4	mkdir -p out && python t1v.py gapbox 1 1e4 128 3 12
r5lck-b-slidebox-0	mkdir -p out && python t1v.py slidebox 1 0 128 3 12
r5lck-b-slidebox-1e4	mkdir -p out && python t1v.py slidebox 1 1e4 128 3 12
r5lck-t-corner-0	mkdir -p out && python t1v.py corner 1 0 128 3 12 two=pair
r5lck-t-rbox-0	mkdir -p out && python t1v.py rbox 1 0 128 3 12 two=pair
r5lck-t-gapbox-0	mkdir -p out && python t1v.py gapbox 1 0 128 3 12 two=pair
r5lck-t-slidebox-1e4	mkdir -p out && python t1v.py slidebox 1 1e4 128 3 12 two=pair
r5lck-t-two-1e4	mkdir -p out && python t1v.py two 1 1e4 128 3 12 two=pair
r5lck-t-twob-1e4	mkdir -p out && python t1v.py twob 1 1e4 128 3 12 two=pair
r5lck-hard	mkdir -p out && python t1v.py gapbox 1 1e4 128 3 12 hard
