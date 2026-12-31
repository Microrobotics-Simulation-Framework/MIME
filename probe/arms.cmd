r10stp-2-mdgF	mkdir -p out ; timeout 50m python mb.py disc-glide FLAGSHIP dt=.05 th=.875 mm=2 ; timeout 50m python mb.py disc-glide FLAGSHIP dt=.025 th=.875 mm=2 ; true
r10stp-2-mdgH	mkdir -p out ; timeout 50m python mb.py disc-glide HARD dt=.05 th=.875 mm=2 ; timeout 50m python mb.py disc-glide HARD dt=.025 th=.875 mm=2 ; true
r10stp-2-mthrA	mkdir -p out ; timeout 50m python mb.py three FLAGSHIP dt=.05 th=.875 mm=2 ; timeout 50m python mb.py strand FLAGSHIP dt=.05 th=.875 mm=2 ; true
r10stp-2-mthrB	mkdir -p out ; timeout 50m python mb.py three FLAGSHIP dt=.025 th=.875 mm=2 ; true
r10stp-2-mstrB	mkdir -p out ; timeout 50m python mb.py strand FLAGSHIP dt=.025 th=.875 mm=2 ; true
r10stp-2-mfac	mkdir -p out ; timeout 50m python mb.py faces FLAGSHIP dt=.05 th=.875 mm=2 ; timeout 50m python mb.py faces FLAGSHIP dt=.025 th=.875 mm=2 ; timeout 50m python mb.py box-glide HARD dt=.05 th=.875 mm=2 ; timeout 50m python mb.py box-glide HARD dt=.025 th=.875 mm=2 ; true
r10stp-2-thrH	mkdir -p out ; timeout 50m python mb.py three HARD dt=.05 th=0 ; timeout 50m python mb.py three HARD dt=.05 th=.75 ; timeout 50m python mb.py three HARD dt=.05 th=.875 mm=2 ; true
r10stp-2-thrH2	mkdir -p out ; timeout 50m python mb.py three HARD dt=.025 th=0 ; timeout 50m python mb.py three HARD dt=.025 th=.75 ; true
r10stp-2-m75	mkdir -p out ; timeout 50m python mb.py three FLAGSHIP dt=.05 th=.75 mm=2 ; timeout 50m python mb.py disc-glide HARD dt=.05 th=.75 mm=2 ; timeout 50m python mb.py disc-spin FLAGSHIP dt=.05 th=.875 mm=2 ; true
