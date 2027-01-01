r10ast-2-thrH	mkdir -p out ; timeout 58m python thrrun.py three HARD dt=.05 ; true
r10ast-2-thrF	mkdir -p out ; timeout 58m python thrrun.py three FLAGSHIP dt=.05 ; timeout 58m python thrrun.py three FLAGSHIP dt=.05 c3=once ; true
r10ast-2-facF	mkdir -p out ; timeout 58m python thrrun.py faces FLAGSHIP dt=.05 ; timeout 58m python run.py scenes.json faces FLAGSHIP .016666666666666666 out/two3_faces_FLAGSHIP.json two=1 alarm=0 ; true
r10ast-2-facH	mkdir -p out ; timeout 58m python thrrun.py faces HARD dt=.05 ; timeout 58m python run.py scenes.json faces HARD .016666666666666666 out/two3_faces_HARD.json two=1 alarm=0 ; true
r10ast-2-str	mkdir -p out ; timeout 58m python thrrun.py strand FLAGSHIP dt=.05 ; timeout 58m python thrrun.py strand HARD dt=.05 ; true
r10ast-2-cor	mkdir -p out ; timeout 58m python thrrun.py corner FLAGSHIP dt=.05 ; timeout 58m python thrrun.py box-glide HARD dt=.05 ; timeout 58m python thrrun.py corner FLAGSHIP dt=.05 c3=once ; true
