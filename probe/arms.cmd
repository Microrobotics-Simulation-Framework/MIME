r10cmb-2i-tt1	mkdir -p out ; timeout 57m python cmbrun.py three HARD tag=three_H_THREE2_l1 passes=2 end=1 wind=line turn=.5,0,.5 dt=.05 T=1.5 ; true
r10cmb-2i-tt2	mkdir -p out ; timeout 57m python cmbrun.py three HARD tag=three_H_THREE2_l2 passes=2 end=1 wind=line turn=0,.25,0 room=.25,.4 dt=.05 T=1.5 ; true
r10cmb-2i-tt3	mkdir -p out ; timeout 57m python cmbrun.py three HARD tag=three_H_THREE2_l3 passes=2 end=1 wind=line n=96 dt=.05 T=1.5 ; true
r10cmb-2i-y3	mkdir -p out ; timeout 57m python cmbrun.py disc-glide HARD tag=disc-glide_H_NEW_l0_half wind=rub dt=.025 ; timeout 57m python cmbrun.py pair HARD tag=pair_H_NEW_l0_half wind=rub dt=.025 ; true
r10cmb-2i-y4	mkdir -p out ; timeout 57m python cmbrun.py strand HARD tag=strand_H_NEW_l0_half wind=rub dt=.025 ; true
r10cmb-2i-z1	mkdir -p out ; timeout 57m python cmbrun.py strand FLAGSHIP tag=strand_F_THREE2_l0 passes=2 end=1 wind=line dt=.05 ; timeout 57m python cmbrun.py strand FLAGSHIP tag=strand_F_THREE0_l0 passes=2 end=0 wind=line dt=.05 ; true
