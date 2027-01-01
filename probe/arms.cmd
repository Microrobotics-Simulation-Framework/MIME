r10cmb-2c-tF	mkdir -p out ; timeout 57m python cmbrun.py three FLAGSHIP tag=three_F_NEW_l0 wind=rub dt=.05 ; true
r10cmb-2c-cF	mkdir -p out ; timeout 57m python cmbrun.py corner FLAGSHIP tag=corner_F_NEW_l0 wind=rub dt=.05 ; timeout 57m python cmbrun.py corner HARD tag=corner_H_NEW_l0 wind=rub dt=.05 ; true
r10cmb-2c-tqH2	mkdir -p out ; timeout 57m python run.py scenes.json three HARD .016666666666666666 out/three_H_TWO_l0_third.json two=1 alarm=0 ; true
r10cmb-2c-cqH1	mkdir -p out ; timeout 57m python cmbrun.py corner HARD tag=corner_H_OLD_l0_third th=0 passes=2 wind=line dt=1/60 ; true
r10cmb-2c-tt0	mkdir -p out ; timeout 57m python cmbrun.py three HARD tag=three_H_THREE2_l0 passes=2 end=1 wind=line dt=.05 T=1.5 ; true
