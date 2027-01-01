r10cmb-2m-x2	mkdir -p out ; timeout 57m python cmbrun.py three HARD tag=three_H_FLAT_l3 wind=flat n=96 dt=.05 T=1.5 ; timeout 57m python cmbrun.py strand HARD tag=strand_H_FLAT_l0 wind=flat dt=.05 ; true
r10cmb-2m-v1	mkdir -p out ; timeout 57m python cmbrun.py strand HARD tag=strand_H_NEW_l0_ns32 wind=rub dt=.05 ns=32 ; true
