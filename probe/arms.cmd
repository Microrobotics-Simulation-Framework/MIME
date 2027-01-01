s	mkdir -p out ; timeout 20m python cmbrun.py disc-glide HARD tag=old_disc wind=rub dt=.05 T=.5 ; timeout 20m python run.py disc-glide HARD tag=same_disc mean=0 ahead=0 told=mid T=.5 ; timeout 20m python run.py pair HARD tag=pair_H_full T=.5 ; true
f	mkdir -p out ; timeout 50m python run.py meet-off FLAGSHIP tag=meetoff_F dt=.05 ; true
