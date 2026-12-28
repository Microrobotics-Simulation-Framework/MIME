close	python sref.py out/close_a.npz scene=close m=1 & python sref.py out/close_b.npz scene=close m=2 & python sref.py out/close_c.npz scene=close m=2 h=.25 p=5 eps=.005 & wait
touch	python sref.py out/touch_a.npz scene=touch m=1 & python sref.py out/touch_b.npz scene=touch m=2 low=3e-3 & python sref.py out/touch_c.npz scene=touch m=2 h=.25 p=5 eps=.005 & wait
open	python sref.py out/open_a.npz scene=open m=1 & python sref.py out/open_b.npz scene=open m=2 & python sref.py out/open_c.npz scene=open m=2 h=.25 p=5 eps=.005 & wait
pass	python sref.py out/pass_a.npz scene=pass m=1 & python sref.py out/pass_b.npz scene=pass m=2 & python sref.py out/pass_c.npz scene=pass m=2 h=.25 p=5 eps=.005 & wait
spin	python sref.py out/spin_a.npz scene=spin m=1 & python sref.py out/spin_b.npz scene=spin m=2 & python sref.py out/spin_c.npz scene=spin m=2 h=.25 p=5 eps=.005 & wait
