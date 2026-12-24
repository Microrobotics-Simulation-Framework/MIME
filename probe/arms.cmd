y_disc_nu0_30	python go2.py r.jsonl S4.disc.nu0.3 P/Y dt=1 rho=3.2 public0 public1 && python go2.py r.jsonl S4.disc.nu0.3 P/Y direct=1 dt=1 rho=3.2 public0 public1
y_disc_nu0_32	python go2.py r.jsonl S4.disc.nu0.3 P/Y dt=1 rho=3.2 public2 public3 && python go2.py r.jsonl S4.disc.nu0.3 P/Y direct=1 dt=1 rho=3.2 public2 public3
y_disc_nu0_34	python go2.py r.jsonl S4.disc.nu0.3 P/Y dt=1 rho=3.2 public4 public5 && python go2.py r.jsonl S4.disc.nu0.3 P/Y direct=1 dt=1 rho=3.2 public4 public5
y_disc_nu0_49990	python go2.py r.jsonl S4.disc.nu0.4999 P/Y dt=1 rho=3.2 public0 public1 && python go2.py r.jsonl S4.disc.nu0.4999 P/Y direct=1 dt=1 rho=3.2 public0 public1
y_disc_nu0_49992	python go2.py r.jsonl S4.disc.nu0.4999 P/Y dt=1 rho=3.2 public2 public3 && python go2.py r.jsonl S4.disc.nu0.4999 P/Y direct=1 dt=1 rho=3.2 public2 public3
y_disc_nu0_49994	python go2.py r.jsonl S4.disc.nu0.4999 P/Y dt=1 rho=3.2 public4 public5 && python go2.py r.jsonl S4.disc.nu0.4999 P/Y direct=1 dt=1 rho=3.2 public4 public5
y_wall_g0_1_nu0_30	python go2.py r.jsonl S4.wall.g0.1.nu0.3 P/Y dt=1 rho=3.2 public0 public1 && python go2.py r.jsonl S4.wall.g0.1.nu0.3 P/Y direct=1 dt=1 rho=3.2 public0 public1
y_wall_g0_1_nu0_32	python go2.py r.jsonl S4.wall.g0.1.nu0.3 P/Y dt=1 rho=3.2 public2 public3 && python go2.py r.jsonl S4.wall.g0.1.nu0.3 P/Y direct=1 dt=1 rho=3.2 public2 public3
y_wall_g0_1_nu0_34	python go2.py r.jsonl S4.wall.g0.1.nu0.3 P/Y dt=1 rho=3.2 public4 public5 && python go2.py r.jsonl S4.wall.g0.1.nu0.3 P/Y direct=1 dt=1 rho=3.2 public4 public5
y_pair_nu0_49990	python go2.py r.jsonl S4.pair.nu0.4999 P/Y dt=1 rho=3.2 public0 public1 && python go2.py r.jsonl S4.pair.nu0.4999 P/Y direct=1 dt=1 rho=3.2 public0 public1
y_pair_nu0_49992	python go2.py r.jsonl S4.pair.nu0.4999 P/Y dt=1 rho=3.2 public2 public3 && python go2.py r.jsonl S4.pair.nu0.4999 P/Y direct=1 dt=1 rho=3.2 public2 public3
y_pair_nu0_49994	python go2.py r.jsonl S4.pair.nu0.4999 P/Y dt=1 rho=3.2 public4 public5 && python go2.py r.jsonl S4.pair.nu0.4999 P/Y direct=1 dt=1 rho=3.2 public4 public5
y_plate0	python go2.py r.jsonl S4.plate P/Y dt=1 rho=3.2 public0 public1 && python go2.py r.jsonl S4.plate P/Y direct=1 dt=1 rho=3.2 public0 public1
y_plate2	python go2.py r.jsonl S4.plate P/Y dt=1 rho=3.2 public2 public3 && python go2.py r.jsonl S4.plate P/Y direct=1 dt=1 rho=3.2 public2 public3
y_plate4	python go2.py r.jsonl S4.plate P/Y dt=1 rho=3.2 public4 public5 && python go2.py r.jsonl S4.plate P/Y direct=1 dt=1 rho=3.2 public4 public5
yv1	python go2.py r.jsonl S4.disc.nu0.3 P/Y dt=2 rho=1.6 q=1 v:0,6,0.3,1e-9 v:0,6,0.3,-1e-9 v:0,6,0.6,1e-9 v:0,6,0.6,-1e-9 v:0,6,1.1,1e-9 v:0,6,1.1,-1e-9 v:0,6,0.7853981633974483,1e-9 v:0,6,0.7853981633974483,-1e-9
yd1	python go2.py r.jsonl S4.disc.nu0.3 P/Y direct=1 dt=2 rho=1.6 q=1 v:0,6,0.3,1e-9 v:0,6,0.3,-1e-9 v:0,6,0.6,1e-9 v:0,6,0.6,-1e-9 v:0,6,1.1,1e-9 v:0,6,1.1,-1e-9 v:0,6,0.7853981633974483,1e-9 v:0,6,0.7853981633974483,-1e-9
yv5	python go2.py r.jsonl S4.disc.nu0.3 P/Y dt=2 rho=1.6 q=.5 v:0,6,0.3,1e-9 v:0,6,0.3,-1e-9 v:0,6,0.6,1e-9 v:0,6,0.6,-1e-9 v:0,6,1.1,1e-9 v:0,6,1.1,-1e-9 v:0,6,0.7853981633974483,1e-9 v:0,6,0.7853981633974483,-1e-9
yd5	python go2.py r.jsonl S4.disc.nu0.3 P/Y direct=1 dt=2 rho=1.6 q=.5 v:0,6,0.3,1e-9 v:0,6,0.3,-1e-9 v:0,6,0.6,1e-9 v:0,6,0.6,-1e-9 v:0,6,1.1,1e-9 v:0,6,1.1,-1e-9 v:0,6,0.7853981633974483,1e-9 v:0,6,0.7853981633974483,-1e-9
yn	python go2.py r.jsonl S4.disc.nu0.4999 P/Y direct=1 dt=2 rho=1.6 v:0,6,0.3,1e-9 v:0,6,0.3,-1e-9 v:0,6,0.6,1e-9 v:0,6,0.6,-1e-9 v:0,6,1.1,1e-9 v:0,6,1.1,-1e-9 v:0,6,0.7853981633974483,1e-9 v:0,6,0.7853981633974483,-1e-9 && python go2.py r.jsonl S4.disc.nu0.4999 P/Y dt=2 rho=1.6 v:0,6,0.3,1e-9 v:0,6,0.3,-1e-9 v:0,6,0.6,1e-9 v:0,6,0.6,-1e-9 v:0,6,1.1,1e-9 v:0,6,1.1,-1e-9 v:0,6,0.7853981633974483,1e-9 v:0,6,0.7853981633974483,-1e-9
qt1	python go2.py r.jsonl S1.g0.01 P/X lu=1 rho=1.6 qtol=1e-9 public0 public1 public2
qt2	python go2.py r.jsonl S2.plate P/X lu=1 rho=1.6 qtol=1e-9 public0 public1 public2
qt3	python go2.py r.jsonl S3.slots P/X lu=1 rho=1.6 qtol=1e-9 public0 public1 public2
qt4	python go2.py r.jsonl notch:1.5 P/X lu=1 K_max=4 qtol=1e-9 t:0,9,-2.0,1e-6
w	python go2.py r.jsonl S2.a0.5 P/X lu=1 p:0,0,0 p:.3,0,0 p:.3,.3,0 && python go2.py r.jsonl S2.a0.5 P/X lu=1 qtol=1e-9 p:0,0,0 p:.3,0,0 p:.3,.3,0 && python go2.py r.jsonl S1.g1.0 P/X lu=1 p:0,0,0 p:.3,0,0 p:.3,.3,0 && python go2.py r.jsonl S1.g1.0 P/X lu=1 qtol=1e-9 p:0,0,0 p:.3,0,0 p:.3,.3,0
