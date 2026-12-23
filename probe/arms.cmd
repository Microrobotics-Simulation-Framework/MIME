p16n0	python go.py r.jsonl S4.plate B0 1 direct=1 dt=.025 rho=1.6 public0
p32n0	python go.py r.jsonl S4.plate B0 1 direct=1 dt=.025 rho=3.2 public0
p64n0	python go.py r.jsonl S4.plate B0 1 direct=1 dt=.025 rho=6.4 public0
p16k0	python go.py r.jsonl S4.plate K 0 direct=1 dt=.025 rho=1.6 public0 && python go.py r.jsonl S4.plate B0 1 direct=1 dt=.05 rho=3.2 public0
p32k0	python go.py r.jsonl S4.plate K 0 direct=1 dt=.025 rho=3.2 public0
p16n1	python go.py r.jsonl S4.plate B0 1 direct=1 dt=.025 rho=1.6 public1
p32n1	python go.py r.jsonl S4.plate B0 1 direct=1 dt=.025 rho=3.2 public1
p64n1	python go.py r.jsonl S4.plate B0 1 direct=1 dt=.025 rho=6.4 public1
p16k1	python go.py r.jsonl S4.plate K 0 direct=1 dt=.025 rho=1.6 public1 && python go.py r.jsonl S4.plate B0 1 direct=1 dt=.05 rho=3.2 public1
p32k1	python go.py r.jsonl S4.plate K 0 direct=1 dt=.025 rho=3.2 public1
p16n2	python go.py r.jsonl S4.plate B0 1 direct=1 dt=.025 rho=1.6 public2
p32n2	python go.py r.jsonl S4.plate B0 1 direct=1 dt=.025 rho=3.2 public2
p64n2	python go.py r.jsonl S4.plate B0 1 direct=1 dt=.025 rho=6.4 public2
p16k2	python go.py r.jsonl S4.plate K 0 direct=1 dt=.025 rho=1.6 public2 && python go.py r.jsonl S4.plate B0 1 direct=1 dt=.05 rho=3.2 public2
p32k2	python go.py r.jsonl S4.plate K 0 direct=1 dt=.025 rho=3.2 public2
p16n3	python go.py r.jsonl S4.plate B0 1 direct=1 dt=.025 rho=1.6 public3
p32n3	python go.py r.jsonl S4.plate B0 1 direct=1 dt=.025 rho=3.2 public3
p64n3	python go.py r.jsonl S4.plate B0 1 direct=1 dt=.025 rho=6.4 public3
p16k3	python go.py r.jsonl S4.plate K 0 direct=1 dt=.025 rho=1.6 public3 && python go.py r.jsonl S4.plate B0 1 direct=1 dt=.05 rho=3.2 public3
p32k3	python go.py r.jsonl S4.plate K 0 direct=1 dt=.025 rho=3.2 public3
p16n4	python go.py r.jsonl S4.plate B0 1 direct=1 dt=.025 rho=1.6 public4
p32n4	python go.py r.jsonl S4.plate B0 1 direct=1 dt=.025 rho=3.2 public4
p64n4	python go.py r.jsonl S4.plate B0 1 direct=1 dt=.025 rho=6.4 public4
p16k4	python go.py r.jsonl S4.plate K 0 direct=1 dt=.025 rho=1.6 public4 && python go.py r.jsonl S4.plate B0 1 direct=1 dt=.05 rho=3.2 public4
p32k4	python go.py r.jsonl S4.plate K 0 direct=1 dt=.025 rho=3.2 public4
p16n5	python go.py r.jsonl S4.plate B0 1 direct=1 dt=.025 rho=1.6 public5
p32n5	python go.py r.jsonl S4.plate B0 1 direct=1 dt=.025 rho=3.2 public5
p64n5	python go.py r.jsonl S4.plate B0 1 direct=1 dt=.025 rho=6.4 public5
p16k5	python go.py r.jsonl S4.plate K 0 direct=1 dt=.025 rho=1.6 public5 && python go.py r.jsonl S4.plate B0 1 direct=1 dt=.05 rho=3.2 public5
p32k5	python go.py r.jsonl S4.plate K 0 direct=1 dt=.025 rho=3.2 public5
s8k	python go.py r.jsonl S2.a0.1 K 0 rho=0.8 public0 public1 public2 public3 public4 public5
s8n	python go.py r.jsonl S2.a0.1 B0 1 rho=0.8 public0 public1 public2 public3 public4 public5
s16k	python go.py r.jsonl S2.a0.1 K 0 rho=1.6 public0 public1 public2 public3 public4 public5
s16n	python go.py r.jsonl S2.a0.1 B0 1 rho=1.6 public0 public1 public2 public3 public4 public5
s32k	python go.py r.jsonl S2.a0.1 K 0 rho=3.2 public0 public1 public2 public3 public4 public5
s32n	python go.py r.jsonl S2.a0.1 B0 1 rho=3.2 public0 public1 public2 public3 public4 public5
s64k	python go.py r.jsonl S2.a0.1 K 0 rho=6.4 public0 public1 public2 public3 public4 public5
s64n	python go.py r.jsonl S2.a0.1 B0 1 rho=6.4 public0 public1 public2 public3 public4 public5
o6	python go.py r.jsonl S5.source B0 1 ng=6 rho=1.6 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source B0 2 ng=6 rho=1.6 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source B0 0 ng=6 rho=1.6 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source K 0 ng=6 rho=1.6 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source B0 1 ng=6 rho=3.2 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source B0 2 ng=6 rho=3.2 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source B0 0 ng=6 rho=3.2 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source K 0 ng=6 rho=3.2 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source B0 1 ng=6 rho=6.4 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source B0 2 ng=6 rho=6.4 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source B0 0 ng=6 rho=6.4 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source K 0 ng=6 rho=6.4 public0 public1 public2 public3 public4 public5
o8	python go.py r.jsonl S5.source B0 1 ng=8 rho=1.6 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source B0 2 ng=8 rho=1.6 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source B0 0 ng=8 rho=1.6 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source K 0 ng=8 rho=1.6 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source B0 1 ng=8 rho=3.2 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source B0 2 ng=8 rho=3.2 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source B0 0 ng=8 rho=3.2 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source K 0 ng=8 rho=3.2 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source B0 1 ng=8 rho=6.4 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source B0 2 ng=8 rho=6.4 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source B0 0 ng=8 rho=6.4 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source K 0 ng=8 rho=6.4 public0 public1 public2 public3 public4 public5
o12	python go.py r.jsonl S5.source B0 1 ng=12 rho=1.6 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source B0 2 ng=12 rho=1.6 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source B0 0 ng=12 rho=1.6 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source K 0 ng=12 rho=1.6 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source B0 1 ng=12 rho=3.2 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source B0 2 ng=12 rho=3.2 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source B0 0 ng=12 rho=3.2 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source K 0 ng=12 rho=3.2 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source B0 1 ng=12 rho=6.4 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source B0 2 ng=12 rho=6.4 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source B0 0 ng=12 rho=6.4 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source K 0 ng=12 rho=6.4 public0 public1 public2 public3 public4 public5
o16	python go.py r.jsonl S5.source B0 1 ng=16 rho=1.6 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source B0 2 ng=16 rho=1.6 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source B0 0 ng=16 rho=1.6 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source K 0 ng=16 rho=1.6 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source B0 1 ng=16 rho=3.2 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source B0 2 ng=16 rho=3.2 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source B0 0 ng=16 rho=3.2 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source K 0 ng=16 rho=3.2 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source B0 1 ng=16 rho=6.4 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source B0 2 ng=16 rho=6.4 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source B0 0 ng=16 rho=6.4 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source K 0 ng=16 rho=6.4 public0 public1 public2 public3 public4 public5
l30	python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 dt=.025 rho=3.2 public0 public1 && python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 dt=.025 rho=6.4 public0 public1 && python go.py r.jsonl S4.disc.nu0.3 K 0 direct=1 dt=.025 rho=1.6 public0 public1
l40	python go.py r.jsonl S4.disc.nu0.4999 B0 1 direct=1 dt=.025 rho=3.2 public0 public1 && python go.py r.jsonl S4.disc.nu0.4999 B0 1 direct=1 dt=.025 rho=6.4 public0 public1 && python go.py r.jsonl S4.disc.nu0.4999 K 0 direct=1 dt=.025 rho=1.6 public0 public1
l31	python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 dt=.025 rho=3.2 public2 public3 && python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 dt=.025 rho=6.4 public2 public3 && python go.py r.jsonl S4.disc.nu0.3 K 0 direct=1 dt=.025 rho=1.6 public2 public3
l41	python go.py r.jsonl S4.disc.nu0.4999 B0 1 direct=1 dt=.025 rho=3.2 public2 public3 && python go.py r.jsonl S4.disc.nu0.4999 B0 1 direct=1 dt=.025 rho=6.4 public2 public3 && python go.py r.jsonl S4.disc.nu0.4999 K 0 direct=1 dt=.025 rho=1.6 public2 public3
l32	python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 dt=.025 rho=3.2 public4 public5 && python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 dt=.025 rho=6.4 public4 public5 && python go.py r.jsonl S4.disc.nu0.3 K 0 direct=1 dt=.025 rho=1.6 public4 public5
l42	python go.py r.jsonl S4.disc.nu0.4999 B0 1 direct=1 dt=.025 rho=3.2 public4 public5 && python go.py r.jsonl S4.disc.nu0.4999 B0 1 direct=1 dt=.025 rho=6.4 public4 public5 && python go.py r.jsonl S4.disc.nu0.4999 K 0 direct=1 dt=.025 rho=1.6 public4 public5
q20	python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 rho=3.2 q=2 dt=.1 public0 && python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 rho=3.2 q=2 dt=.025 public0 && python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 rho=3.2 q=1 dt=.025 public0 && python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 rho=3.2 q=.5 dt=.025 public0
qh0	python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 rho=3.2 q=.5 dt=.00625 public0
q21	python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 rho=3.2 q=2 dt=.1 public1 && python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 rho=3.2 q=2 dt=.025 public1 && python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 rho=3.2 q=1 dt=.025 public1 && python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 rho=3.2 q=.5 dt=.025 public1
qh1	python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 rho=3.2 q=.5 dt=.00625 public1
q22	python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 rho=3.2 q=2 dt=.1 public2 && python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 rho=3.2 q=2 dt=.025 public2 && python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 rho=3.2 q=1 dt=.025 public2 && python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 rho=3.2 q=.5 dt=.025 public2
qh2	python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 rho=3.2 q=.5 dt=.00625 public2
q23	python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 rho=3.2 q=2 dt=.1 public3 && python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 rho=3.2 q=2 dt=.025 public3 && python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 rho=3.2 q=1 dt=.025 public3 && python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 rho=3.2 q=.5 dt=.025 public3
qh3	python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 rho=3.2 q=.5 dt=.00625 public3
q24	python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 rho=3.2 q=2 dt=.1 public4 && python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 rho=3.2 q=2 dt=.025 public4 && python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 rho=3.2 q=1 dt=.025 public4 && python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 rho=3.2 q=.5 dt=.025 public4
qh4	python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 rho=3.2 q=.5 dt=.00625 public4
q25	python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 rho=3.2 q=2 dt=.1 public5 && python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 rho=3.2 q=2 dt=.025 public5 && python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 rho=3.2 q=1 dt=.025 public5 && python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 rho=3.2 q=.5 dt=.025 public5
qh5	python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 rho=3.2 q=.5 dt=.00625 public5
t1wb1	python go.py r.jsonl S1.g0.01 B0 1 direct=1 lu=1 rho=3.2 v:0,0,0.6,1e-9 v:0,0,1.1,1e-9 v:0,0,0.3594,1e-9 v:0,0,0.7853981633974483,1e-9
t1wn0	python go.py r.jsonl S1.g0.01 N0 0 direct=1 lu=1 rho=3.2 v:0,0,0.6,1e-9 v:0,0,1.1,1e-9 v:0,0,0.3594,1e-9 v:0,0,0.7853981633974483,1e-9
t1wb0	python go.py r.jsonl S1.g0.01 B0 0 direct=1 lu=1 rho=3.2 v:0,0,0.6,1e-9 v:0,0,1.1,1e-9 v:0,0,0.3594,1e-9 v:0,0,0.7853981633974483,1e-9
t1bb1	python go.py r.jsonl S1.g0.01 B0 1 direct=1 lu=1 rho=3.2 t:-18,0,0.6,1e-7 t:-18,0,0.6,1e-10 t:-18,0,0.6,1e-13 t:-18,0,0.7853981633974483,1e-7 t:-18,0,0.7853981633974483,1e-10 t:-18,0,0.7853981633974483,1e-13 public0 public1 public2 public3 public4 public5
t1bn0	python go.py r.jsonl S1.g0.01 N0 0 direct=1 lu=1 rho=3.2 t:-18,0,0.6,1e-7 t:-18,0,0.6,1e-10 t:-18,0,0.6,1e-13 t:-18,0,0.7853981633974483,1e-7 t:-18,0,0.7853981633974483,1e-10 t:-18,0,0.7853981633974483,1e-13 public0 public1 public2 public3 public4 public5
t1bb0	python go.py r.jsonl S1.g0.01 B0 0 direct=1 lu=1 rho=3.2 t:-18,0,0.6,1e-7 t:-18,0,0.6,1e-10 t:-18,0,0.6,1e-13 t:-18,0,0.7853981633974483,1e-7 t:-18,0,0.7853981633974483,1e-10 t:-18,0,0.7853981633974483,1e-13 public0 public1 public2 public3 public4 public5
t2fb1	python go.py r.jsonl S2.plate B0 1 direct=1 lu=1 rho=3.2 v:5,-3.9,0.6,1e-9 v:5,-3.9,1.1,1e-9 v:5,-3.9,0.3594,1e-9 v:5,-3.9,0.7853981633974483,1e-9
t2fn0	python go.py r.jsonl S2.plate N0 0 direct=1 lu=1 rho=3.2 v:5,-3.9,0.6,1e-9 v:5,-3.9,1.1,1e-9 v:5,-3.9,0.3594,1e-9 v:5,-3.9,0.7853981633974483,1e-9
t2fb0	python go.py r.jsonl S2.plate B0 0 direct=1 lu=1 rho=3.2 v:5,-3.9,0.6,1e-9 v:5,-3.9,1.1,1e-9 v:5,-3.9,0.3594,1e-9 v:5,-3.9,0.7853981633974483,1e-9
t2wb1	python go.py r.jsonl S2.plate B0 1 direct=1 lu=1 rho=3.2 v:0,-12,0.6,1e-9 v:0,-12,1.1,1e-9 v:0,-12,0.3594,1e-9 v:0,-12,0.7853981633974483,1e-9
t2wn0	python go.py r.jsonl S2.plate N0 0 direct=1 lu=1 rho=3.2 v:0,-12,0.6,1e-9 v:0,-12,1.1,1e-9 v:0,-12,0.3594,1e-9 v:0,-12,0.7853981633974483,1e-9
t2wb0	python go.py r.jsonl S2.plate B0 0 direct=1 lu=1 rho=3.2 v:0,-12,0.6,1e-9 v:0,-12,1.1,1e-9 v:0,-12,0.3594,1e-9 v:0,-12,0.7853981633974483,1e-9
t2bb1	python go.py r.jsonl S2.plate B0 1 direct=1 lu=1 rho=3.2 t:-12,-12,0.6,1e-7 t:-12,-12,0.6,1e-10 t:-12,-12,0.6,1e-13 t:-12,-12,0.7853981633974483,1e-7 t:-12,-12,0.7853981633974483,1e-10 t:-12,-12,0.7853981633974483,1e-13
t2bn0	python go.py r.jsonl S2.plate N0 0 direct=1 lu=1 rho=3.2 t:-12,-12,0.6,1e-7 t:-12,-12,0.6,1e-10 t:-12,-12,0.6,1e-13 t:-12,-12,0.7853981633974483,1e-7 t:-12,-12,0.7853981633974483,1e-10 t:-12,-12,0.7853981633974483,1e-13
t2bb0	python go.py r.jsonl S2.plate B0 0 direct=1 lu=1 rho=3.2 t:-12,-12,0.6,1e-7 t:-12,-12,0.6,1e-10 t:-12,-12,0.6,1e-13 t:-12,-12,0.7853981633974483,1e-7 t:-12,-12,0.7853981633974483,1e-10 t:-12,-12,0.7853981633974483,1e-13
t2cb1	python go.py r.jsonl S2.plate B0 1 direct=1 lu=1 rho=3.2 u:7,-3.9,0.6,1e-7 u:7,-3.9,0.6,1e-10 u:7,-3.9,0.6,1e-13 u:7,-3.9,0.7853981633974483,1e-7 u:7,-3.9,0.7853981633974483,1e-10 u:7,-3.9,0.7853981633974483,1e-13
t2cn0	python go.py r.jsonl S2.plate N0 0 direct=1 lu=1 rho=3.2 u:7,-3.9,0.6,1e-7 u:7,-3.9,0.6,1e-10 u:7,-3.9,0.6,1e-13 u:7,-3.9,0.7853981633974483,1e-7 u:7,-3.9,0.7853981633974483,1e-10 u:7,-3.9,0.7853981633974483,1e-13
t2cb0	python go.py r.jsonl S2.plate B0 0 direct=1 lu=1 rho=3.2 u:7,-3.9,0.6,1e-7 u:7,-3.9,0.6,1e-10 u:7,-3.9,0.6,1e-13 u:7,-3.9,0.7853981633974483,1e-7 u:7,-3.9,0.7853981633974483,1e-10 u:7,-3.9,0.7853981633974483,1e-13
t2gb1	python go.py r.jsonl S2.plate B0 1 direct=1 lu=1 rho=3.2 public0 public1 public2 public3 public4 public5
t2gn0	python go.py r.jsonl S2.plate N0 0 direct=1 lu=1 rho=3.2 public0 public1 public2 public3 public4 public5
t2gb0	python go.py r.jsonl S2.plate B0 0 direct=1 lu=1 rho=3.2 public0 public1 public2 public3 public4 public5
rp	python go.py r.jsonl S4.plate B0 1 dt=1 rho=3.2 r=1e4 public0 public1 && python go.py r.jsonl S4.plate B0 1 dt=1 rho=3.2 direct=1 public0 public1
ra	python go.py r.jsonl S4.disc.nu0.3 B0 1 dt=1 rho=3.2 r=1e4 public0 public1 && python go.py r.jsonl S4.disc.nu0.3 B0 1 dt=1 rho=3.2 direct=1 public0 public1
rb	python go.py r.jsonl S4.disc.nu0.4999 B0 1 dt=1 rho=3.2 r=1e4 public0 public1 && python go.py r.jsonl S4.disc.nu0.4999 B0 1 dt=1 rho=3.2 direct=1 public0 public1
