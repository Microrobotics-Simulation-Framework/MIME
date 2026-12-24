g6	python go.py r.jsonl S5.source B0 1 grade=1 ng=6 rho=3.2 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source K 0 grade=1 ng=6 rho=1.6 public0 public1 public2 public3 public4 public5
g8	python go.py r.jsonl S5.source B0 1 grade=1 ng=8 rho=3.2 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source K 0 grade=1 ng=8 rho=1.6 public0 public1 public2 public3 public4 public5
g12	python go.py r.jsonl S5.source B0 1 grade=1 ng=12 rho=3.2 public0 public1 public2 public3 public4 public5 && python go.py r.jsonl S5.source K 0 grade=1 ng=12 rho=1.6 public0 public1 public2 public3 public4 public5
x30	python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 rho=3.2 dt=.0125 public0 public1 && python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 rho=6.4 dt=.0125 public0 public1
y30	python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 rho=3.2 q=2 dt=0.025 public0 public1 && python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 rho=3.2 q=2 dt=0.0125 public0 public1
x40	python go.py r.jsonl S4.disc.nu0.4999 B0 1 direct=1 rho=3.2 dt=.0125 public0 public1 && python go.py r.jsonl S4.disc.nu0.4999 B0 1 direct=1 rho=6.4 dt=.0125 public0 public1
y40	python go.py r.jsonl S4.disc.nu0.4999 B0 1 direct=1 rho=3.2 q=2 dt=0.025 public0 public1 && python go.py r.jsonl S4.disc.nu0.4999 B0 1 direct=1 rho=3.2 q=2 dt=0.0125 public0 public1
x31	python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 rho=3.2 dt=.0125 public2 public3 && python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 rho=6.4 dt=.0125 public2 public3
y31	python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 rho=3.2 q=2 dt=0.025 public2 public3 && python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 rho=3.2 q=2 dt=0.0125 public2 public3
x41	python go.py r.jsonl S4.disc.nu0.4999 B0 1 direct=1 rho=3.2 dt=.0125 public2 public3 && python go.py r.jsonl S4.disc.nu0.4999 B0 1 direct=1 rho=6.4 dt=.0125 public2 public3
y41	python go.py r.jsonl S4.disc.nu0.4999 B0 1 direct=1 rho=3.2 q=2 dt=0.025 public2 public3 && python go.py r.jsonl S4.disc.nu0.4999 B0 1 direct=1 rho=3.2 q=2 dt=0.0125 public2 public3
x32	python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 rho=3.2 dt=.0125 public4 public5 && python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 rho=6.4 dt=.0125 public4 public5
y32	python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 rho=3.2 q=2 dt=0.025 public4 public5 && python go.py r.jsonl S4.disc.nu0.3 B0 1 direct=1 rho=3.2 q=2 dt=0.0125 public4 public5
x42	python go.py r.jsonl S4.disc.nu0.4999 B0 1 direct=1 rho=3.2 dt=.0125 public4 public5 && python go.py r.jsonl S4.disc.nu0.4999 B0 1 direct=1 rho=6.4 dt=.0125 public4 public5
y42	python go.py r.jsonl S4.disc.nu0.4999 B0 1 direct=1 rho=3.2 q=2 dt=0.025 public4 public5 && python go.py r.jsonl S4.disc.nu0.4999 B0 1 direct=1 rho=3.2 q=2 dt=0.0125 public4 public5
z40	python go.py r.jsonl S4.disc.nu0.4999 B0 1 direct=1 rho=3.2 q=.5 dt=.00625 public0 && python go.py r.jsonl S4.disc.nu0.4999 B0 1 direct=1 rho=3.2 q=.5 dt=.025 public0
z41	python go.py r.jsonl S4.disc.nu0.4999 B0 1 direct=1 rho=3.2 q=.5 dt=.00625 public1 && python go.py r.jsonl S4.disc.nu0.4999 B0 1 direct=1 rho=3.2 q=.5 dt=.025 public1
z42	python go.py r.jsonl S4.disc.nu0.4999 B0 1 direct=1 rho=3.2 q=.5 dt=.00625 public2 && python go.py r.jsonl S4.disc.nu0.4999 B0 1 direct=1 rho=3.2 q=.5 dt=.025 public2
z43	python go.py r.jsonl S4.disc.nu0.4999 B0 1 direct=1 rho=3.2 q=.5 dt=.00625 public3 && python go.py r.jsonl S4.disc.nu0.4999 B0 1 direct=1 rho=3.2 q=.5 dt=.025 public3
z44	python go.py r.jsonl S4.disc.nu0.4999 B0 1 direct=1 rho=3.2 q=.5 dt=.00625 public4 && python go.py r.jsonl S4.disc.nu0.4999 B0 1 direct=1 rho=3.2 q=.5 dt=.025 public4
z45	python go.py r.jsonl S4.disc.nu0.4999 B0 1 direct=1 rho=3.2 q=.5 dt=.00625 public5 && python go.py r.jsonl S4.disc.nu0.4999 B0 1 direct=1 rho=3.2 q=.5 dt=.025 public5
n16m	python go.py r.jsonl S4.plate B0 1 direct=1 rho=1.6 dt=.025 named:mid
n32m	python go.py r.jsonl S4.plate B0 1 direct=1 rho=3.2 dt=.025 named:mid
n64m	python go.py r.jsonl S4.plate B0 1 direct=1 rho=6.4 dt=.025 named:mid
n16i	python go.py r.jsonl S4.plate B0 1 direct=1 rho=1.6 dt=.025 named:inside
n32i	python go.py r.jsonl S4.plate B0 1 direct=1 rho=3.2 dt=.025 named:inside
n64i	python go.py r.jsonl S4.plate B0 1 direct=1 rho=6.4 dt=.025 named:inside
n16o	python go.py r.jsonl S4.plate B0 1 direct=1 rho=1.6 dt=.025 named:outside
n32o	python go.py r.jsonl S4.plate B0 1 direct=1 rho=3.2 dt=.025 named:outside
n64o	python go.py r.jsonl S4.plate B0 1 direct=1 rho=6.4 dt=.025 named:outside
ns	python go.py r.jsonl S2.a0.1 B0 1 rho=1.6 named:top named:middle && python go.py r.jsonl S2.a0.1 B0 1 rho=3.2 named:top named:middle && python go.py r.jsonl S2.a0.1 B0 1 rho=6.4 named:top named:middle
