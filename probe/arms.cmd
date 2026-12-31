r10met-uf-1	python meet.py scene=un v=1 T=.6 dt=.1 rho=100
r10met-uf-05	python meet.py scene=un v=1 T=.6 dt=.05 rho=100
r10met-uf-025	python meet.py scene=un v=1 T=.6 dt=.025 rho=100
r10met-uf-0125	python meet.py scene=un v=1 T=.6 dt=.0125 rho=100
r10met-uf-00625	python meet.py scene=un v=1 T=.6 dt=.00625 rho=100
r10met-uf-003125	python meet.py scene=un v=1 T=.6 dt=.003125 rho=100
r10met-uh-1	python meet.py scene=un v=1 T=.6 dt=.1 rho=1000
r10met-uh-05	python meet.py scene=un v=1 T=.6 dt=.05 rho=1000
r10met-uh-025	python meet.py scene=un v=1 T=.6 dt=.025 rho=1000
r10met-uh-0125	python meet.py scene=un v=1 T=.6 dt=.0125 rho=1000
r10met-uh-00625	python meet.py scene=un v=1 T=.6 dt=.00625 rho=1000
r10met-st-f	python starts.py
r10met-st-h	python starts.py rho=1000
r10met-st-h1	python starts.py rho=1000 rb=1
r10met-old	python meet.py scene=un rule=old T=.6 dt=.1 rho=100 && python meet.py scene=un rule=old T=.6 dt=.05 rho=100 && python meet.py scene=un rule=old T=.6 dt=.025 rho=100 && python meet.py scene=un rule=old T=.6 dt=.0125 rho=100 && python meet.py scene=un rule=old T=.6 dt=.1 rho=1000 && python meet.py scene=un rule=old T=.6 dt=.05 rho=1000 && python meet.py scene=un rule=old T=.6 dt=.025 rho=1000 && python meet.py scene=un rule=old T=.6 dt=.0125 rho=1000 && python meet.py scene=eq rule=old T=.6 dt=.1 rho=100 && python meet.py scene=eq rule=old T=.6 dt=.05 rho=100 && python meet.py scene=eq rule=old T=.6 dt=.025 rho=100 && python meet.py scene=eq rule=old T=.6 dt=.0125 rho=100 && python meet.py scene=eq rule=old T=.6 dt=.1 rho=1000 && python meet.py scene=eq rule=old T=.6 dt=.05 rho=1000 && python meet.py scene=eq rule=old T=.6 dt=.025 rho=1000 && python meet.py scene=eq rule=old T=.6 dt=.0125 rho=1000 && python meet.py scene=wall rule=old T=.6 dt=.1 rho=100 && python meet.py scene=wall rule=old T=.6 dt=.05 rho=100 && python meet.py scene=wall rule=old T=.6 dt=.025 rho=100 && python meet.py scene=wall rule=old T=.6 dt=.0125 rho=100 && python meet.py scene=wall rule=old T=.6 dt=.1 rho=1000 && python meet.py scene=wall rule=old T=.6 dt=.05 rho=1000 && python meet.py scene=wall rule=old T=.6 dt=.025 rho=1000 && python meet.py scene=wall rule=old T=.6 dt=.0125 rho=1000 && python meet.py scene=obl rule=old T=.6 dt=.1 rho=100 && python meet.py scene=obl rule=old T=.6 dt=.05 rho=100 && python meet.py scene=obl rule=old T=.6 dt=.025 rho=100 && python meet.py scene=obl rule=old T=.6 dt=.0125 rho=100 && python meet.py scene=obl rule=old T=.6 dt=.1 rho=1000 && python meet.py scene=obl rule=old T=.6 dt=.05 rho=1000 && python meet.py scene=obl rule=old T=.6 dt=.025 rho=1000 && python meet.py scene=obl rule=old T=.6 dt=.0125 rho=1000
