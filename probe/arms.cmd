r7hlf-f1	timeout 200m python run.py spin-100-b f1.json T=.8 start=soft h=.5 again=0 save=f1_state.npz
r7hlf-f2	timeout 200m python run.py spin-30-b f2.json T=.8 start=soft h=.5 again=0 save=f2_state.npz
r7hlf-f3	timeout 200m python run.py spin-100-a f3.json T=1 start=soft h=.5 again=0 save=f3_state.npz
r7hlf-f4	timeout 200m python run.py lane-100-a f4.json T=2.4 start=soft h=.5 again=0 save=f4_state.npz
r7hlf-f5	timeout 200m python run.py lane-100-b f5.json T=1.2 start=soft h=.5 again=0 save=f5_state.npz
r7hlf-f6	timeout 200m python run.py lane-30-a f6.json T=2.4 start=soft h=.5 again=0 save=f6_state.npz
r7hlf-f7	timeout 200m python run.py lane-30-b f7.json T=1.2 start=soft h=.5 again=0 save=f7_state.npz
