r7hlf-a1	python run.py spin-100-b two.json steps=2 start=soft again=0 && python run.py spin-100-b one.json steps=1 start=soft again=0 save=st.npz && python run.py spin-100-b go.json steps=1 start=soft again=0 load0=st.npz
r7hlf-a2	python run.py spin-100-b a2.json steps=1 start=soft again=0 h=.5
r7hlf-a3	python run.py spin-100-b a3.json steps=1 start=soft again=0 h=.6666666667
r7hlf-a4	python run.py lane-100-b a4.json steps=2 start=soft again=0 h=.5
