m_1	python sweep.py m_1.json "steps=100" "steps=200 dt=.02" "steps=50 dt=.08" "steps=100 h=2" "mu=.0005 steps=100" "mu=.0005 steps=200 dt=.02" "mu=.0005 steps=50 dt=.08"
m_2	python sweep.py m_2.json "steps=100 h=.5" "mu=.0005 steps=100 h=.5" "mu=.005 steps=100" "mu=.005 steps=100 h=.5"
m_3	python sweep.py m_3.json "soft=0 mu=.0005 steps=300" "soft=0 steps=300" "soft=0 mu=.0005 steps=300 h=.5"
m_4	python sweep.py m_4.json "steps=100 h=.25 H=.5" "mu=.005 steps=100 h=.25 H=.5" "mu=.0005 steps=100 h=.25 H=.5"
