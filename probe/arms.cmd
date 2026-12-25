m1	mkdir -p out && python run.py fin,rf=.9,tz=.1,nt=8 5:5:1 6:5:1 && python run.py fin,rf=.9,tz=.1,nr=3 5:5:1 6:5:1 && python run.py fin,rf=.9,tz=.1,kc=2 6:5:1 && python run.py fin,rf=.9,tz=.1,k=5 6:5:1
m2	mkdir -p out && python run.py fin,rf=.97,tz=.1,nt=7 5:5:1 6:5:1 && python run.py fin,rf=.97,tz=.1,nr=3 6:5:1
m3	mkdir -p out && python run.py fin,rf=.97,tz=.03,nt=7 5:5:1 6:5:1 && python run.py fin,rf=.97,tz=.03,nr=3 6:5:1
m4	mkdir -p out && python run.py fin,rf=.9,tz=.03,nt=8 5:5:1 6:5:1 && python run.py fin,rf=.9,tz=.03,nr=3 6:5:1
r6	mkdir -p out && python run.py rods_1_6_r016 5:5:1 6:5:1
