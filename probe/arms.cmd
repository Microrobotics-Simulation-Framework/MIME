r7sc3-h1	python run.py fresh697557-10-b h1.json T=.8 start=soft
r7sc3-r1	python run.py rest0-1000-c rest0.json steps=1 again=0 && python run.py rest1-1000-c rest1.json steps=1 again=0 && python run.py rest2-1000-c rest2.json steps=1 again=0
r7sc3-r2	python run.py rest3-1000-c rest3.json steps=1 again=0 && python run.py rest4-1000-c rest4.json steps=1 again=0 && python run.py rest5-1000-c rest5.json steps=1 again=0
r7sc3-h14	python run.py ballstop-100-b h14.json T=.55 start=soft stop=.4 h=.5
r7sc3-h12	python run.py fresh697557-10-b h12.json T=.4 start=soft h=.5
r7sc3-h6	python run.py fresh697557-100-a h6.json T=.8 start=soft
r7sc3-j1	python run.py slant-1000-b j1.json T=.5 start=soft
r7sc3-j2	python run.py turning-1000-b j2.json T=.5 start=soft
r7sc3-h13	python run.py skew-1000-b h13.json T=.5 start=soft h=.5
r7sc3-h11	python run.py turnby-100-b h11.json T=.6 start=soft
r7sc3-h10	python run.py turnby-100-c h10.json T=.6 start=soft
r7sc3-k1	python run.py slant-100-b k1.json T=.4 start=soft rule=stand
r7sc3-h9	python run.py slant-100-a h9.json T=.8 start=soft
r7sc3-h8	python run.py slant-100-c h8.json T=.5 start=soft
r7sc3-k2	python run.py skew-10-b k2.json T=.3 start=sudden
r7sc3-k3	python run.py straight-1-b k3.json T=.6 start=soft
r7sc3-k4	python run.py ballstop-1000-c k4.json T=.5 start=soft stop=.4
