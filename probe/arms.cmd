1a	python run.py round-10-a bs10.json T=.4 start=sudden
1b	python run.py round-100-a bs100.json T=.4 start=sudden
1c	python run.py round-1000-a bs1000.json T=.4 start=sudden
1d	python run.py straight-10-a xs10.json T=.4 start=sudden
1e	python run.py straight-100-a xs100.json T=.4 start=sudden
1f	python run.py straight-1000-a xs1000.json T=.4 start=sudden
1g	python run.py ballstopz-100-a st100.json T=.7 start=soft stop=.4
1h	python run.py ballstopz-1000-a st1000.json T=.7 start=soft stop=.4
1i	python run.py ac063-100-a ac063-100.json T=.8 start=soft
1j	python run.py ac063-1000-a ac063-1000.json T=.5 start=soft
1k	python run.py sp063-100-a sp063-100.json T=.5 start=soft
1l	python run.py round-100-a so100.json T=.8 start=soft
1m	python run.py ac063-0-a rz1.json steps=1 start=sudden && python run.py ac063-0-a rz0.json steps=1 start=sudden rule=stand
1n	python run.py free-10-a fr10.json T=.6 start=soft push=1 ratio=2
