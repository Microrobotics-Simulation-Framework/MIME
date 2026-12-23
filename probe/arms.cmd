cfa0	python chain.py cfa0.jsonl --case S6f.N1 --poses 0 --dt .5 --set direct=1,threads=4
cfb0	python chain.py cfb0.jsonl --case S6f.N1 --poses 0 --dt .25 --set direct=1,threads=4
cfc0	python chain.py cfc0.jsonl --case S6f.N1 --poses 0 --dt .125 --set direct=1,threads=4
cb0	python chain.py cb0.jsonl --case S6b.N0.1 --poses 0 --dt .001 --set direct=1,threads=4
cfa1	python chain.py cfa1.jsonl --case S6f.N1 --poses 1 --dt .5 --set direct=1,threads=4
cfb1	python chain.py cfb1.jsonl --case S6f.N1 --poses 1 --dt .25 --set direct=1,threads=4
cfc1	python chain.py cfc1.jsonl --case S6f.N1 --poses 1 --dt .125 --set direct=1,threads=4
cb1	python chain.py cb1.jsonl --case S6b.N0.1 --poses 1 --dt .001 --set direct=1,threads=4
cfa2	python chain.py cfa2.jsonl --case S6f.N1 --poses 2 --dt .5 --set direct=1,threads=4
cfb2	python chain.py cfb2.jsonl --case S6f.N1 --poses 2 --dt .25 --set direct=1,threads=4
cfc2	python chain.py cfc2.jsonl --case S6f.N1 --poses 2 --dt .125 --set direct=1,threads=4
cb2	python chain.py cb2.jsonl --case S6b.N0.1 --poses 2 --dt .001 --set direct=1,threads=4
cfa3	python chain.py cfa3.jsonl --case S6f.N1 --poses 3 --dt .5 --set direct=1,threads=4
cfb3	python chain.py cfb3.jsonl --case S6f.N1 --poses 3 --dt .25 --set direct=1,threads=4
cfc3	python chain.py cfc3.jsonl --case S6f.N1 --poses 3 --dt .125 --set direct=1,threads=4
cb3	python chain.py cb3.jsonl --case S6b.N0.1 --poses 3 --dt .001 --set direct=1,threads=4
cfa4	python chain.py cfa4.jsonl --case S6f.N1 --poses 4 --dt .5 --set direct=1,threads=4
cfb4	python chain.py cfb4.jsonl --case S6f.N1 --poses 4 --dt .25 --set direct=1,threads=4
cfc4	python chain.py cfc4.jsonl --case S6f.N1 --poses 4 --dt .125 --set direct=1,threads=4
cb4	python chain.py cb4.jsonl --case S6b.N0.1 --poses 4 --dt .001 --set direct=1,threads=4
cfa5	python chain.py cfa5.jsonl --case S6f.N1 --poses 5 --dt .5 --set direct=1,threads=4
cfb5	python chain.py cfb5.jsonl --case S6f.N1 --poses 5 --dt .25 --set direct=1,threads=4
cfc5	python chain.py cfc5.jsonl --case S6f.N1 --poses 5 --dt .125 --set direct=1,threads=4
cb5	python chain.py cb5.jsonl --case S6b.N0.1 --poses 5 --dt .001 --set direct=1,threads=4
cga0	python chain.py cga0.jsonl --case S6g --poses 0,1,2 --dt .04 --procs 3
cda0	python chain.py cda0.jsonl --case S6d.soft0.3 --poses 0,1,2 --dt .04 --procs 3
cea0	python chain.py cea0.jsonl --case S6d.soft0.4999 --poses 0,1,2 --dt .04 --procs 3
cgb0	python chain.py cgb0.jsonl --case S6g --poses 0,1,2 --dt .02 --procs 3
cdb0	python chain.py cdb0.jsonl --case S6d.soft0.3 --poses 0,1,2 --dt .02 --procs 3
ceb0	python chain.py ceb0.jsonl --case S6d.soft0.4999 --poses 0,1,2 --dt .02 --procs 3
cgc0	python chain.py cgc0.jsonl --case S6g --poses 0,1,2 --dt .01 --procs 3
cdc0	python chain.py cdc0.jsonl --case S6d.soft0.3 --poses 0,1,2 --dt .01 --procs 3
cec0	python chain.py cec0.jsonl --case S6d.soft0.4999 --poses 0,1,2 --dt .01 --procs 3
cs0	python records.py cs0.jsonl --letter S6 --only S6e.slide --poses public,named --procs 3 --arms dt=.0125 --part 0/2
cp0	python records.py cp0.jsonl --letter S6 --only S6e.press --poses public --procs 3 --arms dt=.005 --part 0/2
cga1	python chain.py cga1.jsonl --case S6g --poses 3,4,5 --dt .04 --procs 3
cda1	python chain.py cda1.jsonl --case S6d.soft0.3 --poses 3,4,5 --dt .04 --procs 3
cea1	python chain.py cea1.jsonl --case S6d.soft0.4999 --poses 3,4,5 --dt .04 --procs 3
cgb1	python chain.py cgb1.jsonl --case S6g --poses 3,4,5 --dt .02 --procs 3
cdb1	python chain.py cdb1.jsonl --case S6d.soft0.3 --poses 3,4,5 --dt .02 --procs 3
ceb1	python chain.py ceb1.jsonl --case S6d.soft0.4999 --poses 3,4,5 --dt .02 --procs 3
cgc1	python chain.py cgc1.jsonl --case S6g --poses 3,4,5 --dt .01 --procs 3
cdc1	python chain.py cdc1.jsonl --case S6d.soft0.3 --poses 3,4,5 --dt .01 --procs 3
cec1	python chain.py cec1.jsonl --case S6d.soft0.4999 --poses 3,4,5 --dt .01 --procs 3
cs1	python records.py cs1.jsonl --letter S6 --only S6e.slide --poses public,named --procs 3 --arms dt=.0125 --part 1/2
cp1	python records.py cp1.jsonl --letter S6 --only S6e.press --poses public --procs 3 --arms dt=.005 --part 1/2
