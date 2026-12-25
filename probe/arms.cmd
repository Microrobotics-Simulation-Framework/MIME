u0	mkdir -p out ; python run.py out 88101:0 88101:1 88101:2
u1	mkdir -p out ; python run.py out 88101:3 88101:5 88101:8
u2	mkdir -p out ; python run.py out 88101:6 88101:7 88101:4
own	mkdir -p out ; python own.py out "88101:1;h=2.0;L=0" "88101:12;h=2.0;L=0" "88101:7;h=2.0;L=0"
