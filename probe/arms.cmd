m0	mkdir -p out; python d3.py t18 --fast --limit 80 --body 2 --tag cover2; python d3.py t18 --fast --limit 80 --body 2.5,1.7 --tag cover4
m1	mkdir -p out; python d3.py l21 --fast --limit 80 --body 2 --tag cover2; python d3.py l21 --fast --limit 80 --body 2.5,1.7 --tag cover4
m2	mkdir -p out; python d3.py t22 --fast --limit 80 --body 2 --tag cover2; python d3.py t22 --fast --limit 80 --body 2.5,1.7 --tag cover4
m3	mkdir -p out; python d3.py l25 --fast --limit 80 --body 2 --tag cover2; python d3.py l25 --fast --limit 80 --body 2.5,1.7 --tag cover4
m4	mkdir -p out; python d3.py f20 --fast --limit 80 --body 2 --tag cover2; python d3.py f20 --fast --limit 80 --body 2.5,1.7 --tag cover4
m5	mkdir -p out; python d3.py t18 --fast --limit 80 --body 2.2,1.6,1.2 --tag cover8
m6	mkdir -p out; RULE=quick python d3.py b28 --fast --limit 80 --tag quick; RULE=true python d3.py b28 --fast --limit 80 --tag true; RULE=quick python d3.py b29 --fast --limit 80 --tag quick; RULE=true python d3.py b29 --fast --limit 80 --tag true; RULE=quick python d3.py b30 --fast --limit 80 --tag quick; RULE=true python d3.py b30 --fast --limit 80 --tag true; RULE=quick python d3.py b31 --fast --limit 80 --tag quick; RULE=true python d3.py b31 --fast --limit 80 --tag true
