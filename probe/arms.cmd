b0	timeout 3300 python -W ignore sc.py out B:0 ; timeout 1500 python -W ignore un.py out B:0 --arms tree --limit 60; true
b1	timeout 3300 python -W ignore sc.py out B:1 ; timeout 1500 python -W ignore un.py out B:1 --arms tree --limit 60; true
b2	timeout 3300 python -W ignore sc.py out B:2 ; timeout 1500 python -W ignore un.py out B:2 --arms tree --limit 60; true
b3	timeout 3300 python -W ignore sc.py out B:3 ; timeout 1500 python -W ignore un.py out B:3 --arms tree --limit 60; true
b4	timeout 3300 python -W ignore sc.py out B:4 ; timeout 1500 python -W ignore un.py out B:4 --arms tree --limit 60; true
b5	timeout 3300 python -W ignore sc.py out B:5 ; timeout 1500 python -W ignore un.py out B:5 --arms tree --limit 60; true
b6	timeout 3300 python -W ignore sc.py out B:6 ; timeout 1500 python -W ignore un.py out B:6 --arms tree --limit 60; true
b7	timeout 3300 python -W ignore sc.py out B:7 ; timeout 1500 python -W ignore un.py out B:7 --arms tree --limit 60; true
b8	timeout 3300 python -W ignore sc.py out B:8 ; timeout 1500 python -W ignore un.py out B:8 --arms tree --limit 60; true
b9	timeout 3300 python -W ignore sc.py out B:9 ; timeout 1500 python -W ignore un.py out B:9 --arms tree --limit 60; true
b10	timeout 3300 python -W ignore sc.py out B:10 ; timeout 1500 python -W ignore un.py out B:10 --arms tree --limit 60; true
b11	timeout 3300 python -W ignore sc.py out B:11 ; timeout 1500 python -W ignore un.py out B:11 --arms tree --limit 60; true
b12	timeout 3300 python -W ignore sc.py out B:12 --plant; timeout 3300 python -W ignore sc.py out B:13 ; timeout 1500 python -W ignore un.py out B:12 --arms tree --limit 60; timeout 1500 python -W ignore un.py out B:13 --arms tree --limit 60; true
b14	timeout 3300 python -W ignore sc.py out B:14 --plant; timeout 3300 python -W ignore sc.py out B:15 ; timeout 1500 python -W ignore un.py out B:14 --arms tree --limit 60; timeout 1500 python -W ignore un.py out B:15 --arms tree --limit 60; true
b16	timeout 3300 python -W ignore sc.py out B:16 ; timeout 3300 python -W ignore sc.py out B:17 ; timeout 1500 python -W ignore un.py out B:16 --arms tree --limit 60; timeout 1500 python -W ignore un.py out B:17 --arms tree --limit 60; true
v0	timeout 3300 python -W ignore sc.py out V:0 --plant; timeout 3300 python -W ignore sc.py out V:1 --plant; timeout 1500 python -W ignore un.py out V:0 --arms tree --limit 60; timeout 1500 python -W ignore un.py out V:1 --arms tree --limit 60; true
v2	timeout 3300 python -W ignore sc.py out V:2 ; timeout 3300 python -W ignore sc.py out V:3 ; timeout 1500 python -W ignore un.py out V:2 --arms tree --limit 60; timeout 1500 python -W ignore un.py out V:3 --arms tree --limit 60; true
v4	timeout 3300 python -W ignore sc.py out V:4 ; timeout 3300 python -W ignore sc.py out V:5 ; timeout 1500 python -W ignore un.py out V:4 --arms tree --limit 60; timeout 1500 python -W ignore un.py out V:5 --arms tree --limit 60; true
v6	timeout 3300 python -W ignore sc.py out V:6 ; timeout 3300 python -W ignore sc.py out V:7 ; timeout 1500 python -W ignore un.py out V:6 --arms tree --limit 60; timeout 1500 python -W ignore un.py out V:7 --arms tree --limit 60; true
f0	timeout 3300 python -W ignore sc.py out F:0 --plant --limit 120; timeout 3300 python -W ignore sc.py out F:1  --limit 120; timeout 1500 python -W ignore un.py out F:0 --arms tree --limit 60; timeout 1500 python -W ignore un.py out F:1 --arms tree --limit 60; true
f2	timeout 3300 python -W ignore sc.py out F:2  --limit 120; timeout 3300 python -W ignore sc.py out F:3  --limit 120; timeout 1500 python -W ignore un.py out F:2 --arms tree --limit 60; timeout 1500 python -W ignore un.py out F:3 --arms tree --limit 60; true
f4	timeout 3300 python -W ignore sc.py out F:4  --limit 120; timeout 3300 python -W ignore sc.py out F:5  --limit 120; timeout 1500 python -W ignore un.py out F:4 --arms tree --limit 60; timeout 1500 python -W ignore un.py out F:5 --arms tree --limit 60; true
g0	timeout 3300 python -W ignore sc.py out G:0  --limit 120; timeout 3300 python -W ignore sc.py out G:1  --limit 120; true
g2	timeout 3300 python -W ignore sc.py out G:2  --limit 120; timeout 3300 python -W ignore sc.py out G:3  --limit 120; true
g4	timeout 3300 python -W ignore sc.py out G:4  --limit 120; timeout 3300 python -W ignore sc.py out G:5  --limit 120; true
g6	timeout 3300 python -W ignore sc.py out G:6  --limit 120; timeout 3300 python -W ignore sc.py out G:7  --limit 120; true
g8	timeout 3300 python -W ignore sc.py out G:8  --limit 120; timeout 3300 python -W ignore sc.py out G:9  --limit 120; true
g10	timeout 3300 python -W ignore sc.py out G:10  --limit 120; timeout 3300 python -W ignore sc.py out G:11  --limit 120; true
g12	timeout 3300 python -W ignore sc.py out G:12  --limit 120; timeout 3300 python -W ignore sc.py out G:13  --limit 120; true
g14	timeout 3300 python -W ignore sc.py out G:14  --limit 120; true
p0	timeout 3300 python -W ignore sc.py out th:P:0 --plant; timeout 3300 python -W ignore sc.py out th:P:1 ; true
p2	timeout 3300 python -W ignore sc.py out th:P:2 ; timeout 3300 python -W ignore sc.py out th:P:3 ; true
p4	timeout 3300 python -W ignore sc.py out th:P:4 ; timeout 3300 python -W ignore sc.py out th:P:5 ; true
p6	timeout 3300 python -W ignore sc.py out th:P:6 ; timeout 3300 python -W ignore sc.py out th:P:7 ; true
p8	timeout 3300 python -W ignore sc.py out th:S:0 ; timeout 3300 python -W ignore sc.py out th:S:1 ; true
d0	timeout 3300 python -W ignore sc.py out th:D:0 ; true
d1	timeout 3300 python -W ignore sc.py out th:D:1 ; true
d2	timeout 3300 python -W ignore sc.py out th:D:2 ; true
d3	timeout 3300 python -W ignore sc.py out th:D:3 ; true
q0	timeout 3300 python -W ignore sc.py out th:Q:0 --plant; timeout 3300 python -W ignore sc.py out th:C:5 ; true
q1	timeout 3300 python -W ignore sc.py out th:Q:1 ; timeout 3300 python -W ignore sc.py out th:C:6 ; true
q2	timeout 3300 python -W ignore sc.py out th:Q:2 ; timeout 3300 python -W ignore sc.py out th:C:7 ; true
q3	timeout 3300 python -W ignore sc.py out th:Q:3 ; timeout 3300 python -W ignore sc.py out th:C:8 ; true
q4	timeout 3300 python -W ignore sc.py out th:Q:4 ; timeout 3300 python -W ignore sc.py out th:C:9 ; true
q5	timeout 3300 python -W ignore sc.py out th:Q:5 ; timeout 3300 python -W ignore sc.py out th:C:0 --plant; true
q6	timeout 3300 python -W ignore sc.py out th:Q:6 ; timeout 3300 python -W ignore sc.py out th:C:1 ; true
q7	timeout 3300 python -W ignore sc.py out th:Q:7 ; timeout 3300 python -W ignore sc.py out th:C:2 ; true
q8	timeout 3300 python -W ignore sc.py out th:Q:8 ; timeout 3300 python -W ignore sc.py out th:C:3 ; true
q9	timeout 3300 python -W ignore sc.py out th:Q:9 ; timeout 3300 python -W ignore sc.py out th:C:4 ; true
