g_0p3	mkdir -p out && python film2.py out/g_0p3.jsonl g=0.3 h=1,2,4 arm=P,S,I,IF,L,LS,LSx place=0 && python film2.py out/g_0p3.jsonl g=0.3 h=1,2,4 arm=P,IF place=1
g_0p1	mkdir -p out && python film2.py out/g_0p1.jsonl g=0.1 h=1,2,4 arm=P,S,I,IF,L,LS,LSx place=0 && python film2.py out/g_0p1.jsonl g=0.1 h=1,2,4 arm=P,IF place=1
g_0p03	mkdir -p out && python film2.py out/g_0p03.jsonl g=0.03 h=1,2,4 arm=P,S,I,IF,L,LS,LSx place=0 && python film2.py out/g_0p03.jsonl g=0.03 h=1,2,4 arm=P,IF place=1
g_0p01	mkdir -p out && python film2.py out/g_0p01.jsonl g=0.01 h=1,2,4 arm=P,S,I,IF,L,LS,LSx place=0 && python film2.py out/g_0p01.jsonl g=0.01 h=1,2,4 arm=P,IF place=1
g_0p001	mkdir -p out && python film2.py out/g_0p001.jsonl g=0.001 h=1,2,4 arm=P,S,I,IF,L,LS,LSx place=0 && python film2.py out/g_0p001.jsonl g=0.001 h=1,2,4 arm=P,IF place=1
g_1em4	mkdir -p out && python film2.py out/g_1em4.jsonl g=1e-4 h=1,2,4 arm=P,S,I,IF,L,LS,LSx place=0 && python film2.py out/g_1em4.jsonl g=1e-4 h=1,2,4 arm=P,IF place=1
g_1em5	mkdir -p out && python film2.py out/g_1em5.jsonl g=1e-5 h=1,2,4 arm=P,S,I,IF,L,LS,LSx place=0 && python film2.py out/g_1em5.jsonl g=1e-5 h=1,2,4 arm=P,IF place=1
g_1em6	mkdir -p out && python film2.py out/g_1em6.jsonl g=1e-6 h=1,2,4 arm=P,S,I,IF,L,LS,LSx place=0 && python film2.py out/g_1em6.jsonl g=1e-6 h=1,2,4 arm=P,IF place=1
r8_0p3	mkdir -p out && python film2.py out/r8_0p3.jsonl g=0.3 h=8 arm=P,LS
r8_0p1	mkdir -p out && python film2.py out/r8_0p1.jsonl g=0.1 h=8 arm=P,LS
r8_0p03	mkdir -p out && python film2.py out/r8_0p03.jsonl g=0.03 h=8 arm=P,LS
r8_0p01	mkdir -p out && python film2.py out/r8_0p01.jsonl g=0.01 h=8 arm=P,LS
r8_0p001	mkdir -p out && python film2.py out/r8_0p001.jsonl g=0.001 h=8 arm=P,LS
r16_0p1	mkdir -p out && python film2.py out/r16_0p1.jsonl g=0.1 h=16 arm=LS,P
r16_0p03	mkdir -p out && python film2.py out/r16_0p03.jsonl g=0.03 h=16 arm=LS,P
r16_0p01	mkdir -p out && python film2.py out/r16_0p01.jsonl g=0.01 h=16 arm=LS,P
contact	mkdir -p out && python film2.py out/contact.jsonl g=0,1e-9 h=1,2,4 arm=P,S,I place=0 && python film2.py out/contact.jsonl g=0 h=1,2 arm=P place=1
off0	mkdir -p out && python film2.py out/off0.jsonl g=0.3,0.1,0.03,0.01,0.001,1e-5 h=1,2 arm=P,LS,IF,L fo=0.5 oyf=0.41
off1	mkdir -p out && python film2.py out/off1.jsonl g=0.3,0.1,0.03,0.01,0.001,1e-5 h=1,2 arm=P,LS,IF,L fo=0.05 oyf=0.41
off2	mkdir -p out && python film2.py out/off2.jsonl g=0.3,0.1,0.03,0.01,0.001,1e-5 h=1,2 arm=P,LS,IF,L fo=0.37 oyf=0.02
off3	mkdir -p out && python film2.py out/off3.jsonl g=0.3,0.1,0.03,0.01,0.001,1e-5 h=1,2 arm=P,LS,IF,L fo=0.93 oyf=0.77
