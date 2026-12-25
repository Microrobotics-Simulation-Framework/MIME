h0	mkdir -p out && python cost.py out/h0.jsonl c_ball_001 q=8,b=1 q=4,b=1
h1	mkdir -p out && python cost.py out/h1.jsonl c_ball_0003 q=8,b=1 q=4,b=1
h2	mkdir -p out && python cost.py out/h2.jsonl c_2ball_001 q=8,b=1 q=4,b=1
h3	mkdir -p out && python cost.py out/h3.jsonl c_2ball_003 q=8,b=1 q=4,b=1
h4	mkdir -p out && python cost.py out/h4.jsonl c_2cap_par_001 q=8,b=1 q=4,b=1
h5	mkdir -p out && python cost.py out/h5.jsonl c_2cap_par_01 q=8,b=1 q=4,b=1
h6	mkdir -p out && python cost.py out/h6.jsonl c_2cap_cross_001 q=8,b=1 q=4,b=1
h7	mkdir -p out && python cost.py out/h7.jsonl capsule_001_0 q=8,b=1 q=4,b=1
h8	mkdir -p out && python cost.py out/h8.jsonl capsule_003_1 q=8,b=1 q=4,b=1
h9	mkdir -p out && python cost.py out/h9.jsonl plate_001_0 q=16,b=1 q=8,b=1
h10	mkdir -p out && python cost.py out/h10.jsonl plate_003_0 q=16,b=1 q=8,b=1
h11	mkdir -p out && python cost.py out/h11.jsonl plate_01_0 q=16,b=1 q=8,b=1
h12	mkdir -p out && python cost.py out/h12.jsonl box_001_0 q=8,b=1 q=4,b=1
h13	mkdir -p out && python cost.py out/h13.jsonl box_01_1 q=8,b=1 q=4,b=1
h14	mkdir -p out && python cost.py out/h14.jsonl mixed_001_0 q=8,b=1 q=4,b=1
h15	mkdir -p out && python cost.py out/h15.jsonl two_001_0 q=8,b=1 q=4,b=1
nr11	mkdir -p out && python cntd.py out/nr11.json r11 8,1 4,1 2,1 2,.25 1,1 1,.125
nr13	mkdir -p out && python cntd.py out/nr13.json r13 2,1 1,1 1,.125
nr16	mkdir -p out && python cntd.py out/nr16.json r16 2,1 1,1
nr21	mkdir -p out && python cntd.py out/nr21.json r21 1,1 1,.125
np1	mkdir -p out && python cntd.py out/np1.json p1 2,1 2,.25 1,1
nf31	mkdir -p out && python cntd.py out/nf31.json f31 1,1 1,.125
