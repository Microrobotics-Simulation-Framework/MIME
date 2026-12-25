dw3	mkdir -p out && python lad2.py out/dw3.jsonl dw 1e-3 q4,q8,q16,q32 0,1,2,3,4,5,6,7,8,9,10,11,12 leak
dw4	mkdir -p out && python lad2.py out/dw4.jsonl dw 1e-4 q4,q8,q16,q32 0,1,2,3,4,5,6,7,8,9,10,11,12 leak
dw5	mkdir -p out && python lad2.py out/dw5.jsonl dw 1e-5 q4,q8,q16,q32 0,1,2,3,4,5,6,7,8,9,10,11,12 leak
dw6	mkdir -p out && python lad2.py out/dw6.jsonl dw 1e-6 q4,q8,q16,q32 0,1,2,3,4,5,6,7,8,9,10,11,12 leak
dw7	mkdir -p out && python lad2.py out/dw7.jsonl dw 1e-7 q4,q8,q16,q32 0,1,2,3,4,5,6,7,8,9,10,11,12 leak
jb1	mkdir -p out && python lad2.py out/jb1.jsonl jb 1e-1 P4,P8,S4,S8,P16,S16,P32 0,1,2,3
jb2	mkdir -p out && python lad2.py out/jb2.jsonl jb 1e-2 P4,P8,S4,S8,P16,S16,P32 0,1,2,3
jb3	mkdir -p out && python lad2.py out/jb3.jsonl jb 1e-3 P4,P8,S4,S8,P16,S16,P32 0,1,2,3
jb4	mkdir -p out && python lad2.py out/jb4.jsonl jb 1e-4 P4,P8,S4,S8,P16,S16,P32 0,1,2,3
tw2	mkdir -p out && python lad2.py out/tw2.jsonl tw 1e-2 P4,P8,P16,S4,S8,S16,S32 0,1,2,3,4
tw3	mkdir -p out && python lad2.py out/tw3.jsonl tw 1e-3 P4,P8,P16,S4,S8,S16,S32 0,1,2,3,4
tw4	mkdir -p out && python lad2.py out/tw4.jsonl tw 1e-4 P4,P8,P16,S4,S8,S16,S32 0,1,2,3,4
tw5	mkdir -p out && python lad2.py out/tw5.jsonl tw 1e-5 P4,P8,P16,S4,S8,S16,S32 0,1,2,3,4
fw	mkdir -p out && python lad2.py out/fw.jsonl fw 1e-2,1e-3,1e-4,1e-5 P4,S4,S8,S16,S32 0,1,2,3,4
ww	mkdir -p out && python lad2.py out/ww.jsonl ww 1e-2,1e-3,1e-4,1e-5 P4,S4,S8,S16,S32 0,1,2,3,4
rd	mkdir -p out && python lad2.py out/rd.jsonl rd 1e-1,3e-2,1e-2 o0.8,o1.6,o3.2,o6.4,o12.8 1,2,3,4,5,6
