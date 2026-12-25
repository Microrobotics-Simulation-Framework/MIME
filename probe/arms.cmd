g0	mkdir -p out && python face.py out/g0.jsonl fr:0,fr:6,fr:12,fr:18,fr:24,fr:30,fr:36,dd:vertex 0.3,1e-2,1e-4,1e-6,1e-8,1e-10,1e-12 bw,bwi
g1	mkdir -p out && python face.py out/g1.jsonl fr:1,fr:7,fr:13,fr:19,fr:25,fr:31,fr:37,two:face 0.3,1e-2,1e-4,1e-6,1e-8,1e-10,1e-12 bw,bwi
g2	mkdir -p out && python face.py out/g2.jsonl fr:2,fr:8,fr:14,fr:20,fr:26,fr:32,fr:38,tt:face 0.3,1e-2,1e-4,1e-6,1e-8,1e-10,1e-12 bw,bwi
g3	mkdir -p out && python face.py out/g3.jsonl fr:3,fr:9,fr:15,fr:21,fr:27,fr:33,fr:39,dw:hang 0.3,1e-2,1e-4,1e-6,1e-8,1e-10,1e-12 bw,bwi
g4	mkdir -p out && python face.py out/g4.jsonl fr:4,fr:10,fr:16,fr:22,fr:28,fr:34,dd:face,plate:face 0.3,1e-2,1e-4,1e-6,1e-8,1e-10,1e-12 bw,bwi
g5	mkdir -p out && python face.py out/g5.jsonl fr:5,fr:11,fr:17,fr:23,fr:29,fr:35,dd:end,plate:hang 0.3,1e-2,1e-4,1e-6,1e-8,1e-10,1e-12 bw,bwi
