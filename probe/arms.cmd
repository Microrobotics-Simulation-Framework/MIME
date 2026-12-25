causea1	mkdir -p out && python run.py out/causea1.jsonl causea 0.3,0.1,3e-2,1e-2,1e-3 r=1e2,1e4,1e6 ctl=1
causea2	mkdir -p out && python run.py out/causea2.jsonl causea 1e-4,1e-5,1e-6 r=1e2,1e4,1e6
causea3	mkdir -p out && python run.py out/causea3.jsonl causea 1e-8,1e-10,1e-12 r=1e2,1e4,1e6
throatl1	mkdir -p out && python run.py out/throatl1.jsonl throatl 0.3,0.1,5e-2,3e-2 ctl=1
throatl2	mkdir -p out && python run.py out/throatl2.jsonl throatl 1e-2,3e-3,1e-3
throatl3	mkdir -p out && python run.py out/throatl3.jsonl throatl 1e-4,1e-5,1e-6
pistonc4	mkdir -p out && python run.py out/pistonc4.jsonl pistonc 0.15,0.1,5e-2,3e-2 r=1e2,1e4,1e6
pistonc5	mkdir -p out && python run.py out/pistonc5.jsonl pistonc 1e-2,3e-3,1e-3 r=1e2,1e4,1e6
spfilm	mkdir -p out && python run.py out/spfilm.jsonl film 3e-2 r=1,1e2,1e4,1e6,1e8 spec=1 f32=1 ctl=1
spcorner	mkdir -p out && python run.py out/spcorner.jsonl corner 1e-3 r=1,1e2,1e4,1e6,1e8 spec=1 f32=1 ctl=1
spcausea	mkdir -p out && python run.py out/spcausea.jsonl causea 1e-3 r=1,1e2,1e4,1e6,1e8 spec=1
mxplain0	mkdir -p out && python run.py out/mxplain0.jsonl plain 0 r=1e4 mixed=1
mxfilm3em2	mkdir -p out && python run.py out/mxfilm3em2.jsonl film 3e-2 r=1e4 mixed=1
mxbirth1em3	mkdir -p out && python run.py out/mxbirth1em3.jsonl birth 1e-3 r=1e4 mixed=1
mxbirth1em5	mkdir -p out && python run.py out/mxbirth1em5.jsonl birth 1e-5 r=1e4 mixed=1
mxcausea1em3	mkdir -p out && python run.py out/mxcausea1em3.jsonl causea 1e-3 r=1e4 mixed=1
ldbirth	mkdir -p out && python run.py out/ldbirth.jsonl birth 1e-6 r=1e4 ld=120
ldstrip	mkdir -p out && python run.py out/ldstrip.jsonl strip 1e-6 r=1e4 ld=120
ldcorner	mkdir -p out && python run.py out/ldcorner.jsonl corner 1e-6 r=1e4 ld=120
dqplain	mkdir -p out && python run.py out/dqplain.jsonl plain 0 r=1e4,1e6 drop=0.9,0.5,0.1
dqfilm	mkdir -p out && python run.py out/dqfilm.jsonl film 3e-2 r=1e4,1e6 drop=0.9,0.5,0.1
dqcausea	mkdir -p out && python run.py out/dqcausea.jsonl causea 1e-3 r=1e4,1e6 drop=0.9,0.5,0.1
man6	mkdir -p out && python run.py out/man6.jsonl plainn 0 r=1e2,1e4 mass=0,1,1e2,1e4 N=6
man12	mkdir -p out && python run.py out/man12.jsonl plainn 0 r=1e2,1e4 mass=0,1,1e2,1e4 N=12
man24	mkdir -p out && python run.py out/man24.jsonl plainn 0 r=1e2,1e4 mass=0,1,1e2,1e4 N=24
dual	mkdir -p out && python run.py out/dual.jsonl plain 0 r=1e2,1e4 dual=1
dualp	mkdir -p out && python run.py out/dualp.jsonl piston 3e-2 r=1e2,1e4 dual=1
dualt	mkdir -p out && python run.py out/dualt.jsonl throatl 1e-2,1e-3 r=1e2,1e4 dual=1
