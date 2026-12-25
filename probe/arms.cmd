birth1	mkdir -p out && python run.py out/birth1.jsonl birth 0.3,0.1,3e-2,1e-2,1e-3 ctl=1
birth2	mkdir -p out && python run.py out/birth2.jsonl birth 1e-4,1e-5,1e-6
birth3	mkdir -p out && python run.py out/birth3.jsonl birth 1e-8,1e-10,1e-12
film1	mkdir -p out && python run.py out/film1.jsonl film 0.3,0.1,3e-2,1e-2,1e-3 ctl=1
film2	mkdir -p out && python run.py out/film2.jsonl film 1e-4,1e-5,1e-6
film3	mkdir -p out && python run.py out/film3.jsonl film 1e-8,1e-10,1e-12
strip1	mkdir -p out && python run.py out/strip1.jsonl strip 0.3,0.1,3e-2,1e-2,1e-3 ctl=1
strip2	mkdir -p out && python run.py out/strip2.jsonl strip 1e-4,1e-5,1e-6
strip3	mkdir -p out && python run.py out/strip3.jsonl strip 1e-8,1e-10,1e-12
corner1	mkdir -p out && python run.py out/corner1.jsonl corner 0.3,0.1,3e-2,1e-2,1e-3 ctl=1
corner2	mkdir -p out && python run.py out/corner2.jsonl corner 1e-4,1e-5,1e-6
corner3	mkdir -p out && python run.py out/corner3.jsonl corner 1e-8,1e-10,1e-12
throat1	mkdir -p out && python run.py out/throat1.jsonl throat 0.3,0.1,3e-2,1e-2,1e-3 ctl=1
throat2	mkdir -p out && python run.py out/throat2.jsonl throat 1e-4,1e-5,1e-6
throat3	mkdir -p out && python run.py out/throat3.jsonl throat 1e-8,1e-10,1e-12
throatc1	mkdir -p out && python run.py out/throatc1.jsonl throatc 0.3,0.1,3e-2,1e-2,1e-3 ctl=1
throatc2	mkdir -p out && python run.py out/throatc2.jsonl throatc 1e-4,1e-5,1e-6
throatc3	mkdir -p out && python run.py out/throatc3.jsonl throatc 1e-8,1e-10,1e-12
sliver1	mkdir -p out && python run.py out/sliver1.jsonl sliver 0.3,0.1,3e-2,1e-2,1e-3 ctl=1
sliver2	mkdir -p out && python run.py out/sliver2.jsonl sliver 1e-4,1e-5,1e-6
sliver3	mkdir -p out && python run.py out/sliver3.jsonl sliver 1e-8,1e-10,1e-12
piston1	mkdir -p out && python run.py out/piston1.jsonl piston 0.3,0.1,3e-2,1e-2,1e-3 ctl=1
piston2	mkdir -p out && python run.py out/piston2.jsonl piston 1e-4,1e-5,1e-6
piston3	mkdir -p out && python run.py out/piston3.jsonl piston 1e-8,1e-10,1e-12
pistonc1	mkdir -p out && python run.py out/pistonc1.jsonl pistonc 0.1,3e-2,1e-2,1e-3 ctl=1
pistonc2	mkdir -p out && python run.py out/pistonc2.jsonl pistonc 1e-4,1e-5,1e-6
pistonc3	mkdir -p out && python run.py out/pistonc3.jsonl pistonc 1e-8,1e-10,1e-12
birthm	mkdir -p out && python run.py out/birthm.jsonl birth -1e-3,-1e-6,-1e-9,1e-9,1e-7
spplain0	mkdir -p out && python run.py out/spplain0.jsonl plain 0 r=1,1e2,1e4,1e6,1e8 spec=1 f32=1 ctl=1
spfilm3em2	mkdir -p out && python run.py out/spfilm3em2.jsonl film 3e-2 r=1,1e2,1e4,1e6,1e8 spec=1 f32=1 ctl=1
spcorner1em3	mkdir -p out && python run.py out/spcorner1em3.jsonl corner 1e-3 r=1,1e2,1e4,1e6,1e8 spec=1 f32=1 ctl=1
spthroat1em2	mkdir -p out && python run.py out/spthroat1em2.jsonl throat 1e-2 r=1,1e2,1e4,1e6,1e8 spec=1 f32=1 ctl=1
spsliver1em3	mkdir -p out && python run.py out/spsliver1em3.jsonl sliver 1e-3 r=1,1e2,1e4,1e6,1e8 spec=1 f32=1 ctl=1
spbirth1em3	mkdir -p out && python run.py out/spbirth1em3.jsonl birth 1e-3 r=1,1e2,1e4,1e6,1e8 spec=1 f32=1 ctl=1
sppiston3em2	mkdir -p out && python run.py out/sppiston3em2.jsonl piston 3e-2 r=1,1e2,1e4,1e6,1e8 spec=1 f32=1 ctl=1
spbirth1em5	mkdir -p out && python run.py out/spbirth1em5.jsonl birth 1e-5 r=1,1e2,1e4,1e6,1e8 spec=1 f32=1 ctl=1
drplain	mkdir -p out && python run.py out/drplain.jsonl plain 0 r=1e2,1e4,1e6 drop=1e-1,1e-2,1e-6
drfilm	mkdir -p out && python run.py out/drfilm.jsonl film 3e-2 r=1e2,1e4,1e6 drop=1e-1,1e-2,1e-6
drpiston	mkdir -p out && python run.py out/drpiston.jsonl piston 3e-2 r=1e2,1e4,1e6 drop=1e-1,1e-2,1e-6
drthroat	mkdir -p out && python run.py out/drthroat.jsonl throat 1e-2 r=1e2,1e4,1e6 drop=1e-1,1e-2,1e-6
maplain	mkdir -p out && python run.py out/maplain.jsonl plain 0 r=1e2,1e4,1e6 mass=1,1e2,1e4,1e6
mafilm	mkdir -p out && python run.py out/mafilm.jsonl film 3e-2 r=1e2,1e4,1e6 mass=1,1e2,1e4,1e6
