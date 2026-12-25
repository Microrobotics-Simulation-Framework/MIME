weakt	python weak.py throatl 0.3,0.1,5e-2,3e-2,1e-2,3e-3,1e-3 > weakt.txt && mkdir -p out && cp weakt.txt out/
weakc	python weak.py causea 1e-2,1e-3,1e-4 > weakc.txt && python weak.py pistonc 0.1,3e-2,1e-2 >> weakc.txt && python weak.py plain 0 >> weakc.txt && mkdir -p out && cp weakc.txt out/
visc3	mkdir -p out && python run.py out/visc3.jsonl plain 0 r=1e2,1e4 visc=1e3
visc6	mkdir -p out && python run.py out/visc6.jsonl plain 0 r=1e2,1e4 visc=1e6
viscm6	mkdir -p out && python run.py out/viscm6.jsonl plain 0 r=1e2,1e4 visc=1e-6
