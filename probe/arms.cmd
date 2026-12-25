wv6	mkdir -p out && python run.py --case wavy:6:0.03 --n 4 8 16 32 64 --arm plain --out out/wv6.jsonl
wv13	mkdir -p out && python run.py --case wavy:13:0.03 --n 4 8 16 32 64 --arm plain --out out/wv13.jsonl
wv25	mkdir -p out && python run.py --case wavy:25:0.03 --n 4 8 16 32 64 --arm plain --out out/wv25.jsonl
wv50	mkdir -p out && python run.py --case wavy:50:0.03 --n 4 8 16 32 64 --arm plain --out out/wv50.jsonl
wv100	mkdir -p out && python run.py --case wavy:100:0.03 --n 4 8 16 32 64 --arm plain --out out/wv100.jsonl
rd97	mkdir -p out && python run.py --case rd:0.97 --n 4 8 16 --arm plain --out out/rd97.jsonl
rd100	mkdir -p out && python run.py --case rd:1.0 --n 4 8 16 --arm plain --out out/rd100.jsonl
rd103	mkdir -p out && python run.py --case rd:1.03 --n 4 8 16 --arm plain --out out/rd103.jsonl
