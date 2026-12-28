p6	python -W ignore helper.py out.jsonl pads:1e-5:1e6 pads:1e-6:1e6
p1	python -W ignore helper.py out.jsonl pads:1e-6:100 floor:1e-6:1e6
d6	python -W ignore helper.py out.jsonl disc:1e-4:1e6 disc:1e-6:1e6
d1	python -W ignore helper.py out.jsonl disc:1e-6:100 short:.01:1e-6:100
