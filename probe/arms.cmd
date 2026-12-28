block-w	python -W ignore run.py out.jsonl flow:block:100:0:1 flow:block:10000:0:1 flow:block:100:1:1 flow:block:10000:1:1 flow:block:100:100:1 flow:block:10000:100:1 flow:block:100:10000:1 flow:block:10000:10000:1 flow:block:100:100000000:1 flow:block:10000:100000000:1
block-h1	python -W ignore run.py out.jsonl flow:block:1:0:.5 flow:block:1:1:.5 flow:block:1:100:.5 flow:block:100:0:.5
block-h2	python -W ignore run.py out.jsonl flow:block:100:1:.5 flow:block:100:10000:.5 flow:block:100:100000000:.5 flow:block:10000:100:.5
bent-w	python -W ignore run.py out.jsonl flow:bent:100:0:1 flow:bent:10000:0:1 flow:bent:100:1:1 flow:bent:10000:1:1 flow:bent:100:100:1 flow:bent:10000:100:1 flow:bent:100:10000:1 flow:bent:10000:10000:1 flow:bent:100:100000000:1 flow:bent:10000:100000000:1
bent-h1	python -W ignore run.py out.jsonl flow:bent:1:0:.5 flow:bent:1:1:.5 flow:bent:1:100:.5 flow:bent:100:0:.5
bent-h2	python -W ignore run.py out.jsonl flow:bent:100:1:.5 flow:bent:100:10000:.5 flow:bent:100:100000000:.5 flow:bent:10000:100:.5
L-h	python -W ignore run.py out.jsonl flow:L:100:0:.5 flow:L:100:1:.5 flow:L:100:100:.5 flow:L:100:10000:.5
post-h	python -W ignore run.py out.jsonl flow:post:100:0:.5 flow:post:100:1:.5 flow:post:100:100:.5 flow:post:100:10000:.5
pair-h	python -W ignore run.py out.jsonl flow:pair:100:0:.5 flow:pair:100:1:.5 flow:pair:100:100:.5 flow:pair:100:10000:.5
spw	python -W ignore run.py out.jsonl sponge:block:1:1:10:10 sponge:block:1:1000:10:10 sponge:block:1:10000000:10:10 sponge:bent:1:1:10:10 sponge:bent:1:1000:10:10 sponge:bent:1:10000000:10:10 sponge:L:1:1:10:10 sponge:L:1:1000:10:10 sponge:L:1:10000000:10:10
sph	python -W ignore run.py out.jsonl sponge:block:.5:1000:10:10 sponge:bent:.5:1000:10:10 sponge:bent:.5:10000000:10:10 sponge:L:.5:1000:10:10
p-bent	python -W ignore run.py out.jsonl plain:bent:.01:1 plain:bent:.01:.5 plain:bent:1:1 plain:bent:1:.5 plain:bent:100:1 plain:bent:100:.5 plain:bent:10000:1 plain:bent:10000:.5 plain:bent:100:1:turned plain:bent:100:.5:turned
p-L	python -W ignore run.py out.jsonl plain:L:.01:1 plain:L:.01:.5 plain:L:1:1 plain:L:1:.5 plain:L:100:1 plain:L:100:.5 plain:L:10000:1 plain:L:10000:.5 plain:L:100:1:turned plain:L:100:.5:turned
p-post	python -W ignore run.py out.jsonl plain:post:.01:1 plain:post:.01:.5 plain:post:1:1 plain:post:1:.5 plain:post:100:1 plain:post:100:.5 plain:post:10000:1 plain:post:10000:.5 plain:post:100:1:turned plain:post:100:.5:turned
p-pair	python -W ignore run.py out.jsonl plain:pair:.01:1 plain:pair:.01:.5 plain:pair:1:1 plain:pair:1:.5 plain:pair:100:1 plain:pair:100:.5 plain:pair:10000:1 plain:pair:10000:.5 plain:pair:100:1:turned plain:pair:100:.5:turned
thin	python -W ignore run.py out.jsonl flow:thin:100:0:1 flow:thin:100:1:1 flow:thin:100:100:1 flow:thin:100:10000:1 flow:thin:100:100000000:1 flow:thinner:100:0:1 flow:thinner:100:1:1 flow:thinner:100:100:1 flow:thinner:100:10000:1 flow:thinner:100:100000000:1
thinh	python -W ignore run.py out.jsonl flow:thin:100:0:.5 flow:thin:100:1:.5 flow:thin:100:100:.5 flow:thin:100:10000:.5
sheeth	python -W ignore run.py out.jsonl flow:thinner:100:0:.5 flow:thinner:100:1:.5 flow:thinner:100:100:.5 flow:thinner:100:10000:.5
Lpost	python -W ignore run.py out.jsonl flow:L:100:0:1 flow:L:100:1:1 flow:L:100:100:1 flow:L:100:10000:1 flow:L:100:100000000:1 flow:post:100:0:1 flow:post:100:1:1 flow:post:100:100:1 flow:post:100:10000:1 flow:post:100:100000000:1
pairbare	python -W ignore run.py out.jsonl flow:pair:100:0:1 flow:pair:100:1:1 flow:pair:100:100:1 flow:pair:100:10000:1 flow:pair:100:100000000:1 bare:block:1:1:1 bare:bent:1:1:1 plain:bent:.01:1:nostill plain:L:.01:1:nostill
