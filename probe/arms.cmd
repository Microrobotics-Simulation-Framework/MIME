block_st_rest	python -W ignore run.py out.jsonl one:block:1:0:0 one:block:100:0:0 one:block:1e4:0:0 one:block:1e6:0:0
bar_st_rest	python -W ignore run.py out.jsonl one:bar:1:0:0 one:bar:100:0:0 one:bar:1e4:0:0 one:bar:1e6:0:0
bar_be_rest	python -W ignore run.py out.jsonl one:bar:1:0.25:0 one:bar:1:0.5:0 one:bar:100:0.25:0 one:bar:100:0.5:0 one:bar:1e4:0.25:0 one:bar:1e4:0.5:0 one:bar:1e6:0.25:0 one:bar:1e6:0.5:0
sheet_st_rest	python -W ignore run.py out.jsonl one:sheet:1:0:0 one:sheet:100:0:0 one:sheet:1e4:0:0 one:sheet:1e6:0:0
sheet_be_rest	python -W ignore run.py out.jsonl one:sheet:1:0.25:0 one:sheet:1:0.5:0 one:sheet:100:0.25:0 one:sheet:100:0.5:0 one:sheet:1e4:0.25:0 one:sheet:1e4:0.5:0 one:sheet:1e6:0.25:0 one:sheet:1e6:0.5:0
thin_st_rest	python -W ignore run.py out.jsonl one:thin:1:0:0 one:thin:100:0:0 one:thin:1e4:0:0 one:thin:1e6:0:0
thin_be_rest	python -W ignore run.py out.jsonl one:thin:1:0.25:0 one:thin:1:0.5:0 one:thin:100:0.25:0 one:thin:100:0.5:0 one:thin:1e4:0.25:0 one:thin:1e4:0.5:0 one:thin:1e6:0.25:0 one:thin:1e6:0.5:0
dense_1e3	python -W ignore run.py out.jsonl one:block:100:0:1e3 one:bar:100:0.5:1e3 one:sheet:100:0:1e3 one:sheet:100:0.5:1e3
dense_1e4	python -W ignore run.py out.jsonl one:block:100:0:1e4 one:bar:100:0.5:1e4 one:sheet:100:0:1e4 one:sheet:100:0.5:1e4
shift	python -W ignore run.py out.jsonl shift:block:100:0:0:6 shift:block:100:0:1e3:6 shift:sheet:100:0.5:0:6 shift:sheet:100:0.5:1e3:6 shift:sheet:1e4:0.5:0:6 shift:sheet:1e4:0.5:1e3:6 shift:block:100:0:0:10 shift:block:100:0:1e3:10 shift:sheet:100:0.5:0:10 shift:sheet:100:0.5:1e3:10 shift:sheet:1e4:0.5:0:10 shift:sheet:1e4:0.5:1e3:10
bendpath	python -W ignore run.py out.jsonl bend:100:0:6 bend:100:1e3:6 bend:1e4:1e3:6 bend:100:0:10 bend:100:1e3:10 bend:1e4:1e3:10
gapb	python -W ignore run.py out.jsonl gap:block:100:0:0.3:0 gap:block:100:0:0.1:0 gap:block:100:0:0.03:0 gap:block:100:0:0.01:0 gap:block:100:0:0.003:0 gap:block:100:0.03:0.3:0 gap:block:100:0.03:0.1:0 gap:block:100:0.03:0.03:0 gap:block:100:0.03:0.01:0 gap:block:100:0.03:0.003:0
gaps	python -W ignore run.py out.jsonl gap:sheet:100:0:0.3:0 gap:sheet:100:0:0.1:0 gap:sheet:100:0:0.03:0 gap:sheet:100:0:0.01:0 gap:sheet:100:0:0.003:0 gap:sheet:100:0.03:0.3:0 gap:sheet:100:0.03:0.1:0 gap:sheet:100:0.03:0.03:0 gap:sheet:100:0.03:0.01:0 gap:sheet:100:0.03:0.003:0
hole	python -W ignore run.py out.jsonl hole:block:0.8 hole:block:0.6 hole:block:0.4 hole:block:0.3 hole:block:0.2 hole:block:0.1 hole:block:0.05 hole:block:0.03 hole:block:0.01 hole:block:0.003 hole:bar:0.8 hole:bar:0.6 hole:bar:0.4 hole:bar:0.3 hole:bar:0.2 hole:bar:0.1 hole:bar:0.05 hole:bar:0.03 hole:bar:0.01 hole:bar:0.003
solver	python -W ignore run.py out.jsonl solver:block:100:0:0:0 solver:block:100:0:0:1 solver:block:100:0:1e3:0 solver:block:100:0:1e3:1 solver:sheet:1e4:0.5:0:0 solver:sheet:1e4:0.5:0:1 solver:sheet:1e4:0.5:1e3:0 solver:sheet:1e4:0.5:1e3:1
