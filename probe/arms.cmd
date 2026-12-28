gs0	REP=1 python -W ignore run.py out.jsonl gap:sheet:100:0:0.3:0 gap:sheet:100:0:0.1:0 gap:sheet:100:0:0.03:0 gap:sheet:100:0:0.01:0 gap:sheet:100:0:0.003:0
gs03	REP=1 python -W ignore run.py out.jsonl gap:sheet:100:.03:0.3:0 gap:sheet:100:.03:0.1:0 gap:sheet:100:.03:0.03:0 gap:sheet:100:.03:0.01:0 gap:sheet:100:.03:0.003:0
gsx	REP=1 EXTRA='dict(hb=.25,px=5)' python -W ignore run.py out.jsonl gap:sheet:100:0:0.03:0 gap:sheet:100:0:0.003:0
gs4	REP=1 python -W ignore run.py out.jsonl gap:sheet:1e4:0:0.1:0 gap:sheet:1e4:0:0.03:0 gap:sheet:1e4:0:0.01:0 gap:sheet:1e4:0:0.003:0
gb0	REP=1 python -W ignore run.py out.jsonl gap:block:100:0:0.1:0 gap:block:100:0:0.03:0 gap:block:100:0:0.01:0 gap:block:100:0:0.003:0
gb03	REP=1 python -W ignore run.py out.jsonl gap:block:100:.03:0.1:0 gap:block:100:.03:0.03:0 gap:block:100:.03:0.01:0 gap:block:100:.03:0.003:0
gsd	python -W ignore run.py out.jsonl gap:sheet:100:0:0.3:1e3 gap:sheet:100:0:0.1:1e3 gap:sheet:100:0:0.03:1e3 gap:sheet:100:0:0.01:1e3
gst	REP=1 python -W ignore run.py out.jsonl gap:thin:100:0:0.1:0 gap:thin:100:0:0.03:0 gap:thin:100:0:0.01:0
one_block	REP=1 python -W ignore run.py out.jsonl one:block:1:0:0 one:block:100:0:0 one:block:1e4:0:0
one_bar	REP=1 python -W ignore run.py out.jsonl one:bar:1:0:0 one:bar:1:0.5:0 one:bar:100:0:0 one:bar:100:0.5:0 one:bar:1e4:0:0 one:bar:1e4:0.5:0
one_sheet	REP=1 python -W ignore run.py out.jsonl one:sheet:1:0:0 one:sheet:1:0.5:0 one:sheet:100:0:0 one:sheet:100:0.5:0 one:sheet:1e4:0:0 one:sheet:1e4:0.5:0
one_thin	REP=1 python -W ignore run.py out.jsonl one:thin:1:0:0 one:thin:1:0.5:0 one:thin:100:0:0 one:thin:100:0.5:0 one:thin:1e4:0:0 one:thin:1e4:0.5:0
shift	REP=1 python -W ignore run.py out.jsonl shift:block:100:0:0:6 shift:sheet:100:0.5:0:6 bend:100:0:6
hole	REP=1 python -W ignore run.py out.jsonl hole:bar:0.3 hole:bar:0.1 hole:bar:0.03 hole:bar:0.01 hole:bar:0.003
solver	python -W ignore run.py out.jsonl solver:block:100:0:0:0 solver:block:100:0:0:2 solver:block:100:0:1e3:0 solver:block:100:0:1e3:2 solver:sheet:1e4:0.5:0:0 solver:sheet:1e4:0.5:0:2 solver:sheet:1e4:0.5:1e3:0 solver:sheet:1e4:0.5:1e3:2
