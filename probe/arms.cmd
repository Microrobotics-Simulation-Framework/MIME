va	mkdir -p out && for c in h0L3 h10L3 h5L6; do python -W ignore var.py $c --out out/v$c.json || exit 1; done
vb	mkdir -p out && for c in h1L3 h3L3 h11L3; do python -W ignore var.py $c --out out/v$c.json || exit 1; done
