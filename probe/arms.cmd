sh_dfloor	python -W ignore share_table.py out.jsonl dfloor
sh_discs	python -W ignore share_table.py out.jsonl discs
sh_floor	python -W ignore share_table.py out.jsonl floor
sh_boxes	python -W ignore share_table.py out.jsonl boxes
bent_bar3	python -W ignore five.py out.jsonl bent:0:.25:1e4:3:1 bent:0:.25:1e6:3:1 bent:0:.5:1e4:3:1 bent:0:.5:1e6:3:1
bent_bar4	python -W ignore five.py out.jsonl bent:0:.25:1e4:4:1 bent:0:.25:1e6:4:1 bent:0:.5:1e4:4:1 bent:0:.5:1e6:4:1
bent_sheet3	python -W ignore five.py out.jsonl bent:1:.25:1e4:3:1 bent:1:.25:1e6:3:1 bent:1:.5:1e4:3:1 bent:1:.5:1e6:3:1
bent_sheet4	python -W ignore five.py out.jsonl bent:1:.25:1e4:4:1 bent:1:.25:1e6:4:1 bent:1:.5:1e4:4:1 bent:1:.5:1e6:4:1
bent_block	python -W ignore five.py out.jsonl bent:2:.25:1e6:4:1 bent:2:.5:1e6:4:1 bent:2:.5:1e6:3:1
sharp	python -W ignore five.py out.jsonl bent:0:.8:1e4:4:1 bent:0:1:1e4:4:1 bent:0:1.25:1e4:4:1 bent:0:1.6:1e4:4:1 bent:0:.8:1e4:4:.4 bent:0:1:1e4:4:.4 bent:0:1.25:1e4:4:.4 bent:0:1.6:1e4:4:.4
light	python -W ignore five.py out.jsonl light:1000:1 light:1000:0 light:10000:1 light:10000:0
midsheet	python -W ignore five.py out.jsonl mid:0:.1:0:100 mid:0:.03:0:100 mid:0:.01:0:100 mid:0:.03:1:100 mid:0:.01:1:100
midblock	python -W ignore five.py out.jsonl mid:1:.03:0:100 mid:1:.01:0:100 mid:1:.03:1:100 mid:1:.01:1:100 mid:1:.03:0:10
bars	python -W ignore five.py out.jsonl bars:.02:0 bars:.006:0 bars:.002:0 bars:.02:1 bars:.006:1 bars:.002:1
slide	python -W ignore kick.py out.jsonl slide:p:6:100 slidet:p:6:100 slidet:p:10:100
slide10	python -W ignore kick.py out.jsonl slide:p:10:100 slidet:p:16:60
sheets	python -W ignore kick.py out.jsonl sheets:p:6:100 sheets:p:10:100
discs	python -W ignore kick.py out.jsonl discs:F:4:100 discs:p:4:100 disc:F:6:100
control	python -W ignore kick.py out.jsonl straight:p:0:40 slidet:p:0:40
