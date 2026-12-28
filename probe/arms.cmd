g0	python -W ignore atrun.py mform_r6arc 1 .37 .21 out.jsonl ~step_grow2_3 ~step_grow2_4 ~step_bare_0
g1	python -W ignore atrun.py mform_r6arc 1 .37 .21 out.jsonl ~step_grow2_5 ~step_grow2_6 ~step_grow2_7
g2	python -W ignore atrun.py mform_r6arc .5 .37 .21 out.jsonl ~wall_165_1 ~wall_170_1 ~wall_172_1
g3	python -W ignore atrun.py mform_r6arc 1 .37 .21 out.jsonl sheetc_.05_1_.1@dl=.125 sheet_.01_100@dl=.125
g4	python -W ignore atrun.py mform_r6arc 1 .37 .21 out.jsonl ~onplate_1 ~onplate_1e4 ~onplate_1e6
g5	python -W ignore atrun.py mform_r6arc 1 .37 .21 out.jsonl ~step_peel_10 ~step_peel_50 ~step_peel_200
g6	python -W ignore atrun.py mform_r6arc .5 .37 .21 out.jsonl ~step_peel_1 ~step_peel_5 ~step_peel_50
g7	python -W ignore atrun.py mform_r6arc 1 .37 .21 out.jsonl ~M_1e6 ~M_1e6@cut=0.00000000000001 ~sheet_.05_1e6 ~sheet_.05_1e6@cut=0.00000000000001 ~two_340_1_1e6@cut=0.00000000000001
g8	python -W ignore atrun.py mform_r6arc .5 .37 .21 out.jsonl ~M_1e6 ~M_1e6@cut=0.00000000000001 ~sheet_.05_1e6 ~sheet_.05_1e6@cut=0.00000000000001 ~two_340_1e6_1
g9	python -W ignore atrun.py mform_r6arc 1 .37 .21 out.jsonl ~fold_.02_.02_1 ~fold_.05_.01_100 ~roll_.02_.05_10
