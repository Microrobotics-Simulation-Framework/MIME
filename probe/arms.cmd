m50	MT2_FINE=1 python -W ignore mjudge.py mform_r6mt2 .5 .37 .21 out.jsonl march:A1_shrink_inward
m51	MT2_FINE=1 python -W ignore mjudge.py mform_r6mt2 .5 .37 .21 out.jsonl march:A2_shrink_flat
m52	MT2_FINE=1 python -W ignore mjudge.py mform_r6mt2 .5 .37 .21 out.jsonl march:A3_shrink_corner
m53	MT2_FINE=1 python -W ignore mjudge.py mform_r6mt2 .5 .37 .21 out.jsonl march:B1_rigid_carried
m54	MT2_FINE=1 python -W ignore mjudge.py mform_r6mt2 .5 .37 .21 out.jsonl march:B2_soft_carried
m55	MT2_FINE=1 python -W ignore mjudge.py mform_r6mt2 .5 .37 .21 out.jsonl march:B3_sheet_by_wall
m56	MT2_FINE=1 python -W ignore mjudge.py mform_r6mt2 .5 .37 .21 out.jsonl march:D1_left_alone
m57	MT2_FINE=1 python -W ignore mjudge.py mform_r6mt2 .5 .37 .21 out.jsonl march:E1_small_moves
pts1	MT2_NQ=9 MT2_FINE=1.6 python -W ignore mjudge.py mform_r6mt2 1 .37 .21 out.jsonl M_1e2 M_1e4 J1_soft_stiff T4v_p05_gap_p03 K2_box_gap_p1 C3_gap_p01 S1_disc_flat fresh:1798412648:P_lies
e1	MT2_FINE=2 python -W ignore mjudge.py mform_r6mt2 1 .37 .21 out.jsonl march:E1_small_moves
