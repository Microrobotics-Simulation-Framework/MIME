s10	python -W ignore mjudge.py mform_zfrozen 1 .37 .21 out.jsonl S1_disc_flat S2_disc_corner S3_disc_inward S4_bar_flat S5_bent_flat S6_bent_inward S7_pair_closed S8_bar_resists P1_gap_1e1 P1_gap_1e3 P1_gap_1e5 P2_lies K1_disc_gap_p1 K2_box_gap_p1 K1_disc_gap_p01 K2_box_gap_p01 K1_disc_gap_p001 K2_box_gap_p001
s11	python -W ignore mjudge.py mform_zfrozen 1 .07 .63 out.jsonl S1_disc_flat S2_disc_corner S3_disc_inward S4_bar_flat S5_bent_flat S6_bent_inward S7_pair_closed S8_bar_resists P1_gap_1e1 P1_gap_1e3 P1_gap_1e5 P2_lies K1_disc_gap_p1 K2_box_gap_p1 K1_disc_gap_p01 K2_box_gap_p01 K1_disc_gap_p001 K2_box_gap_p001
m10	python -W ignore mjudge.py mform_zfrozen 1 .37 .21 out.jsonl march:A1_shrink_inward
m11	python -W ignore mjudge.py mform_zfrozen 1 .37 .21 out.jsonl march:A2_shrink_flat
m12	python -W ignore mjudge.py mform_zfrozen 1 .37 .21 out.jsonl march:A3_shrink_corner
m13	python -W ignore mjudge.py mform_zfrozen 1 .37 .21 out.jsonl march:B1_rigid_carried
m14	python -W ignore mjudge.py mform_zfrozen 1 .37 .21 out.jsonl march:E1_small_moves
s50	python -W ignore mjudge.py mform_zfrozen .5 .37 .21 out.jsonl S1_disc_flat S2_disc_corner S3_disc_inward S4_bar_flat S5_bent_flat S6_bent_inward S7_pair_closed S8_bar_resists P1_gap_1e1 P1_gap_1e3 P1_gap_1e5 P2_lies K1_disc_gap_p1 K2_box_gap_p1 K1_disc_gap_p01 K2_box_gap_p01 K1_disc_gap_p001 K2_box_gap_p001
s51	python -W ignore mjudge.py mform_zfrozen .5 .07 .63 out.jsonl S1_disc_flat S2_disc_corner S3_disc_inward S4_bar_flat S5_bent_flat S6_bent_inward S7_pair_closed S8_bar_resists P1_gap_1e1 P1_gap_1e3 P1_gap_1e5 P2_lies K1_disc_gap_p1 K2_box_gap_p1 K1_disc_gap_p01 K2_box_gap_p01 K1_disc_gap_p001 K2_box_gap_p001
m50	python -W ignore mjudge.py mform_zfrozen .5 .37 .21 out.jsonl march:A1_shrink_inward
m51	python -W ignore mjudge.py mform_zfrozen .5 .37 .21 out.jsonl march:A2_shrink_flat
m52	python -W ignore mjudge.py mform_zfrozen .5 .37 .21 out.jsonl march:A3_shrink_corner
m53	python -W ignore mjudge.py mform_zfrozen .5 .37 .21 out.jsonl march:B1_rigid_carried
m54	python -W ignore mjudge.py mform_zfrozen .5 .37 .21 out.jsonl march:E1_small_moves
r0	python -W ignore mmarch.py ref A1_shrink_inward .45
r1	python -W ignore mmarch.py ref A2_shrink_flat .45
r2	python -W ignore mmarch.py ref A3_shrink_corner .45
r3	python -W ignore mmarch.py ref B1_rigid_carried .45
r4	python -W ignore mmarch.py ref B2_soft_carried .45
r5	python -W ignore mmarch.py ref B3_sheet_by_wall .45
r6	python -W ignore mmarch.py ref D1_left_alone .45
r7	python -W ignore mmarch.py ref E1_small_moves .45
