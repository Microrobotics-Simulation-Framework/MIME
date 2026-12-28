f0	python -W ignore mjudge.py mform_r6mt3 1 .37 .21 out.jsonl S1_disc_flat T2v_free_p2 T4c_p05_gap_p1 M_1e1 Q2_disc_wall K1_disc_gap_p1 fresh:21:S_bent_flat fresh:21:T_bent fresh:21:J_soft_rigid fresh:22:S_tri_inward fresh:22:T_c_lies fresh:22:J_soft_stiff
f1	python -W ignore mjudge.py mform_r6mt3 1 .37 .21 out.jsonl S2_disc_corner T2c_free_p2 T5v_lies_p2 M_1e2 Q3_soft_wall K2_box_gap_p1 fresh:21:S_resists fresh:21:M_low fresh:21:J_soft_porous fresh:22:S_bent_flat fresh:22:T_bent fresh:22:J_soft_rigid
f2	python -W ignore mjudge.py mform_r6mt3 1 .37 .21 out.jsonl S3_disc_inward T2v_free_p05 T5c_lies_p05 M_1e4 J1_soft_stiff K1_disc_gap_p01 fresh:21:S_pair_closed fresh:21:M_mid fresh:21:J_on_wall fresh:22:S_resists fresh:22:M_low fresh:22:J_soft_porous
f3	python -W ignore mjudge.py mform_r6mt3 1 .37 .21 out.jsonl S4_bar_flat T2c_free_p05 T6v_edge_p2 M_1e6 J2_soft_rigid K2_box_gap_p01 fresh:21:T_v_free fresh:21:M_high fresh:21:C_flat fresh:22:S_pair_closed fresh:22:M_mid fresh:22:J_on_wall
f4	python -W ignore mjudge.py mform_r6mt3 1 .37 .21 out.jsonl S5_bent_flat T2c_closed_p05 T7v_bent_free P1_gap_1e1 J3_soft_porous K1_disc_gap_p001 fresh:21:T_c_free fresh:21:M_drop fresh:21:C_gap fresh:22:T_v_free fresh:22:M_high fresh:22:C_flat
f5	python -W ignore mjudge.py mform_r6mt3 1 .37 .21 out.jsonl S6_bent_inward T3v_p2_gap_p3 T7v_bent_gap_p03 P1_gap_1e3 J4_squeezed_stiff K2_box_gap_p001 fresh:21:T_v_gap1 fresh:21:P_gap fresh:21:K_tri_gap fresh:22:T_c_free fresh:22:M_drop fresh:22:C_gap
f6	python -W ignore mjudge.py mform_r6mt3 1 .37 .21 out.jsonl S7_pair_closed T3v_p2_gap_p1 T7c_bent_gap_p1 P1_gap_1e5 J5_stands_on_wall fresh:21:S_egg_flat fresh:21:T_v_gap2 fresh:21:P_lies fresh:21:K_box_gap fresh:22:T_v_gap1 fresh:22:P_gap fresh:22:K_tri_gap
f7	python -W ignore mjudge.py mform_r6mt3 1 .37 .21 out.jsonl S8_bar_resists T3v_p2_gap_p03 M_1e-2 P2_lies C1_flat fresh:21:S_bar_corner fresh:21:T_c_gap fresh:21:Q_slot fresh:22:S_egg_flat fresh:22:T_v_gap2 fresh:22:P_lies fresh:22:K_box_gap
f8	python -W ignore mjudge.py mform_r6mt3 1 .37 .21 out.jsonl T1v_free_1 T3v_p2_gap_p01 M_1e-1 Q1_slot_p3 C2_corner fresh:21:S_egg_inward fresh:21:T_v_lies fresh:21:Q_soft fresh:22:S_bar_corner fresh:22:T_c_gap fresh:22:Q_slot
f9	python -W ignore mjudge.py mform_r6mt3 1 .37 .21 out.jsonl T1c_free_1 T4v_p05_gap_p03 M_1e0 Q1_slot_p05 C3_gap_p01 fresh:21:S_tri_inward fresh:21:T_c_lies fresh:21:J_soft_stiff fresh:22:S_egg_inward fresh:22:T_v_lies fresh:22:Q_soft
m0	python -W ignore mjudge.py mform_r6mt3 1 .37 .21 out.jsonl march:A1_shrink_inward
m1	python -W ignore mjudge.py mform_r6mt3 1 .37 .21 out.jsonl march:A2_shrink_flat
m2	python -W ignore mjudge.py mform_r6mt3 1 .37 .21 out.jsonl march:A3_shrink_corner
m3	python -W ignore mjudge.py mform_r6mt3 1 .37 .21 out.jsonl march:B1_rigid_carried
m4	python -W ignore mjudge.py mform_r6mt3 1 .37 .21 out.jsonl march:B2_soft_carried
m5	python -W ignore mjudge.py mform_r6mt3 1 .37 .21 out.jsonl march:B3_sheet_by_wall
m6	python -W ignore mjudge.py mform_r6mt3 1 .37 .21 out.jsonl march:D1_left_alone
m7	python -W ignore mjudge.py mform_r6mt3 1 .37 .21 out.jsonl march:E1_small_moves
