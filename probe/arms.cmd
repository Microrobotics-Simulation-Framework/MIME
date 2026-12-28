p	python -W ignore mjudge.py mform_r6mt3 1 .37 .21 out.jsonl P1_gap_1e1 P1_gap_1e3 P1_gap_1e5 P2_lies J3_soft_porous ; python -W ignore mjudge.py mform_r6mt3 .5 .37 .21 out.jsonl P1_gap_1e1 P1_gap_1e3 P1_gap_1e5 P2_lies J3_soft_porous
m10	python -W ignore mjudge.py mform_r6mt3 1 .37 .21 out.jsonl march:A1_shrink_inward
m11	python -W ignore mjudge.py mform_r6mt3 1 .37 .21 out.jsonl march:A2_shrink_flat
m12	python -W ignore mjudge.py mform_r6mt3 1 .37 .21 out.jsonl march:A3_shrink_corner
m13	python -W ignore mjudge.py mform_r6mt3 1 .37 .21 out.jsonl march:B1_rigid_carried
m14	python -W ignore mjudge.py mform_r6mt3 1 .37 .21 out.jsonl march:B2_soft_carried
m15	python -W ignore mjudge.py mform_r6mt3 1 .37 .21 out.jsonl march:B3_sheet_by_wall
m16	python -W ignore mjudge.py mform_r6mt3 1 .37 .21 out.jsonl march:D1_left_alone
m17	python -W ignore mjudge.py mform_r6mt3 1 .37 .21 out.jsonl march:E1_small_moves
e1	python -W ignore steps.py box 1 1 24 ; python -W ignore steps.py box 1 4 24 ; python -W ignore steps.py plate 1 1 24 ; python -W ignore steps.py plate 1 4 24
m50	python -W ignore mjudge.py mform_r6mt3 .5 .37 .21 out.jsonl march:A1_shrink_inward
m51	python -W ignore mjudge.py mform_r6mt3 .5 .37 .21 out.jsonl march:A2_shrink_flat
m52	python -W ignore mjudge.py mform_r6mt3 .5 .37 .21 out.jsonl march:A3_shrink_corner
m53	python -W ignore mjudge.py mform_r6mt3 .5 .37 .21 out.jsonl march:B1_rigid_carried
m54	python -W ignore mjudge.py mform_r6mt3 .5 .37 .21 out.jsonl march:B2_soft_carried
m55	python -W ignore mjudge.py mform_r6mt3 .5 .37 .21 out.jsonl march:B3_sheet_by_wall
m56	python -W ignore mjudge.py mform_r6mt3 .5 .37 .21 out.jsonl march:D1_left_alone
m57	python -W ignore mjudge.py mform_r6mt3 .5 .37 .21 out.jsonl march:E1_small_moves
e5	python -W ignore steps.py box .5 1 24 ; python -W ignore steps.py box .5 4 24 ; python -W ignore steps.py plate .5 1 24 ; python -W ignore steps.py plate .5 4 24
f10	python -W ignore mjudge.py mform_r6mt3 1 .37 .21 out.jsonl fresh:21:S_egg_flat fresh:21:S_bent_flat fresh:21:T_c_free fresh:21:T_v_lies fresh:21:M_mid fresh:21:P_lies fresh:21:J_soft_rigid fresh:21:C_gap fresh:22:S_bar_corner fresh:22:S_resists fresh:22:T_v_gap1 fresh:22:T_c_lies fresh:22:M_high fresh:22:Q_slot fresh:22:J_soft_porous fresh:22:K_tri_gap
f11	python -W ignore mjudge.py mform_r6mt3 1 .37 .21 out.jsonl fresh:21:S_bar_corner fresh:21:S_resists fresh:21:T_v_gap1 fresh:21:T_c_lies fresh:21:M_high fresh:21:Q_slot fresh:21:J_soft_porous fresh:21:K_tri_gap fresh:22:S_egg_inward fresh:22:S_pair_closed fresh:22:T_v_gap2 fresh:22:T_bent fresh:22:M_drop fresh:22:Q_soft fresh:22:J_on_wall fresh:22:K_box_gap
f12	python -W ignore mjudge.py mform_r6mt3 1 .37 .21 out.jsonl fresh:21:S_egg_inward fresh:21:S_pair_closed fresh:21:T_v_gap2 fresh:21:T_bent fresh:21:M_drop fresh:21:Q_soft fresh:21:J_on_wall fresh:21:K_box_gap fresh:22:S_tri_inward fresh:22:T_v_free fresh:22:T_c_gap fresh:22:M_low fresh:22:P_gap fresh:22:J_soft_stiff fresh:22:C_flat
f13	python -W ignore mjudge.py mform_r6mt3 1 .37 .21 out.jsonl fresh:21:S_tri_inward fresh:21:T_v_free fresh:21:T_c_gap fresh:21:M_low fresh:21:P_gap fresh:21:J_soft_stiff fresh:21:C_flat fresh:22:S_egg_flat fresh:22:S_bent_flat fresh:22:T_c_free fresh:22:T_v_lies fresh:22:M_mid fresh:22:P_lies fresh:22:J_soft_rigid fresh:22:C_gap
