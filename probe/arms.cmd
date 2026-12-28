linbox	python -W ignore steps.py box 1 1 24 ;  python -W ignore steps.py box 1 4 24
linplate	python -W ignore steps.py plate 1 1 24 ;  python -W ignore steps.py plate 1 4 24
linnear	python -W ignore steps.py near 1 1 24 ;  python -W ignore steps.py near 1 4 24
quadbox	MT3_LAYD=2 python -W ignore steps.py box 1 1 24 ; MT3_LAYD=2 python -W ignore steps.py box 1 4 24
quadplate	MT3_LAYD=2 python -W ignore steps.py plate 1 1 24 ; MT3_LAYD=2 python -W ignore steps.py plate 1 4 24
quadnear	MT3_LAYD=2 python -W ignore steps.py near 1 1 24 ; MT3_LAYD=2 python -W ignore steps.py near 1 4 24
lenbox	MT3_LAYN=1 python -W ignore steps.py box 1 1 24 ; MT3_LAYN=1 python -W ignore steps.py box 1 4 24
lenplate	MT3_LAYN=1 python -W ignore steps.py plate 1 1 24 ; MT3_LAYN=1 python -W ignore steps.py plate 1 4 24
lennear	MT3_LAYN=1 python -W ignore steps.py near 1 1 24 ; MT3_LAYN=1 python -W ignore steps.py near 1 4 24
bothbox	MT3_LAYN=1 MT3_LAYD=2 python -W ignore steps.py box 1 1 24 ; MT3_LAYN=1 MT3_LAYD=2 python -W ignore steps.py box 1 4 24
bothplate	MT3_LAYN=1 MT3_LAYD=2 python -W ignore steps.py plate 1 1 24 ; MT3_LAYN=1 MT3_LAYD=2 python -W ignore steps.py plate 1 4 24
bothnear	MT3_LAYN=1 MT3_LAYD=2 python -W ignore steps.py near 1 1 24 ; MT3_LAYN=1 MT3_LAYD=2 python -W ignore steps.py near 1 4 24
