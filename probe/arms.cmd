g_bar-2_32	python t1d.py grid bar-2 32 4,2,1,0.5 1,0.5,0.25,0.125 PC
g_bar-2_64	python t1d.py grid bar-2 64 4,2,1,0.5 1,0.5,0.25,0.125 PC
g_bar-2_128	python t1d.py grid bar-2 128 4,2,1,0.5 1,0.5,0.25,0.125 PC
g_bar-1000_32	python t1d.py grid bar-1000 32 4,2,1,0.5 1,0.5,0.25,0.125 PC
g_bar-1000_64	python t1d.py grid bar-1000 64 4,2,1,0.5 1,0.5,0.25,0.125 PC
g_bar-1000_128	python t1d.py grid bar-1000 128 4,2,1,0.5 1,0.5,0.25,0.125 PC
g_gas-2_32	python t1d.py grid gas-2 32 4,2,1,0.5 1,0.5,0.25,0.125 PC
g_gas-2_64	python t1d.py grid gas-2 64 4,2,1,0.5 1,0.5,0.25,0.125 PC
g_gas-2_128	python t1d.py grid gas-2 128 4,2,1,0.5 1,0.5,0.25,0.125 PC
g_porous-2_32	python t1d.py grid porous-2 32 4,2,1,0.5 1,0.5,0.25,0.125 PC
g_porous-2_64	python t1d.py grid porous-2 64 4,2,1,0.5 1,0.5,0.25,0.125 PC
g_porous-2_128	python t1d.py grid porous-2 128 4,2,1,0.5 1,0.5,0.25,0.125 PC
g_vac_32	python t1d.py grid vac 32 4,2,1,0.5 1,0.5,0.25,0.125 PC
g_vac_64	python t1d.py grid vac 64 4,2,1,0.5 1,0.5,0.25,0.125 PC
g_vac_128	python t1d.py grid vac 128 4,2,1,0.5 1,0.5,0.25,0.125 PC
g_wall-2_32	python t1d.py grid wall-2 32 4,2,1,0.5 1,0.5,0.25,0.125 PC
g_wall-2_64	python t1d.py grid wall-2 64 4,2,1,0.5 1,0.5,0.25,0.125 PC
g_wall-2_128	python t1d.py grid wall-2 128 4,2,1,0.5 1,0.5,0.25,0.125 PC
f_gas-1	python t1d.py free gas-1 2 && python t1d.py free gas-1 1 && python t1d.py free gas-1 8
f_gas-2	python t1d.py free gas-2 2 && python t1d.py free gas-2 1 && python t1d.py free gas-2 8
f_bar-2	python t1d.py free bar-2 2 && python t1d.py free bar-2 1 && python t1d.py free bar-2 8
f_porous-2	python t1d.py free porous-2 2 && python t1d.py free porous-2 1 && python t1d.py free porous-2 8
f_vac	python t1d.py free vac 2 && python t1d.py free vac 1 && python t1d.py free vac 8
m_bar	python t1d.py mass bar-2 32 && python t1d.py mass bar-2 64 && python t1d.py mass gas-2 32
d_vac	python t1d.py dens vac 64 1 && python t1d.py dens vac 64 0.5 && python t1d.py dens bar-2 64 0.5
