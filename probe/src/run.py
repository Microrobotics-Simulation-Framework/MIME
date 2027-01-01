"""run.py: one scene file in, one json out.  python run.py SCENES.json NAME POINT STEP OUT.json [level=1 two=0 second=1 passes=2 steps=0 alarm=1 ...]"""
import sys, os, json, time, numpy as np
D = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [D]
import scene10 as sc, form as fo, step as st
KEYS = dict(law=int, wall=int, lay=float, m=int, mw=int, k=int, na=int, cd=float, cl=float, al=float, H=float, sw=float, sc=float, n=int, ns=int, sn=float, L=float, B=float, g=float, smax=float, L0=float, eps=float, theta=float, degree=int, second=int)
