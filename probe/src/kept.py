"""kept.py: run.py with the room's table kept under three coats"""
import os, sys
os.environ['ROOM3'] = '1'
import run
run.main(sys.argv[1:])
