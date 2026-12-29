from att import *
t='cup:1e-3:100'
for nm,o,kw in (('as is',{},{}),):
    if nm=='nomarks': o={}; import att; att.MK=()
    else: att.MK=(.2,.04,.008,.0016,.00032,6.4e-5,1.28e-5,2.56e-6); o=dict(f=.5)
    r=build(t,o); L=lds(r); R=truth(r,t,o,L,2.,3); s=form(r,t,o,L,1.,1,5); print(nm,s.n,dict(zip(r.names,dp(s.P,R.P).round(2))),flush=True)
