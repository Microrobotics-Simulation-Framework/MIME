# graded triangle meshes by a size function (Triangle, repeated refinement)
import numpy as np, triangle
def refine(pts, seg, holes, h, q=28, it=14, c=.55, minh=0.):
    d = dict(vertices=pts, segments=seg)
    if len(holes): d['holes'] = np.array(holes)
    m = triangle.triangulate(d, 'pq%dY' % q)
    for k in range(it):
        V = m['vertices']; T = m['triangles']; P = V[T]; a = abs(np.cross2(P)) if 0 else abs((P[:,1,0]-P[:,0,0])*(P[:,2,1]-P[:,0,1])-(P[:,1,1]-P[:,0,1])*(P[:,2,0]-P[:,0,0]))/2
        hh = np.minimum.reduce([h(P.mean(1)), h(P[:, 0]), h(P[:, 1]), h(P[:, 2])])*.5+h(P.mean(1))*.5; lim = c*hh**2
        if (a <= lim*1.3).all(): break
        d = dict(vertices=V, triangles=T, segments=m['segments'], triangle_max_area=np.maximum(lim, a/16)[:, None])
        if len(holes): d['holes'] = np.array(holes)
        m = triangle.triangulate(d, 'rpq%dYa' % q)
    return m['vertices'], m['triangles']
