from femUtil import *

class TrussObject:

    def __init__(self, verts, edges, labels = None, vTaus = None):
        self.verts = verts
        self.edges = edges
        self.labels = labels

        self.boundaryVertMask = np.zeros(len(self.verts), np.bool_)
        if labels is None:
            self.boundaryEdgeMask = np.zeros(len(self.edges), np.bool_)
        else:
            self.boundaryEdgeMask = labels < 0            
            bIdxs = edgesToPath(self.edges[self.boundaryEdgeMask])
            self.boundaryVertMask[bIdxs] = True

            bes = pathToEdges(bIdxs)            
            vz = np.vstack([self.verts, computePointInPolygonKernel(self.verts[bIdxs])])
            tz = pad2Dto3D(bes, len(self.verts))
            tAreas = computeTriangleAreas(vz[tz])            
            self.edges[self.boundaryEdgeMask] = bes[:,::-1] if tAreas.sum() < 0 else bes
            self.bPath = edgesToPath(self.edges[labels < 0])
                
        self.vTaus = np.ones(len(self.verts), np.int32) if vTaus is None else vTaus
        self.eTaus = self.vTaus[self.edges].mean(axis=1)
            
        self.nDim = verts.shape[1]
        self.sf = norm(self.verts.max(axis=0)-self.verts.min(axis=0)) / 1000

    
    def trussify(self, vTarget = None, withSkeleton = True, quick = False):

        eLens = norm(self.verts[self.edges[:,0]] - self.verts[self.edges[:,1]])

        def printProgress(vTarget, vCurr, vDelta, tau):
            print('vt: %0.6f, vc: %0.6f, vd: %0.6f, tau: %0.6f'%(vTarget, vCurr, vDelta, tau[0]))

        if self.nDim == 2:
            self.tauInit = (vTarget * 0.5 / eLens.sum()) * 1.25

            def materializeGraph(tau):
                gridLines = []
                if hasattr(self, 'paths'):
                    for pIdx, path in enumerate(self.paths):
                        if pIdx:
                            line = sp.LineString(self.verts[path])                      
                            primPolys.append(line.buffer(tau, cap_style = 'flat'))
                        else:
                            line = sp.LinearRing(self.verts[path])
                            primPolys.append(line.buffer(-self.tauInit, cap_style = 'flat', single_sided = True))
                            primPolys.append(line.buffer(tau * 2, cap_style = 'flat', single_sided = True))
                else:
                    hullPoly = sp.Polygon(self.verts[self.bPath])
                    for eIdx, e in enumerate(self.edges):
                        line = sp.LineString(self.verts[e])
                        gridLines.append(line.buffer(self.eTaus[eIdx] * tau * (1+self.boundaryEdgeMask[eIdx]), cap_style = 'round'))           

                polyUnion = sp.ops.unary_union(gridLines)
                self.polyUnion = polyUnion.intersection(hullPoly).simplify(self.sf, False)

                self.tau = tau[0]         
                area = self.polyUnion.area
                err = (vTarget - area)**2
                printProgress(vTarget, area, err, tau)
                return err            
        else:
            self.tauInit = np.sqrt(vTarget / (eLens.sum() * np.pi))

            def materializeGraph(r):
                vz, tz = [], []
                for e in self.edges:
                    vs, ts = generateCapsule(self.verts[e[0]], self.verts[e[1]], r * 1.25)
                    vz.append(vs)
                    tz.append(ts)
                
                if meshlibFound:
                    runTrimesh = False
                    try:
                        ms = [mmnp.meshFromFacesVerts(ts, vs) for vs, ts in zip(vz, tz)]
                        m = mm.uniteManyMeshes(ms)
                        # faster than trimesh but sometimes crashes on self-intersections

                        self.tVerts = mmnp.getNumpyVerts(m)
                        self.tTris = mmnp.getNumpyFaces(m.topology)
                        vCurr = m.volume()
                    except RuntimeError:
                        print('meshlib failed, falling back to trimesh')
                        runTrimesh = True
                if not meshlibFound or runTrimesh:
                    ms = [trimesh.Trimesh(vs, ts) for vs, ts in zip(vz, tz)]

                    m = trimesh.boolean.boolean_manifold(ms, 'union')
                    self.tVerts = m.vertices
                    self.tTris = m.faces
                    vCurr = m.volume

                self.r = r[0]
                err = (vTarget - vCurr)**2
                printProgress(vTarget, vCurr, err, r)
                return err

        if vTarget is None or quick:
            self.tauInit = eLens.mean()/5
            materializeGraph(np.float32([self.tauInit]))
        else:
            print('optimizing tau')            
            err = scipy.optimize.minimize(materializeGraph, self.tauInit, method="Nelder-Mead", bounds = [(self.tauInit/2, self.tauInit*2)], options={"fatol": 0.1}).x

        if self.nDim == 3:
            return self.tVerts, self.tTris
        

        wkt = self.polyUnion.wkt
        t = 'MULTIPOLYGON ' if 'MULTI' in wkt else 'POLYGON '
        polyString = wkt.replace(t, '')
        polyStrings = [ps.replace('(', '').replace(')', '').replace(',', '') for ps in polyString.split('), (')]
        polys = [np.float32(polyString.split(' ')).reshape(-1,2)[:-1] for polyString in polyStrings]

        pAreas = np.float32([computePolygonArea(poly) for poly in polys])
        hullPolyIdx = np.argmax(np.abs(pAreas))
        polys = [poly for pIdx, poly in enumerate(polys) if pIdx == hullPolyIdx or pAreas[pIdx] > 0]
        self.polys = polys

        offset = 0
        segs, holePts = [], []
        for pIdx, poly in enumerate(polys):
            seg = np.arange(len(poly)) + offset
            segs.append(seg)            
            if pIdx:
                cPt = poly.mean(axis=0)
                if pointInPolygon2D(poly, cPt + [0,eps]):
                    holePts.append(cPt)
                else:
                    cPt = np.median(poly, axis=0)
                    if pointInPolygon2D(poly, cPt):
                        holePts.append(cPt)
            offset += len(poly)

        maxLen = (self.tau*2)/np.sqrt(3)
        vs = np.vstack(polys)
        es = np.vstack([np.transpose([seg, np.roll(seg, -1)]) for seg in segs])
        vs, es = subdivideEdgesToMaxLength(vs, es, maxLen)
        if withSkeleton:
            svs, ses = subdivideEdgesToMaxLength(self.verts, self.edges, maxLen)
            vs = np.vstack([vs, svs])

        self.triDict = {'vertices': vs, 'segments': es, 'holes': holePts}
        self.tri = triangle.triangulate(self.triDict, 'pq')
        self.tVerts = self.tri['vertices']
        self.tTris = self.tri['triangles']
        self.outlines = edgesToPaths(filterForSingleEdges(facesToEdges(self.tTris, False)))
        self.tBoundaryVertIdxs = self.outlines[np.argmax(list(map(len, self.outlines)))]
        
        return self.tVerts, self.tTris, self.tBoundaryVertIdxs
