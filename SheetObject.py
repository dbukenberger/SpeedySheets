from FemObject import *
from SmoothingObject import *


def spSolve(A, b):
    if pypardisoFound:  # cpu parallel
        return pypardiso.spsolve(A.astype(np.float64), b.astype(np.float64))
    elif scipyFound:    # at least sparse
        return scipy.sparse.linalg.spsolve(A, b)
    else:               # fallback
        return np.linalg.solve(A.toarray(), b)


class SheetObject(FemObject):

    #@LogExecutionTime
    def __init__(self, inputFile = None, zUp = [0,0,1]):
        super().__init__(inputFile)
        self.zUp = np.abs(zUp)

        self.aList = generateAdjacencyList(self.ts, 'tri' if self.nDim == 2 else 'tet')

        if iglFound:
            self.sL = igl.cotmatrix(self.vs, self.ts)
            self.sM = igl.massmatrix(self.vs, self.ts)
            self.sG = igl.grad(pad2Dto3D(self.vs) if self.nDim == 2 else self.vs, self.ts)
        else:
            self.sL = computeSystemMatrix(self.vs, self.ts)
            self.sM = computeMassMatrix(self.vs, self.ts)
            self.sG = computeGradMatrix(pad2Dto3D(self.vs) if self.nDim == 2 else self.vs, self.ts)

        self.sA = self.sM - self.mel**2 * self.sL

        rws = np.arange(len(self.ts)*self.nDim).reshape(self.nDim,-1).T.ravel()
        self.sMgrad = self.sG[rws]

        mass = computeTriangleAreas(self.vs[self.ts], False) if self.nDim == 2 else computeTetraVolumes(self.vs[self.ts], False)
        self.sMgradMass = scipy.sparse.diags(np.repeat(mass, self.nDim))
        self.sMdiv = (-self.sMgrad).T.dot(self.sMgradMass)

        self.smoothedWith = None


    @LogExecutionTime
    def computeField(self, smoothed = False, exp = 1, maxAngle = 90):
        if self.smoothedWith is None or self.smoothedWith != smoothed or not hasattr(self, 'sGrads'):
            if smoothed:
                self.sObj = SmoothingObject(self.vs, self.ts, self.sMats, smIters = abs(smoothed), LM = (self.sL, self.sM), mel = self.mel)
                if smoothed < 0:
                    self.sObj.optimize()
                self.sMatz = self.sObj.getResult()
                self.smoothedWith = smoothed
                
            else:
                self.sMatz = self.sMats
            sGrads, sGradsE = computePrincipalStresses(self.sMatz)
            self.sGrads = orthogonalizeMatrices(averageVertexValuesOnFaces(self.ts, combFrameField(self.ts, sGrads, self.aList)))
            self.sGradsSave = self.sGrads.copy()

        if self.nDim == 3 and maxAngle < 90:
            self.sGrads = rotateVecsToMaxZ(np.vstack(self.sGradsSave), self.zUp, np.sin(np.deg2rad(maxAngle))).reshape(-1,3,3)

        if exp:
            self.vms = icdf(averageVertexValuesOnFaces(self.ts, self.vmStress))
            self.sGradz = self.sGrads * (eps+self.vms**exp)[:,None,None]           
        else:
            self.sGradz = self.sGrads
            
        sGradz = np.vstack(np.transpose(self.sGradz, axes=[0,2,1]))
        self.sDists = normZeroToOne(spSolve(-self.sL, self.sMdiv.dot(sGradz)), axis=0)


    @LogExecutionTime       
    def computeSheets(self, numSheets = 20):
        self.sVerts, self.sElems, self.sLabels = [], [], []

        if self.nDim == 3:
            if pyVistaFound:
                cells = padHor(self.ts[:,::-1], 4)[:,::-1].ravel()
                cellTypes = np.full(len(self.ts), pv.CellType.TETRA, dtype=np.uint8)
                tMesh = pv.UnstructuredGrid(cells, cellTypes, self.vs)
            elif open3dFound:
                tMesh = o3d.geometry.TetraMesh(o3d.utility.Vector3dVector(self.vs), o3d.utility.Vector4iVector(self.ts))

        isoValues = np.linspace(0, 1, numSheets)[1:-1]            
        for sIdx, s in enumerate(self.sDists.T):
            if pyVistaFound and self.nDim == 3:
                tMesh.point_data["scalar"] = s
                iso = tMesh.contour(isosurfaces=isoValues, scalars="scalar")
                self.sVerts.append(iso.points)
                self.sElems.append(iso.faces.reshape(-1, 4)[:, 1:])
                continue

            sVerts, sElems, sLabels = [], [], []
            offset = 0            
            for i, isoValue in enumerate(isoValues):
                if self.nDim == 2:
                    vs, es = computeIsoContours(self.vs, self.ts, s, isoValue)
                else:
                    if open3dFound:
                        iso = tMesh.extract_triangle_mesh(o3d.utility.DoubleVector(s), isoValue)
                        vs = np.float32(iso.vertices)
                        es = np.int32(iso.triangles)
                    else:
                        vs, es = marchingTets(self.vs, self.ts, s, isoValue)
                sVerts.append(vs)
                sElems.append(es+offset)
                sLabels.append([sIdx]*len(es))
                offset += len(vs)
                
            self.sVerts.append(np.vstack(sVerts))
            self.sElems.append(np.vstack(sElems))
            self.sLabels.append(np.concatenate(sLabels))

        return self.sVerts, self.sElems, self.sLabels

    @LogExecutionTime
    def materializeSheets(self, alpha = 0.5, withHull = True, quick = False):
        if not hasattr(self, 'sVerts'):
            self.computeSheets()

        if self.nDim == 2:
            tris = facesToTris(self.ts)
            self.volInit = computeTriangleAreas(self.vs[self.ts], False).sum()

            esB = self.meshInit.facets.T[self.meshInit.boundary_facets()]
            vsB = self.vs[np.unique(esB.ravel())]
            esB = reIndexIndices(esB)

            vs0, vs1 = self.sVerts
            es0, es1 = self.sElems

            vs = np.vstack([vsB, vs0, vs1])
            es = np.vstack([esB, es0 + len(vsB), es1 + len(vsB) + len(vs0)])
            ls = np.concatenate([[-1] * len(esB)] + self.sLabels)

            #ws, tIdxs = computeBarycentricWeights(vs, self.vs[self.ts], 2)
            #vms = np.float32([np.dot(w, self.vmStress[self.ts[tIdx]]) for w, tIdx in zip(ws, tIdxs)])           
            #self.tObj = TrussObject(vs, es, ls, icdf(vms)*1.75 + 0.25)
            self.tObj = TrussObject(vs, es, ls)
            self.mVerts, self.mTris, boundaryVertIdxs = self.tObj.trussify(self.volInit * alpha, False)

            self.boundaryVertMask = np.zeros(len(self.mVerts), np.bool_)
            self.boundaryVertMask[boundaryVertIdxs] = True
            
            return self.mVerts, self.mTris
        else:
            msNs, msTs = [], []

            if withHull:
                hullVerts, hullTris = extractBoundaryFromVolumeMesh(self.vs, self.ts)
                sVertss = [hullVerts] + self.sVerts
                sTriss = [hullTris] + self.sElems
                ws = np.float32([2,1,1,1])
                tmHull = trimesh.Trimesh(hullVerts, hullTris)
                msNs.append(computeVertexNormals(hullVerts, hullTris))
                msTs.append(np.vstack([hullTris, hullTris[:,::-1] + len(hullVerts)]))                
            else:
                sVertss, sTriss = self.sVerts, self.sElems
                ws = np.float32([1,1,1])

            for vs, ts in zip(self.sVerts, self.sElems):                
                msNs.append(computeVertexNormals(vs, ts))
                es = filterForSingleEdges(facesToEdges(ts, False))
                bTris = quadsToTris(np.hstack([es[:,::-1], es + len(vs)]))
                tris = np.vstack([ts, ts[:,::-1] + len(vs)])
                msTs.append(np.vstack([tris, bTris]))

            self.msNs = msNs
            self.msTs = msTs
            self.sVertss = sVertss

            meshlibFound = False
            def extrudeSheets(tau):
                msVerts, msTris, msMeshs = [], [], []
                for sVerts, sNorms, mst, w in zip(sVertss, msNs, msTs, ws):
                    msv = np.vstack([sVerts + sNorms * w*tau/2, sVerts - sNorms * w*tau/2])
                    msVerts.append(msv)
                    msTris.append(mst)
                    if quick:
                        msMesh = None
                    else:
                        if meshlibFound:
                            msMesh = mmnp.meshFromFacesVerts(mst, msv)
                            if w < 2:
                                voxelSize = msMesh.computeBoundingBox().diagonal() * 5e-3
                                mm.fixSelfIntersections(msMesh, voxelSize)
                        else:
                            msMesh = trimesh.Trimesh(msv, mst)
                    msMeshs.append(msMesh)

                return msVerts, msTris, msMeshs

            sArea = 0                
            for sVerts, sTris in zip(sVertss, sTriss):
                sArea += computeTriangleAreas(sVerts[sTris], False).sum()

            tVol = self.vol * alpha
            tauFailed = False
            tau = tVol * 1.15 / sArea # hacky estimate

            if quick:
                msVerts, msTris, msMeshs = extrudeSheets(tau)
                offsets = [0] + list(map(len, msVerts))
                self.mVerts = np.vstack(msVerts)
                self.mTris = np.vstack([msTriz + offset for msTriz, offset in zip(msTris, np.cumsum(offsets[:-1]))])
                return self.mVerts, self.mTris
            else:
                ivs, ies = self.computeSheetsGraph(False)
                ieLen = norm(ivs[ies[:,0]] - ivs[ies[:,1]]).sum()
                t = sArea**2 - 4*(ieLen * tVol)
                if t > 0:
                    tau = (sArea - np.sqrt(t)) / (2*ieLen)
                else:
                    tauFailed = t < 0

            def optiSheetsVolume(tau):
                self.msVerts, self.msTris, self.msMeshs = extrudeSheets(tau)
                if meshlibFound:
                    mf = mm.uniteManyMeshes(self.msMeshs)
                    self.mVerts = mmnp.getNumpyVerts(mf)
                    self.mTris = mmnp.getNumpyFaces(mf.topology)
                    if withHull:
                        self.mVerts[:len(hullVerts)] = hullVerts
                        self.mTris[:len(hullTris)] = hullTris
                    self.mf = trimesh.Trimesh(self.mVerts, self.mTris)
                else:
                    self.mf = trimesh.boolean.boolean_manifold(self.msMeshs, 'union', check_volume = False)
                    if withHull:
                        self.mf = trimesh.boolean.boolean_manifold([self.mf, tmHull], 'intersection', check_volume = False)
                    self.mVerts = self.mf.vertices
                    self.mTris = self.mf.faces
                
                cVol = self.mf.volume
                print('vt: %0.6f, vc: %0.6f, tau: %0.6f, x: %0.6f'%(tVol, cVol, tau if np.isscalar(tau) else tau[0] , (tVol - cVol)**2))
                return (tVol - cVol)**2

            print('tau', tau, tauFailed)
            if not quick and tauFailed:
                print('optimizing tau')
                tau = scipy.optimize.minimize(optiSheetsVolume, tau, method="Nelder-Mead", bounds = [(tau/2, tau*2)], options={"fatol": 0.1}).x
            else:
                optiSheetsVolume(tau)
                
            return self.mVerts, self.mTris


    def showContours(self, showField = False):
        vs = pad2Dto3D(self.vs) if self.nDim == 2 else self.vs

        if showField:
            # stress field
            x,y,z = np.repeat(vs.T, self.nDim, axis=1)
            pStress = np.vstack(self.pStress)
            u,v,w = pad2Dto3D(pStress).T if self.nDim == 2 else pStress.T
            scals = np.tile(np.arange(self.nDim)[::-1], len(vs))
            self.fPlot = mlab.quiver3d(x, y, z, u, v, w, scalars = scals, scale_factor=self.sf*10)
            self.fPlot.glyph.color_mode = 'color_by_scalar'
            self.fPlot.glyph.glyph_source.glyph_source.glyph_type = 'dash'
            #self.fPlot.glyph.glyph_source.glyph_position = 'center'
            self.fPlot.module_manager.scalar_lut_manager.lut_mode = 'cool'

            # stress gradients
            x,y,z = np.repeat(vs[self.ts].mean(axis=1), self.nDim, axis=0).T
            grads = self.sGradz if hasattr(self, 'sGradz') else self.sGrads
            u,v,w = pad2Dto3D(np.vstack(grads)).T if self.nDim == 2 else np.vstack(grads).T
            scals = np.repeat(np.arange(self.nDim), len(self.ts))
            scals = np.arange(len(x)) % self.nDim
            self.sPlot = mlab.quiver3d(x, y, z, u, v, w, scalars = scals, scale_factor=self.sf*1)
            self.sPlot.glyph.color_mode = 'color_by_scalar'
            self.sPlot.glyph.glyph_source.glyph_source.glyph_type = 'dash'
            #self.sPlot.glyph.glyph_source.glyph_position = 'center'

            x,y,z = vs[self.ts].mean(axis=1).T
            scls = self.sDists[:,0]
            self.vPlot = mlab.quiver3d(x, y, z, x*0+1, y*0+1, z*0+1, scalars = scls[self.ts].mean(axis=1), scale_factor=self.sf*2, mode='sphere')
            self.vPlot.glyph.color_mode = 'color_by_scalar'
            self.vPlot.glyph.glyph_source.glyph_position = 'center'

        if self.nDim == 2:            
            x,y,z = pad2Dto3D(np.vstack(self.sVerts)).T
            eTris = toEdgeTris(np.vstack([self.sElems[0], self.sElems[1]+len(self.sVerts[0])]))
            self.mPlot = mlab.triangular_mesh(x, y, z, eTris, representation = 'mesh', tube_radius=self.sf*2, scalars = np.concatenate(self.sLabels))
            self.mPlot.module_manager.scalar_lut_manager.lut_mode = 'plasma'

        else:
            vs, ts, ss = self.getSheets(False)
            x,y,z = vs.T
            mPlot = mlab.triangular_mesh(x, y, z, ts, representation = 'surface', scalars = ss)
            mPlot.module_manager.scalar_lut_manager.lut_mode = 'plasma'
            

    def computeSheetsGraph(self, resample = True):
        s0 = mmnp.meshFromFacesVerts(self.sElems[0], self.sVerts[0])
        s1 = mmnp.meshFromFacesVerts(self.sElems[1], self.sVerts[1])

        icsss = [mm.findIntersectionContours(s0, s1)]
        if len(self.sVerts) > 2:
            s2 = mmnp.meshFromFacesVerts(self.sElems[2], self.sVerts[2])
            icsss.append(mm.findIntersectionContours(s0, s2))
            icsss.append(mm.findIntersectionContours(s1, s2))

        vs, es = [], []
        o = 0
        for icss in icsss:
            for ics in icss:
                vz = mmnp.toNumpyArray(ics)
                if resample:
                    pLen = norm(vz[:-1] - vz[1:]).sum()
                    n = max(6, int(pLen / self.mel + 0.5))
                    vz = resamplePoly(vz, n, False)
                
                nVz = len(vz)
                ez = np.repeat(np.arange(nVz),2)[1:-1].reshape(-1,2) + o
                vs.append(vz)
                es.append(ez)
                o += nVz

        for i in range(len(self.sVerts)):
            vz = self.sVerts[i]
            ez = igl.boundary_facets(self.sElems[i])[0] if iglFound else filterForSingleEdges(facesToEdges(self.sElems[i], False))

            if resample:
                pvz, pez = [], []
                off = 0
                for p in edgesToPaths(ez):
                    pLen = norm(vz[p[:-1]] - vz[p[1:]]).sum()
                    n = max(6, int(pLen / self.mel + 0.5))
                    pvz.append(resamplePoly(vz[p], n, True))
                    pez.append(pathToEdges(np.arange(len(pvz[-1])), True) + off)
                    off += len(pvz[-1])
                vz = np.vstack(pvz)
                ez = np.vstack(pez)
            else:
                vz = vz[np.unique(ez.ravel())]
                ez = reIndexIndices(ez)
            
            vs.append(vz)
            es.append(ez+o)
            o += len(vz)

        vz = np.vstack(vs)
        ez = np.vstack(es)

        lens = norm(vz[ez[:,0]] - vz[ez[:,1]])
        ez = ez[lens>eps]
        self.gVerts = vz[np.unique(ez.ravel())]
        self.gEdges = reIndexIndices(ez)

        return self.gVerts, self.gEdges


    def materializeSheetsGraph(self, alpha = 0.5, quick = False):
        if self.nDim == 2:
            return self.materializeSheets(alpha, withFEM = withFEM, quick = quick)
                
        if not hasattr(self, 'gVerts'):
            self.computeSheetsGraph()

        tObj = TrussObject(self.gVerts, self.gEdges)
        return tObj.trussify(self.vol * alpha, quick = quick)


    def evalSheetsAngles(self, combined = True, mode = 'angle'):
        def anglesHist(vs, ts):
            ns = computeTriangleNormals(vs[ts])
            areas = computeTriangleAreas(vs[ts], False)
            ws = areas/areas.sum()
            if mode == 'angle':
                angles = np.pi/2 - np.arccos(np.abs(np.dot(ns, self.zUp)))
            elif mode == 'field':
                angles = self.evalFieldAlignment(vs[ts].mean(axis=1), ns)
            dAngles = np.rad2deg(angles)
            print('overhang', [np.sum(ws[dAngles < d]) for d in [30,45,60]])
            return np.histogram(dAngles, 90, range=(0,90), weights = ws)[0]

        if combined:
            vs, ts, ss = self.getSheets()
            h = anglesHist(vs, ts)
            simplePlot([h])
            return h
        else:
            simplePlot([anglesHist(vs, ts) for vs, ts in zip(self.sVerts, self.sElems)])


    def evalFieldAlignment(self, vs, ns):
        vAngles = np.zeros(len(vs), np.float32)
        for vIdx, (v, n) in enumerate(zip(vs, ns)):
            pStress = self.pStress[np.argmin(norm(self.vs - v))]
            vAngles[vIdx] = np.arccos(np.clip(np.abs(np.dot(pStress, n)).max(), 0, 1))
        return vAngles


    def getSheets(self, withScalars = False):
        vs = np.vstack(self.sVerts)
        vLens = list(map(len, self.sVerts))
        ts = np.int32(np.vstack([sElems + np.sum(vLens[:i]) for i, sElems in enumerate(self.sElems)]))
        if withScalars:
            if withScalars == 'angle':
                ns = computeTriangleNormals(vs[ts])
                angles = np.rad2deg(np.pi/2 - np.arccos(np.abs(np.dot(ns, self.zUp))))
                ss = averageFaceValuesOnVertices(ts, angles)
            elif withScalars == 'field':
                ns = computeVertexNormals(vs, ts)
                ss = self.evalFieldAlignment(vs, ns)

                ns = computeTriangleNormals(vs[ts])
                areas = computeTriangleAreas(vs[ts], False)
                angles = self.evalFieldAlignment(vs[ts].mean(axis=1), ns)
                self.fad = np.dot(areas/areas.sum(), angles)
                print('fad', self.fad)
            elif withScalars == 'mat':
                tcs = self.vs[self.ts].mean(axis=1)
                vls = np.transpose([self.matLayout[:,[2,3]].prod(axis=1), self.matLayout[:,[1,3]].prod(axis=1), self.matLayout[:,[1,2]].prod(axis=1)])
                ss = []
                for i, vz in enumerate(self.sVerts):
                    for v in vz:
                        tIdx = np.argmin(norm(tcs - v))
                        ss.append(vls[tIdx,i])
                ss = np.float32(ss)
            elif withScalars == 'vms':
                ss = []
                vms = icdf(self.vmStress)
                tvs = [self.vs[self.ts[:,i]] for i in range(self.nDim+1)]
                ps = np.ones_like(tvs[0], np.float32)
                
                for v in vs:
                    wss = igl.barycentric_coordinates(ps * v, tvs[0], tvs[1], tvs[2], tvs[3]) if iglFound else computeBaryWeightss(tvs, s)
                    tIdx = np.abs(wss).sum(axis=1).argmin()
                    ss.append(np.dot(wss[tIdx], vms[self.ts[tIdx]]))
                ss = np.float32(ss)
                
            return vs, ts, ss
        return vs, ts, np.concatenate([np.ones(len(sVs), np.int32)*i for i, sVs in enumerate(self.sVerts)])


    def exportResults(self, filePath = None):
        if filePath is None:
            fName = os.path.basename(self.filePath)
        else:
            fName = filePath[:-4] if '.obj' in filePath else filePath
        fName += 'Sheets.obj'
            
        print('saving:', fName)
        writeObjFile(resDir + fName, self.mVerts, self.mTris)

        hullPath = fName.replace('Sheets', 'Hull')
        if not os.path.exists(hullPath):
            print('saving:', fName)
            writeObjFile(hullPath, self.vs[self.boundaryVertMask], reIndexIndices(tetrasToFaces(self.ts)[self.boundaryFaceMask]))


    def evalTiming(self):
        print('\n')
        tSum = 0
        for k in self.timings.keys():
            tSum += self.timings[k]
            print(k, self.timings[k])
        print('tSum', tSum)


if __name__ == "__main__":

    #inFile = 'data/spot2D.frc'
    #inFile = 'data/bunny2D.frc'
    #inFile = 'data/femur2D.frc'

    #inFile = 'data/bunny.frc'
    #inFile = 'data/buddha.frc'
    #inFile = 'data/kitten.frc'
    #inFile = 'data/fertility.frc'
    inFile = 'data/molar.frc'
    #inFile = 'data/spot.frc'

    sObj = SheetObject(inFile)
    c0 = sObj.deform()

    # show loading conditions
    #hObj.showForces()

    sObj.computeField()
    sObj.computeSheets()

    # show sheets only
    sObj.showContours()

    # show infill only
    #vs, ts = sObj.materializeSheets(0.5, withHull=False, quick=True)
    #simpleTriSurface(vs, ts)

    # show full structure with hull
    #vs, ts = sObj.materializeSheetsGraph(0.5, False, quick=True)
    #simpleWireframe(vs, ts)



    
