from femUtil import *

# FEM constants
youngs_modulus = 1000.0
poisson_ratio = 0.3

pLambda, pMu = lame_parameters(youngs_modulus, poisson_ratio)
C = linear_stress(pLambda, pMu)


class FemObject:
    femElements = {'tri': fem.ElementTriP1(), 'quad': fem.ElementQuad1(), 'tet': fem.ElementTetP1(), 'hex': fem.ElementHex1()}


    def __init__(self, inputFile = None, loadResult = False):
        if inputFile is None:
            return

        self.inputFile = inputFile
        self.meshFile, self.mType, self.fixFuns, self.flxFuns, self.frcVecs, self.funData = loadFrcFile(self.inputFile)
        self.nDim = 2 if self.mType in ['tri', 'quad'] else 3

        if loadResult and 'Voxel' in loadResult:
            self.meshFile = self.inputFile.replace('.frc', '%s.mesh'%loadResult)
            self.mType = 'hex'

        if self.mType in ['tri', 'quad']:
            vs, ts = loadObjFile(self.meshFile) if '.obj' in self.meshFile else loadPlyFile(self.meshFile)
            if self.mType == 'tri':
                self.meshInit = fem.MeshTri(vs[:,:-1].T, ts.T)
            elif self.mType == 'quad':
                self.meshInit = fem.MeshQuad(vs[:,:-1].T, ts.T)
        elif self.mType == 'tet':
            self.meshInit = fem.MeshTet.load(self.meshFile)
        elif self.mType == 'hex':
            print(self.meshFile)
            self.meshInit = fem.MeshHex.load(self.meshFile)

        self.vs = self.meshInit.doflocs.T
        self.ts = self.meshInit.t.T

        es = self.meshInit.edges.T if self.nDim == 3 else facesToEdges(self.ts)
        self.mel = norm(self.vs[es[:,0]] - self.vs[es[:,1]]).mean()
        self.sf = norm(np.dot([-1,1], mnmx(self.vs))) / 1000
        self.setupFEM()


    def setupFEM(self, withBoundary = True):       
        self.nVerts = len(self.vs)
        self.nElems = len(self.ts)
        print("#v % 6d, #e % 6d"%(self.nVerts, self.nElems))

        st = time()
        self.eVector = fem.ElementVector(self.femElements[self.mType])
        if self.mType in ['tri', 'tet']:
            self.basis = fem.Basis(self.meshInit, self.eVector)
        else:
            self.basis = fem.Basis(self.meshInit, self.eVector, fem.MappingIsoparametric(self.meshInit, self.femElements[self.mType]), 0)

        print('basis', time() - st)

        kName = tmpDir + 'K_%s.npz'%os.path.basename(self.inputFile).replace('.','_')
        st = time()
        if os.path.exists(kName):
            K = scipy.sparse.load_npz(kName)
            print('Kl', time() - st)
            self.K = K if K.shape[0] == np.prod(self.meshInit.doflocs.T.shape) else None
        if not hasattr(self, 'K') or self.K is None:
            self.K = fem.asm(linear_elasticity(pLambda, pMu), self.basis)
            print('Kc', time() - st)
            st = time()
            scipy.sparse.save_npz(kName, self.K)
            print('Ks', time() - st)

        if self.nDim == 2:
            tris = self.ts if self.mType == 'tri' else facesToTris(self.ts)
            self.volInit = computeTriangleAreas(self.vs[tris], False).sum()
        else:
            verts = self.meshInit.doflocs.T
            if self.mType == 'tet':
                tets = self.meshInit.t.T
            else:
                hexas = self.meshInit.t.T
                tets = np.vstack([hexaToTetras(hexa) for hexa in hexOrderDg2BT(hexas)])
            self.volInit = computeTetraVolumes(verts[tets], False).sum()
        self.vol = self.volInit

        if withBoundary:
            self.setupBoundaryMasks()
            self.setupBoundaryWeights()


    def setupBoundaryMasks(self):
        self.boundaryVertMask = np.zeros(self.nVerts, dtype=np.bool_)
        if self.mType in ['tri', 'quad']:
            es = facesToEdges(self.ts if hasattr(self, 'ts') else self.meshInit.t.T, False)
            unq, inv, cnt = np.unique(cantorPiKV(es), return_inverse = True, return_counts = True)
            self.boundaryEdgeMask = cnt[inv] == 1
            self.boundaryVertMask[np.unique(es[self.boundaryEdgeMask].ravel())] = True
            self.es = es

            if self.mType == 'tri':
                vs = self.meshInit.doflocs.T
                ez = es[self.boundaryEdgeMask]
                ps = edgesToPaths(ez)

                extents = np.float32([np.dot([-1, 1], mnmx(vs[p])) for p in ps])
                boundaryPath = ps[np.argmax(norm(extents))]
                self.boundaryVertMask[:] = False
                self.boundaryVertMask[boundaryPath] = True

                boundaryEdges = pathToEdges(boundaryPath)
                beHashs = cantorPiV(boundaryEdges)
                eHashs = cantorPiV(es)
                self.boundaryEdgeMask = np.bool_([eh in beHashs for eh in eHashs])
              
        elif self.mType in ['hex', 'tet']:
            ts = self.ts if hasattr(self, 'ts') else self.meshInit.t.T
            
            fcs = tetrasToFaces(ts) if self.mType == 'tet' else hexasToFaces(ts)
            unq, inv, cnt = np.unique(cantorPiKV(fcs), return_inverse = True, return_counts = True)
            self.boundaryFaceMask = cnt[inv] == 1
            self.boundaryVertMask[self.meshInit.boundary_nodes()] = True


    def setupBoundaryWeights(self):
        self.bWeights = np.zeros(self.nVerts, np.float32)
        if not hasattr(self, 'boundaryVertMask') or len(self.boundaryVertMask) != self.nVerts:
            self.setupBoundaryMasks()

        bElements = self.meshInit.facets.T[self.meshInit.boundary_facets()]
        bElements = bElements[np.any(self.boundaryVertMask[bElements], axis=1)]
        if self.nDim == 2:
            bElementWeights = norm(self.vs[bElements[:,0]] - self.vs[bElements[:,1]]) / 2
        elif self.mType == 'tet':            
            bElementWeights = computeTriangleAreas(self.meshInit.doflocs.T[bElements]) / 3           
        elif self.mType == 'hex':
            bElementWeights = computeTriangleAreas(self.meshInit.doflocs.T[tetrasToFaces(bElements)]).reshape(-1,4).sum(axis=1) / 8
        for eIdx, bElement in enumerate(bElements):
            self.bWeights[bElement] += bElementWeights[eIdx]


    @LogExecutionTime
    def deform(self, complianceOnly = False):
        fVecs = np.zeros(self.K.shape[0], np.float32).reshape(-1, self.nDim)
        if not hasattr(self, 'forceVecs') or self.forceVecs is None:
            vs = self.meshInit.doflocs.T
            funIdx = 0
            fixMsk = self.boundaryVertMask * 0
            for fixFun in self.fixFuns:
                msk = fixFun(vs, funIdx, self.mel/1000)
                fixMsk = np.bitwise_or(np.bitwise_and(msk, self.boundaryVertMask), fixMsk)
                funIdx += 1
            self.vIdxsFix = np.where(fixMsk)[0].tolist()

            flxMsk = self.boundaryVertMask * 0
            flxIdxs = []
            for fIdx, flxFun in enumerate(self.flxFuns):
                msk = flxFun(vs, funIdx, self.mel/1000)
                bMsk = np.bitwise_and(msk, self.boundaryVertMask)
                flxMsk = np.bitwise_or(bMsk, flxMsk)
                fvIdxs = np.where(bMsk)[0]
                flxIdxs.append(fvIdxs)
                w = self.bWeights[fvIdxs] #* 0 + 1
                fVecs[fvIdxs] = self.frcVecs[fIdx] * w.reshape(-1,1) / w.sum()
                funIdx += 1
            numVertsPerForce = np.int32(list(map(len, flxIdxs)))
            self.vIdxsFlx = np.where(flxMsk)[0].tolist()
        else:
            fVecs[self.vIdxsFlx] = self.forceVecs
            
        self.f = fVecs.ravel()
        
        print('#fix: %d, #flx: %d'%(len(self.vIdxsFix), len(self.vIdxsFlx)))
        self.D = (np.tile(np.int32(self.vIdxsFix)*self.nDim,[self.nDim,1]).T + np.arange(self.nDim)).ravel()
        self.cnds = fem.condense(self.K, b = self.f, D = self.D)
        
        print('solving...')
        if pypardisoFound:
            self.u = fem.solve(*self.cnds, solver = solver_pypardiso)
        else:
            self.u = fem.solve(*self.cnds)
        print('done')

        self.compliance = np.dot(self.u, self.K.dot(self.u))/2
        self.dCols = norm(self.u.reshape(-1,self.nDim))

        if complianceOnly:
            return self.compliance

        # deformed mesh and stresses
        self.meshDeformed = self.meshInit.translated(self.u.reshape(-1,self.nDim)[:self.nVerts].T)

        self.dg1 = self.basis.with_element(self.femElements[self.mType])
        self.u1 = self.basis.interpolate(self.u)

        C_sym_grad = C(sym_grad(self.u1))
        self.C = np.transpose(C_sym_grad, axes=[2,3,0,1])

        if pypardisoFound:
            s00 = dg1Project(self.dg1, C_sym_grad[0,0])
            s01 = dg1Project(self.dg1, C_sym_grad[0,1])
            s11 = dg1Project(self.dg1, C_sym_grad[1,1])
            if self.mType in ['tet', 'hex']:
                s02 = dg1Project(self.dg1, C_sym_grad[0,2])
                s12 = dg1Project(self.dg1, C_sym_grad[1,2])
                s22 = dg1Project(self.dg1, C_sym_grad[2,2])
        else:
            s00 = self.dg1.project(C_sym_grad[0,0])
            s01 = self.dg1.project(C_sym_grad[0,1])
            s11 = self.dg1.project(C_sym_grad[1,1])
            if self.mType in ['tet', 'hex']:
                s02 = self.dg1.project(C_sym_grad[0,2])
                s12 = self.dg1.project(C_sym_grad[1,2])
                s22 = self.dg1.project(C_sym_grad[2,2])

        self.sMats = np.zeros((self.nVerts,self.nDim,self.nDim), np.float32)
        tsr = self.meshInit.t.T.ravel()
        for i in range(self.nDim):
            self.sMats[:,i,i] = np.bincount(tsr, self.C.reshape(-1,self.nDim,self.nDim)[:,i,i])
            for j in range(i+1, self.nDim):
                self.sMats[:,[i,j],[j,i]] = np.bincount(tsr, self.C.reshape(-1,self.nDim,self.nDim)[:,i,j])[:,None]
        self.sMats /= np.bincount(tsr).reshape(-1,1,1)
        self.pStress, self.pStressE = computePrincipalStresses(self.sMats)

        if self.mType in ['tet', 'hex']:
            self.vmStress = np.sqrt(((s00-s11)**2 + (s11-s22)**2 + (s22-s00)**2 + 6*(s01**2+s12**2+s02**2))/2)
        else:
            self.vmStress = np.sqrt(s00**2 + s11**2 - s00*s11 + 3*s01**2)

        return self.compliance
    

    def showForces(self, showLabels = False):

        if self.mType in ['tri', 'quad']:
            elementsInit = self.meshInit.t.T
            es = facesToEdges(elementsInit)        
        elif self.mType == 'tet':
            elementsInit = self.meshInit.t.T
            es = tetsToEdges(elementsInit)
        elif self.mType == 'hex':
            elementsInit = self.meshInit.t.T[:,[0,3,6,2,1,5,7,4]]
            es = hexasToEdges(elementsInit)
        eTris = toEdgeTris(es)

        vsInit = pad2Dto3D(self.meshInit.doflocs.T) if self.nDim == 2 else self.meshInit.doflocs.T
        x,y,z = vsInit.T

        # edges
        self.ePlot = mlab.triangular_mesh(x, y, z, eTris, representation = 'mesh', tube_radius=self.sf/5, color=(0,0,0))

        # labels
        if showLabels: # very slow, impractical for large models
            mlab.gcf().scene.disable_render = True # should speedup rendering but has no effect somehow
            for vIdx, v in enumerate(vsInit):
                if self.boundaryVertMask[vIdx]:
                    mlab.text3d(v[0], v[1], v[2], str(vIdx), scale = (self.sf*2.5,self.sf*2.5,self.sf*2.5))
            mlab.gcf().scene.disable_render = False

        # vertices
        scals = np.zeros_like(x)
        scals[self.vIdxsFix] = 1
        scals[self.vIdxsFlx] = 2
        print('nFix: %d, nFlex: %d'%(len(self.vIdxsFix), len(self.vIdxsFlx)))
        s = np.ones_like(x)
        self.vPlot = mlab.quiver3d(x, y, z, s, s, s, scalars = scals, scale_factor = self.sf*2, mode='sphere')
        self.vPlot.glyph.color_mode = 'color_by_scalar'
        self.vPlot.glyph.glyph_source.glyph_position = 'center'

        # applied forces
        if hasattr(self, 'f'):
            x,y,z = vsInit[self.vIdxsFlx].T
            fVecs = pad2Dto3D(self.f.reshape(-1,self.nDim)) if self.nDim == 2 else self.f.reshape(-1,self.nDim)
            u,v,w = fVecs[self.vIdxsFlx].T
            self.fPlot = mlab.quiver3d(x, y, z, u, v, w, scale_factor = self.sf*250, mode='arrow')
            self.fPlot.glyph.glyph_source.glyph_position = 'tail'
