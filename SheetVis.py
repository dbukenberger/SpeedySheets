from SheetObject import *

def voxelizeAndEval(inData, queue):
    frcFile, tag, vs, ts, maxRes = inData
    queue.put(("progress", 0.05))
    vz, hz = voxelize(vs, ts, maxRes)
    queue.put(("progress", 0.15))
    writeMeshFile(frcFile[:-4] + tag + '.mesh', vz, hz)
    queue.put(("progress", 0.2))
    fObj = FemObject(frcFile, tag)
    queue.put(("progress", 0.7))
    c = fObj.deform()
    queue.put(("progress", 1))
    queue.put(("result", (c, fObj.vol)))  

class SheetVis:

    dummyData = np.zeros((0,3))
    tags = ['Fix', 'Flx']
    voxelExport = False
    c0, c1, v0, v1 = 0,0,0,0
    frcFilePath = 'temp/vis.frc'
    queue = mp.Queue()
    progress = 0
    mVisuals = [0, False, 'angle', 'field']
    timings = np.float32([0,0,0,0])
    uiTime = time()

    def __init__(self, sObj, nSheets = 20):
        self.sObj = sObj
        self.sObj.timings = {}

        self.fixFuns, self.flxFuns = self.sObj.fixFuns, self.sObj.flxFuns
        self.funData, self.frcVecs = self.sObj.funData, self.sObj.frcVecs
        
        self.nSheets = nSheets

        self.vs = sObj.vs
        self.ts = tetrasToFaces(sObj.ts)[sObj.boundaryFaceMask]

        self.tm = trimesh.Trimesh(self.vs, self.ts)

        self.mValue = 1
        self.tValue = 0.5
        self.rValue = 0.125
        self.sValue = 10
        self.pValue = 1
        self.nSheets = 20
        self.alphaValue = 0.5
        self.angleValue = 90
        self.poss = [[],[]]
        self.pss = [None, None]
        self.ico = generateIcoSphere(2)

        ps.init()
        self.psInput = ps.register_surface_mesh("InputMesh", self.vs, self.ts)
        self.psInput.set_edge_width(1.0)
        self.psInput.set_color((0.5, 0.5, 0.5))
        self.psInput.set_transparency(0.5)

        ps.set_user_callback(self.callback)
        #ps.polyscope.set_window_size(1920,1080)
        ps.show()

    
    def callback(self):
        update = False
        pointsChanged = False
        sOpti = 1
        loadBC = False

        psig.TextUnformatted("UI Time: %0.6f"%(time()-self.uiTime))

        if psig.CollapsingHeader("Settings"):

            psig.PushItemWidth(350)
            mChanged, self.mValue = psig.SliderInt("materialize", self.mValue, 0, 3)
            tChanged, self.tValue = psig.SliderFloat("transparency", self.tValue, 0, 1)
            rChanged, self.rValue = psig.SliderFloat("selection radius", self.rValue, 0, 1)
            pChanged, self.pValue = psig.SliderFloat('pPower', self.pValue, 0, 4)
            nChanged, self.nSheets = psig.SliderInt('nSheets', self.nSheets, 5, 100)
            sChanged, self.sValue = psig.SliderInt("smoothing", self.sValue, 0, 100)
            aChanged, self.alphaValue = psig.SliderFloat("alpha volume", self.alphaValue, 0, 1)
            angleChanged, self.angleValue = psig.SliderInt("overhang angle", self.angleValue, 0, 90)
            psig.PopItemWidth()

            self.pValue = np.round(self.pValue*10)/10.0

            if psig.Button('update'):
                update = True
            psig.SameLine() 

            if psig.Button("reset"):
                self.poss, self.posFix, self.posFlx = [[],[]], [], []
                update = True
                pointsChanged = True

                vs, ts = [self.dummyData]*2
                self.psRes = ps.register_surface_mesh("Result", vs, ts, smooth_shade = True)
                self.sObj.sVerts = None
            psig.SameLine()

            if mChanged or pChanged or nChanged or sChanged or angleChanged:
                update = True

            if psig.Button("load BC"):
                self.sObj = SheetObject(self.sObj.inputFile)
                update = True
                pointsChanged = True
                loadBC = True

                self.poss = [[p[0]] for p in self.sObj.funData]
                self.rValue = self.sObj.funData[0][1]
            psig.SameLine()

            if psig.Button("optimize"):
                update = True
                sChanged = True
                sOpti = -1
            
        else:
            tChanged = False
            rChanged = False
            pChanged = False
            nChanged = False
            sChanged = False
            aChanged = False
            angleChanged = False

        if psig.CollapsingHeader("Evaluation"):

            while not self.queue.empty():
                msg, val = self.queue.get()
                if msg == 'progress':
                    self.progress = val
                elif msg == 'result':
                    if not self.c0:
                        self.c0, self.v0 = val
                    else:
                        self.c1, self.v1 = val
            psig.ProgressBar(self.progress, (0, 0))

            if psig.Button('initFEM') and not self.progress:
                writeFrcFile(self.frcFilePath, self.sObj.funData, self.sObj.frcVecs)
                vs, ts = extractBoundaryFromVolumeMesh(self.sObj.vs, self.sObj.ts)
                inData = (self.frcFilePath, 'VoxelSolid', vs, ts, 32) # just low res demo
                p = mp.Process(target = voxelizeAndEval, args = (inData, self.queue))
                p.start()
            psig.SameLine()

            if psig.Button('evalFEM') and self.progress == 1:
                vs, ts = self.sObj.materializeSheets(self.alphaValue)
                inData = (self.frcFilePath, 'VoxelSheets', vs, ts, 32)
                p = mp.Process(target = voxelizeAndEval, args = (inData, self.queue))
                p.start()

            psig.PushItemWidth(120)
            psig.InputFloat('v0', self.v0)
            psig.SameLine()
            psig.InputFloat('v1', self.v1)
            psig.SameLine()
            psig.InputFloat('v1/v0', self.v1/self.v0 if self.v0 else self.v0)
            psig.InputFloat('c0', self.c0)
            psig.SameLine()
            psig.InputFloat('c1', self.c1)
            psig.SameLine()
            psig.InputFloat('c1/c0', self.c1/self.c0 if self.c0 else self.c0)
            psig.PopItemWidth()

        if tChanged:
            self.psInput.set_transparency(self.tValue)
            for psSel in self.pss:
                if psSel is not None:
                    psSel.set_transparency(self.tValue)

        if (angleChanged or aChanged) and hasattr(self, 'psRes'):
            if not self.mValue:
                self.sObj.computeField(self.sValue * sOpti, self.pValue, self.angleValue)
                self.sObj.computeSheets()
                vs, ts = self.sObj.materializeSheets(self.alphaValue, withHull = False, quick = True)
                self.timings[3] = self.sObj.timings['materializeSheets']
                self.psRes = ps.register_surface_mesh("Result", vs, ts, smooth_shade = False)
                return
            else:
                vs, ts, ss = self.sObj.getSheets(self.mVisuals[self.mValue])
                self.psRes = ps.register_surface_mesh("Result", vs, ts, smooth_shade = True)
                if self.mVisuals[self.mValue]:
                    self.psRes.add_scalar_quantity(self.mVisuals[self.mValue], ss, enabled=True)
                else:
                    self.psRes.set_color((0.125,0.25,0.8))
                self.timings[3] = 0

        if rChanged:
            pointsChanged = True

        for i in [0,1]:
            if psig.IsMouseClicked(i):
                io = psig.GetIO()
                mouse_pos = io.MousePos
                pick = ps.pick(screen_coords = mouse_pos)
                if pick.is_hit and  pick.structure_name == "InputMesh":
                    sd = pick.structure_data
                    self.poss[i].append(pick.position)
                    pointsChanged = True

        if pointsChanged:
            fFuns, funData, frcVecs = [[],[]], [], []

            for i in [0,1]:
                if self.poss[i]:
                    vs, ts = [], []
                    for pIdx, pos in enumerate(self.poss[i]):
                        vs.append(self.ico[0] * self.rValue + pos)
                        ts.append(self.ico[1] + pIdx * len(self.ico[0]))

                        f = lambda vs, fIdx, tol = eps: norm(vs - self.sObj.funData[fIdx][0]) < self.sObj.funData[fIdx][1] + tol
                        fFuns[i].append(f)
                        funData.append((pos, self.rValue))

                        if i:
                            vMsk = norm(self.tm.vertices - pos) < self.rValue
                            vNormals = self.tm.vertex_normals[vMsk]
                            frcVecs.append(-normVec(vNormals.mean(axis=0)))
                    vs, ts = np.vstack(vs), np.vstack(ts)
                else:
                    vs, ts = [self.dummyData]*2

                self.pss[i] = ps.register_surface_mesh("Sel%s"%self.tags[i], vs, ts, smooth_shade = True)
                self.pss[i].set_color((0,0.5,0) if i else (0.5,0,0))
                self.pss[i].set_transparency(self.tValue)

            if not loadBC:
                self.sObj.fixFuns, self.sObj.flxFuns = fFuns
                self.sObj.funData = funData
                self.sObj.frcVecs = np.float32(frcVecs)

        if update or pointsChanged:
            if len(self.poss[0]) and len(self.poss[1]):
                if pointsChanged:
                    self.sObj.deform()
                    self.timings[0] = self.sObj.timings['deform']
                if any([sChanged, pChanged, angleChanged, pointsChanged]):
                    self.sObj.computeField(self.sValue * sOpti, self.pValue, self.angleValue)
                    self.timings[1] = self.sObj.timings['computeField']
                if any([sChanged, pChanged, angleChanged, pointsChanged, nChanged]):
                    self.sObj.computeSheets(self.nSheets)
                    self.timings[2] = self.sObj.timings['computeSheets']
            elif update and self.sObj.sVerts is not None:
                if not hasattr(self.sObj, 'vmStress'):
                    self.sObj.deform()
                    self.timings[0] = self.sObj.timings['deform']
                self.sObj.computeField(self.sValue * sOpti, self.pValue, self.angleValue)
                self.timings[1] = self.sObj.timings['computeField']

                self.sObj.computeSheets(self.nSheets)
                self.timings[2] = self.sObj.timings['computeSheets']

            if hasattr(self.sObj, 'sVerts') and self.sObj.sVerts is not None:
                if not self.mValue:
                    vs, ts = self.sObj.materializeSheets(self.alphaValue, withHull = False, quick = True)
                    self.timings[3] = self.sObj.timings['materializeSheets']
                    self.psRes = ps.register_surface_mesh("Result", vs, ts, smooth_shade = False)
                    self.psRes.set_color((0.125,0.25,0.8))
                else:
                    vs, ts, ss = self.sObj.getSheets(self.mVisuals[self.mValue])
                    self.psRes = ps.register_surface_mesh("Result", vs, ts, smooth_shade = True)
                    if self.mVisuals[self.mValue]:
                        self.psRes.add_scalar_quantity(self.mVisuals[self.mValue], ss, enabled=True)
                    else:
                        self.psRes.set_color((0.125,0.25,0.8))
                    self.timings[3] = 0
            self.sObj.timings.clear()

        if psig.CollapsingHeader("Timings"):
            psig.PushItemWidth(150)
            psig.Columns(2)
            psig.TextColored((1.0, 1.0, 1.0, 0.5), "FEM simulation")
            psig.NextColumn()
            psig.TextColored((1.0, 1.0, 1.0, 0.5), "%0.5f s"%self.timings[0])
            psig.NextColumn()
            psig.Separator()

            psig.TextUnformatted("Field computations")
            psig.NextColumn()
            psig.TextUnformatted("%0.5f s"%self.timings[1])
            psig.NextColumn()

            psig.TextUnformatted("Sheet extraction")
            psig.NextColumn()
            psig.TextUnformatted("%0.5f s"%self.timings[2])
            psig.NextColumn()

            psig.TextUnformatted("Materialization")
            psig.NextColumn()
            psig.TextUnformatted("%0.5f s"%self.timings[3])
            psig.NextColumn()
            psig.Separator()

            psig.TextUnformatted("Total")
            psig.NextColumn()
            psig.TextUnformatted("%0.5f s"%self.timings[1:].sum())
            psig.NextColumn()
            psig.PopItemWidth()
            
if __name__ == '__main__':
    mp.freeze_support()

    sObj = SheetObject('data/molar.frc')
    sVis = SheetVis(sObj)
