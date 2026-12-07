from femUtil import *

def crosses2odecos(cs):
    if cs.shape[1] == 2:
        u = (cs[:,0]**4).sum(axis=1)
        v = cs.prod(axis=1) * -cs.sum(axis=2) * cs.sum(axis=1)
        return jnp.transpose(jnp.array([u,v[:,0]]))
    else:
        ijkls = [[0,0,0,0],[0,0,0,1],[0,0,0,2],[0,0,1,1],[0,0,1,2],[0,0,2,2],[0,1,1,1],[0,1,1,2],[0,1,2,2],[0,2,2,2],[1,1,1,1],[1,1,1,2],[1,1,2,2],[1,2,2,2],[2,2,2,2]]
        return cs[:,:,ijkls].prod(axis=3).sum(axis=1)


def computePrincipalStressesJax(Ms, withScales = True):
    sVals, sVecs = jnp.linalg.eigh(Ms)
    o = jnp.argsort(jnp.abs(sVals), axis=1)[:,::-1]
    sVecs = jnp.take_along_axis(jnp.swapaxes(sVecs, 1, 2), o[:, :, None], axis=1)
    return (sVecs, jnp.take_along_axis(jnp.abs(sVals), o, axis=1)) if withScales else sVecs


class SmoothingObject:
    fType = jnp.float64
    tMode = 0 # experimental: pDirs, normalized sMats, real sMats
    

    def __init__(self, vs, ts, sMats, vmStress = None, smIters = 100, LM = None, mel = None):
        self.vs, self.ts = vs, ts
        self.nVerts, self.nDim = self.vs.shape

        if LM is None:
            if iglFound:
                self.L, self.M = igl.cotmatrix(self.vs, self.ts), igl.massmatrix(self.vs, self.ts)
            else:
                self.L, self.M = computeSystemMatrix(self.vs, self.ts), computeMassMatrix(self.vs, self.ts)            
        else:
            self.L, self.M = LM

        if mel is None:
            self.es = facesToEdges(self.ts) if self.nDim == 2 else tetsToEdges(self.ts)
            self.mel = norm(self.vs[self.es[:,0]]-self.vs[self.es[:,1]]).mean()
        else:
            self.mel = mel

        self.jL = jsp.BCOO.from_scipy_sparse(self.L.tocoo().astype(self.fType))

        xyzsOrig = mat2coeffs(sMats)
        self.xyzsInit = jnp.array(xyzsOrig, self.fType)
        xyzsSmth = xyzsOrig.copy()

        MtL = self.M - self.mel**2 * self.L
        if scipyFound:
            lu = spla.splu(MtL)
        for i in range(smIters):
            if scipyFound:
                xyzsSmth = lu.solve(self.M @ xyzsSmth)
            elif pypardisoFound:
                vz = pypardiso.spsolve(MtL, M @ vz, factorize = True)
            else:
                vz = np.linalg.solve(MtL.toarray(), M @ vz)           
        
        self.xyzsSmth = xyzsSmth.copy()

        self.initOpti(0.01)
        self.optiData = [np.float32(self.xyzsOpti).reshape(-1, (self.nDim-1)*3)]

        self.sMats = jnp.array(sMats, self.fType)
        if self.tMode == 0:
            self.pDirs, pDirsE = computePrincipalStressesJax(sMats)
            self.sTens = crosses2odecos(self.pDirs)
        elif self.tMode == 1:
            self.sTens = crosses2odecos(normVec(sMats))
        else:
            self.sTens = crosses2odecos(self.sMats)

        sMatz = coeffs2mat(self.xyzsSmth)
        self.sAreas = jnp.abs(simpleDets(sMatz))
        self.jeps = jnp.median(self.sAreas) 
        self.fAreas = lambda x: jnp.asinh(x)
        self.sAreaz = self.fAreas(self.sAreas)
        
        self.vWeights = jnp.ones(len(self.vs), self.fType) if vmStress is None else jnp.array(icdf(vmStress), self.fType)
        self.lossWeights = jnp.array([1,20,10], self.fType)


    def initOpti(self, lr = 0.01):
        self.lr = lr
        self.xyzsOpti = jnp.array(self.xyzsSmth.ravel(), self.fType)        
        self.optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.inject_hyperparams(optax.adam)(learning_rate=self.lr))
        self.optState = self.optimizer.init(self.xyzsOpti)
        print('init, lr:', self.lr)


    def objective(self, xyzs):
        xyzs = xyzs.reshape(-1, (self.nDim-1)*3)
        sMatz = coeffs2mat(xyzs)
        if self.tMode == 0:
            pDirz = computePrincipalStressesJax(sMatz, False)
            sTenz = crosses2odecos(pDirz)
        elif self.tMode == 1:
            sTenz = crosses2odecos(sMatz / jnp.linalg.norm(sMatz, axis=self.nDim-1).reshape(-1,self.nDim,1))
        else:
            sTenz = crosses2odecos(sMatz)
        
        # data
        eData = jnp.dot(self.vWeights, jnp.sum((self.sTens - sTenz)**2, axis=1))
        eData *= self.lossWeights[0]

        # smth
        eSmth = jnp.trace(0.5 * sTenz.T @ -self.jL @ sTenz)
        #eSmth = -0.5 * jnp.sum(sTenz * (self.jL @ sTenz))
        eSmth *= self.lossWeights[1]
        
        # norm
        eNorm = ((self.sAreaz-self.fAreas(jnp.abs(simpleDets(sMatz))))**2).sum()
        eNorm *= self.lossWeights[2]

        eTot = eData + eSmth + eNorm
        return eTot, (eTot, eData, eSmth, eNorm)


    @LogExecutionTime
    def optimize(self, nSteps = 5000, lossWeights = None):
        if lossWeights is not None:
            self.lossWeights = jnp.array(lossWeights, self.fType)

        value_and_grad = jax.value_and_grad(self.objective, has_aux = True)

        @jax.jit
        def step(xyzsOpti, optState):
            (val, eVals), grads = value_and_grad(xyzsOpti)
            updates, optState = self.optimizer.update(grads, optState)    
            xyzsOpti = optax.apply_updates(xyzsOpti, updates)
            return xyzsOpti, optState, eVals, grads

        bestLoss = 1/eps**2
        patience = 5
        waitSteps = 0
        nPlateaus = 0

        rateLoss = 0
        losses, rateLosss = [], []

        i = 0
        while i < nSteps:
            st = time()
            self.xyzsOpti, self.optState, curLoss, grads = step(self.xyzsOpti, self.optState)
            self.xyzsOpti.block_until_ready()
            losses.append(list(curLoss))

            if i:
                lastLoss = losses[-2][0]
                thisLoss = losses[-1][0]
                rateLoss = (thisLoss - lastLoss)/lastLoss
                rateLosss.append(rateLoss)

            if len(rateLosss) == 10:
                mrl = np.mean(np.abs(rateLosss))
                print(mrl, np.float32(rateLosss))
                if mrl > 0.2 or mrl < 0.01:
                    self.initOpti(self.lr * (0.1 if mrl > 0.2 else 10))
                    i, waitSteps, nPlateaus, rateLoss, rateLosss = 0, 0, 0, 0, []
                    continue

            if curLoss[0] < bestLoss:
                bestLoss = curLoss[0]
                waitSteps = 0
            else:
                waitSteps += 1

            if waitSteps > patience:
                self.lr *= 0.5
                self.optState[1].hyperparams['learning_rate'] = self.lr
                waitSteps = 0
                nPlateaus += 1
                print('plateau', i, nPlateaus, patience)
            
    
            if i % 10 == 0 or i < 10:
                print("% 3d, % 7.6f, % 7.6f, % 7.6f, % 7.6f, % 7.6f, % 7.6f"%tuple([i, rateLoss]+losses[-1]+[time()-st]))

            if self.lr < eps or nPlateaus == patience:
                print('done')
                break

            i += 1
        self.rl = np.float32(rateLosss)
        self.losses = np.float32(losses)
        self.xyzsOpti = np.float32(self.xyzsOpti).reshape(-1, (self.nDim-1)*3)
       

    def getResult(self):
        self.sMatz = coeffs2mat(self.xyzsOpti.reshape(-1,(self.nDim-1)*3))
        return self.sMatz


    def showOptiHist(self):
        fig, ax = plt.subplots(1, 1, figsize=(10,6))
        colors = plt.cm.tab10.colors
        labels = ['eTot', 'eData', 'eSmth', 'eNorm']
        for i, data in enumerate(self.losses.T):
            ax.plot(data, color=colors[i], label=labels[i])
            ax.set_yscale('log')
        ax.set_title('Losses')
        ax.legend()
        plt.tight_layout()
        plt.show()   

