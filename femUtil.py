try:
    from drbutil import *
    print('drbutil from module')
except ImportError:
    print('drbutil from src')
    import sys
    import os
    import requests
    utilDir = 'drbutil/'
    if not os.path.exists(utilDir):
        os.mkdir(utilDir)
        print('drbutil not found, downloading ...')
        for fName in ['__init__', '__version__', 'util', 'io']:
            r = requests.get('https://raw.githubusercontent.com/dbukenberger/drbutil/main/src/drbutil/%s.py'%fName)
            if r.status_code != 200:
                print('Something went wrong, try downloading/installing drbutil manually.')
            else:
                with open(utilDir + fName + '.py', "w+") as pyFile:
                    pyFile.write(r.text)

    sys.path.append(utilDir)
    from drbutil import *

np.set_printoptions(linewidth=np.inf)


# required for FEM
try:
    import skfem as fem
    from skfem.models.elasticity import linear_elasticity, lame_parameters, linear_stress
    from skfem.helpers import dot, ddot, sym_grad, jump, mul
    from skfem.assembly import BilinearForm
    skfemFound = True
except ImportError:
    skfemFound = False
    

# required for sheet intersections and thickening
try:
    import meshlib.mrmeshpy as mm
    import meshlib.mrmeshnumpy as mmnp
    meshlibFound = True
except ImportError:
    meshlibFound = False

# required as fallback
try:
    import trimesh
    trimeshFound = True
except ImportError:
    trimeshFound = False

# required for optimization
try:
    import jax
    key = jax.random.PRNGKey(0)
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from jax import grad, jit
    from jax.experimental import sparse as jsp
    import optax
    jaxFound = True
    optaxFound = True
except ImportError:
    jaxFound = False
    optaxFound = False


# optional, faster iso-contours with either pyvista or open3d
try:
    import pyvista as pv
    pyVistaFound = True
except ImportError:
    pyVistaFound = False
try:
    import open3d as o3d
    open3dFound = True
except ImportError:
    open3dFound = False


# shapely and triangle required for 2D materialized results
try:
    import shapely as sp
    import triangle
    spTriFound = True
except ImportError:
    spTriFound = False


# interactive ui
try:
    import polyscope as ps
    import polyscope.imgui as psig
    ps.set_up_dir('z_up')
    ps.init()
    polyscopeFound = True
except ImportError:
    polyscopeFound = False
    

# fast sparse factorization and solving
if pypardisoFound:
    print('using pypardiso')
    def solver_pypardiso(A, b, **kwargs):
        # mkl stores factorized (huge) matrix in undeletable memory
        return pypardiso.spsolve(A, b, factorize = len(b) < 1000000, **kwargs)

    def dg1Project(dg1, Csg):
        M, f = dg1._projection(Csg)
        if dg1.tind is not None:
            return fem.solve(*fem.condense(M, f, I=dg1.get_dofs(elements=dg1.tind)), solver = solver_pypardiso)
        return fem.solve(M, f, solver = solver_pypardiso)

    ppSolver = pypardiso.PyPardisoSolver()


if True:
    print('mpCPU:', cpuCount)
    def linear_elasticity(Lambda=1., Mu=1.):
        """Weak form of the linear elasticity operator."""

        C = linear_stress(Lambda, Mu)

        @BilinearForm(nthreads=cpuCount)
        def weakform(u, v, w):
            return ddot(C(sym_grad(u)), sym_grad(v))

        return weakform


def rotateVecsToMaxZ(vecs, zUp = np.float32([0,0,1]), zMax = 0.5):
    zClipped = np.clip(np.dot(vecs, zUp), -zMax, zMax)
    rXYnorm = np.sqrt(norm(vecs) - zClipped**2)
    cXYnorm = np.maximum(norm(vecs * (1-zUp)), eps)
    scl = rXYnorm / cXYnorm
    return vecs * (1-zUp) * scl[:,None] + zClipped[:,None] * zUp


def convertToTopVoxel(resFile, objFile, frcFile, hullFile = None, maxRes = 128, M = None):
    if type(objFile) == str:
        vs, ts = loadObjFile(objFile)
    else:
        vs, ts = objFile
    bb = mnmx(vs)
    ext = np.dot([-1,1], bb)

    if hullFile is not None:
        vx, tx = loadObjFile(hullFile)
    else:
        vx, tx = vs, ts
    vz, hexVerts, hz, innerIdxs, res = voxelize(vx, tx, maxRes, returnAs = 'voxel')
    dofIdxs = np.dot(vz, [res[1]+1, 1, (res[0]+1)*(res[1]+1)])

    fcs = dofIdxs[hexasToFaces(hz)]
    unq, inv, cnt = np.unique(cantorPiKV(fcs), return_inverse = True, return_counts = True)
    boundaryFaceMask = cnt[inv] == 1
    boundaryVertIdxs = np.unique(fcs[boundaryFaceMask].ravel())

    boundaryDofMask = np.zeros(np.prod(res+1), np.bool_)
    boundaryDofMask[boundaryVertIdxs] = True

    """
    fcz = reIndexIndices(fcs[boundaryFaceMask])
    patchIds = labelConnectedComponents(facesToTris(fcz))
    hullMask = patchIds == np.argmax(np.bincount(patchIds)) # == 0 ?
    boundaryDofMask[boundaryDofMask] = hullMask
    """

    if hullFile is not None:
        vz, hexVerts, hz, innerIdxs, res = voxelize(vs, ts, maxRes, returnAs = 'voxel')        

    mFile, mType, fixFuns, flxFuns, frcVecs, funData = loadFrcFile(frcFile)

    if M is not None:
        frcVecs = np.dot(M, frcVecs.T).T
    
    funDataScaled = []
    for fd in funData:
        if np.isscalar(fd[0]):
            scaledVal = (fd[1] - bb.mean(axis=0)) * 2/ext.max() * maxRes/2 + res/2
            sV = scaledVal[abs(fd[0])]
            fd[1] = max(sV, 0) if fd[0] < 0 else min(sV, res[abs(fd[0])])
        else:
            fd[0] = (fd[0] - bb.mean(axis=0)) * 2/ext.max() * maxRes/2 + res/2
            if np.isscalar(fd[1]):
                fd[1] *= maxRes / ext.max()
            else:
                fd[1] = (fd[1] - bb.mean(axis=0)) * 2/ext.max() * maxRes/2 + res/2

    fIdx = 0
    fixedMasks = []
    for fixFun in fixFuns:
        fixedMasks.append(fixFun(hexVerts, fIdx))
        fIdx += 1
    fixedMask = np.any(fixedMasks, axis=0)
    fixedIdxs = np.where(np.bitwise_and(fixedMask, boundaryDofMask))[0]

    forceMasks = []
    for flxFun in flxFuns:
        forceMasks.append(np.bitwise_and(flxFun(hexVerts, fIdx), boundaryDofMask))
        fIdx += 1
    forceMask = np.any(forceMasks, axis=0)    
    forceIdxs = np.where(forceMask)[0]
    forceVecIdxs = np.argsort(np.concatenate([np.where(forceMask)[0] for forceMask in forceMasks]))
    forceCounts = np.sum(forceMasks, axis=1)
    forceVecs = np.repeat(frcVecs / forceCounts[:,None], forceCounts, 0)[forceVecIdxs]

    print(innerIdxs.shape, forceIdxs.shape, fixedIdxs.shape)

    writeTopVoxelFile(resFile, res, innerIdxs, forceIdxs, forceVecs, fixedIdxs)
    return res, innerIdxs, forceIdxs, forceVecs, fixedIdxs

def writeFrcFile(fileName, funData, frcVecs):
    with open(fileName, 'w') as fh:
        fh.write('file %smesh\n'%os.path.basename(fileName)[:-3])
        fh.write('type hex\n')

        for fIdx, fData in enumerate(funData):
            fTag = 'fix' if fIdx < len(funData) - len(frcVecs) else 'flx'
            fh.write((fTag + ' r' + ' %g'*4 + '\n')%tuple(fData[0].tolist() + [fData[-1]]))
        
        for frcVec in frcVecs:
            fh.write('vec %g %g %g\n'%tuple(frcVec))
