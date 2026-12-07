from SheetObject import *

if __name__ == '__main__':

    # volume fraction, default is 0.5
    alpha = 0.5

    # number of sheets
    nSheets = 20

    # smoothing iterations
    nSmoothing = 10

    # apply field optimization (sign flip)
    #nSmoothing *= -1

    # field compression factor
    pFactor = 2

    # maximum overhang angle
    maxAngle = 90

    # 2D examples
    objNames = ['bunny2D', 'femur2D', 'spot2D']

    # 3D examples
    objNames += ['buddha', 'bunny', 'femur', 'fertility', 'kitten', 'spot']

    for objName in objNames[:1]:
        sObj = SheetObject('data/%s.frc'%objName)
        sObj.deform()
        sObj.computeField(nSmoothing, pFactor)
        sObj.computeSheets(nSheets)
        sObj.exportResults()
        

    sys.exit()
    # kitten without hull
    sObj = SheetObject('data/kitten.frc', [0,1,0])
    sObj.deform()
    sObj.computeField(-100, 4, 45)
    sObj.computeSheets(14)
    sObj.sVerts = sObj.sVerts[1:]
    sObj.sElems = sObj.sElems[1:]
    vs, ts = sObj.materializeSheets(alpha, withHull = False, quick = False)
    writeObjFile('results/kittenNoHull.obj', vs, ts)


    # femur as graph only
    sObj = SheetObject('data/femur.frc')
    sObj.deform()
    sObj.computeField(-10, 2)
    sObj.computeSheets(20)
    vs, ts = sObj.materializeSheetsGraph(alpha, quick=True)
    writeObjFile('results/femurGraph.obj', vs, ts)
