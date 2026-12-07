<img src='https://bukenberger.net/papers/speedySheets.png' align="right" width="220">

# SpeedySheets

[![PDF](https://img.shields.io/badge/PDF-green)](https://bukenberger.net/pdfs/2026_bukenberger_speedy_stress-scaled_sheet_structure_synthesis.pdf)
[![CGF Paper](https://img.shields.io/badge/DOI-10.1145/3828611.3845636-blue)](https://doi.org/10.1145/3828611.3845636)

### Speedy Stress-Scaled Sheet Structure Synthesis
Companion implementation for our paper on generating lightweight and stiff infill sheet structures in seconds.

## Dependencies
Used libraries can be easily installed with `pip install -r requirements.txt`.
Make sure, that no library forcefully downgrades NumPy while installing.

**Required** are
* [scikit-fem](https://github.com/kinnala/scikit-fem) for all FEM related things (requires [meshio](https://github.com/nschloe/meshio))
* [NumPy](https://github.com/numpy/numpy) for vectorized arrays,
* [SciPy](https://github.com/scipy/scipy) for (sparse) matrix operations,
* [Jax](https://github.com/jax-ml/jax) & [Optax](https://github.com/google-deepmind/optax) for the optimization,
* [Meshlib](https://github.com/MeshInspector/MeshLib) for sheet intersections,
* [trimesh](https://github.com/mikedh/trimesh) & [drbutil](https://github.com/dbukenberger/drbutil) for various utilities.

**Optional** and recommended are 
* [PyPardiso](https://github.com/haasad/PyPardiso) for a parallelized CPU solver,
* [Mayavi](https://github.com/enthought/mayavi) and [Polyscope](https://github.com/nmwsharp/polyscope) for nice visuals and UI,
* [libigl](https://github.com/libigl/libigl-python-bindings) for faster system matrix computations,
* [PyVista](https://github.com/pyvista/pyvista) (faster) or [Open3D](https://github.com/isl-org/Open3D) for 3D iso-contours,
* [Shapely](https://github.com/shapely/shapely) & [Triangle](https://github.com/drufat/triangle) for 2D results.

Tested on Win 11 with Python 3.8 & 3.14 and on Ubuntu 24 with Python 3.12 using the latest versions of all dependencies, respectively.
JAX can be installed with hardware acceleration, this was also tested with CUDA support under WSL2.

## Run Examples
In the main directory you can run `python runExamples.py` to generate example results.
This script contains basic setups to recreate results (2D & 3D) from the paper and an overview of the required steps.
You can also run `python SheetObject.py` itself and play around with parameters at the bottom of the script to generate custom results.
Or you run `python SheetVis.py` for an interactive demo of the method and adjust parameters interactively.
This interactive UI lets you place fixations with a click on the on the object's hull.
Load application points are added with a right-click on the hull, with the force acting inward with an averaged normal direction of selected vertices.

# Usage
To create structures of your own objects you'll need a triangular (2D planar) `.obj` file or a tetrahedral (3D volume) `.msh` file as input, respectively.
Suitable tet-inputs can be generated using [fTetWild](https://github.com/wildmeshing/fTetWild) using the `--no-binary` option.

## Generating a Stress Field
Boundary conditions, i.e., fixed vertices and applied forces, can be defined in a `.frc` file using the following structure:
* First, the input file `file` (`file.obj/msh`) and mesh type `type` (`tri/quad/tet/hex`) are specified.
* Keywords `fix` and `flx` at the start of a line specify if selected vertices are either fixed or flexible (where forces are applied).
* Vertex selection has two modes `d` (dimension) and `r` (radius).
Thereby, `d` is followed by two numbers, the first (int) indicating the dimension (`0=x`, `1=y`, `2=z`) and the second (float) to specify the position of the selection plane.
This will select all vertices on the positive side of the plane, i.e., above the threshold.
For the inverse, precede the dimension with a `-`.
The radius selection is defined by a point coordinate (two floats in 2D, three in 3D) and a radius.
* The forces acting on the flexible vertices are given with the `vec` keyword as simple 2D or 3D vectors, respectively.
Multiple selections can be given different force vectors and are simply assigned by their order in the force-file.

Lets examine the included `bunny2D.frc` as an example:
```python
file bunny2D.obj	# the input file
type tri		# input type
fix d -1 -1		# fixed vertex selection
flx r -0.75 0.4 0.25	# flex vertex selection A
flx r 0.75 0 0.25	# flex vertex selection B
vec 0 -1		# force acting on A
vec 1 0			# force acting on B
```

* The `-1` in the fixed vertex selection indicates that we want to select all vertices below a threshold (`-`) in y-dimension (`1`), using a threshold value of `-1`.
* Vertex selection `A` includes all vertices around a point `(-0.75, 0.4)` within a radius of `0.25`.
* Vertex selection `B` includes all vertices around a point `(0.75, 0)` within a radius of `0.25`.
* Force vectors applied on selected vertices `A` and `B` are `(0, -1)` and `(1, 0)`, respectively.

Fixed and flexible vertex selections include only vertices from the objects boundary hull.
One can specify multiple force-files for the same input object.
Lines can be commented-out using `#`.

## Evaluation
Generated sheets are materialized and the resulting geometries are manifold surfaces, ready for use in 3D printer slicer software.
For simulation, they can also be tetrahedralized to be used with `FemObject.py` or serve as input for the [SGLDBench](https://github.com/PSLer/SGLDBench) Suite.

## Citation
You can cite the paper with:
```
@Article{bukenberger2024stress,
	author    = {Bukenberger, Dennis R. and Wu, Jun and Westermann, Rüdiger},
	title     = {{Speedy Stress-Scaled Sheet Structure Synthesis}},
	year      = {2026},
	pages     = {1-16},
	doi       = {10.1145/3828611.3845636},
	journal   = {ACM Symposium on Computational Fabrication},
	publisher = {Association for Computing Machinery},
}
```