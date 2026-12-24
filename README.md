# Scaling and free-stream preservation of upwind summation-by-parts methods on curved meshes

[![License: MIT](https://img.shields.io/badge/License-MIT-success.svg)](https://opensource.org/licenses/MIT)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25576739.svg)](https://doi.org/10.5281/zenodo.25576739)

This repository contains information and code to reproduce the results presented
in the article
```bibtex
@online{lampert2026scaling,
  title={Scaling and free-stream preservation of upwind summation-by-parts
         methods on curved meshes},
  author={Lampert, Joshua and Winters, Andrew R. and Ranocha, Hendrik},
  year={2026},
  month={12},
  eprint={2612.39647},
  eprinttype={arxiv},
  eprintclass={math.NA}
}
```

If you find these results useful, please cite the article mentioned above. If you
use the implementations provided here, please **also** cite this repository as
```bibtex
@misc{lampert2026scalingRepro,
  title={Reproducibility repository for
         "{S}caling and free-stream preservation of upwind summation-by-parts
         methods on curved meshes"},
  author={Lampert, Joshua and Winters, Andrew R. and Ranocha, Hendrik},
  year={2026},
  howpublished={\url{https://github.com/ranocha/2026_fsp_upwind_sbp}},
  doi={10.5281/zenodo.25576739}
}
```


## Abstract

Upwind summation-by-parts operators combined with flux vector splitting yield
high-order finite difference methods with built-in dissipation. On curved
meshes, the formulation of Ranocha et al. [J. Comput. Phys. 520 (2025) 113471,
https://doi.org/10.1016/j.jcp.2024.113471] evaluates the flux vector splitting
with the contravariant vectors of the mapping, whose length is proportional to
the element size. We show that this scales the dissipation incorrectly. As a
consequence, the scheme depends on the unit of length, loses one order of the
truncation error under element refinement in two space dimensions, requires time
steps proportional to the square of the grid spacing, and does not reduce to the
Cartesian scheme. Moreover, it preserves free streams only under conditions on
the splitting, the operator, and the mesh, and we correct the corresponding
theorem. We compare correctly scaled alternatives that only use the upwind
operators, including two variants that preserve free streams for every splitting
and every mesh. Numerical experiments for the compressible Euler equations
illustrate the accuracy, time step restrictions, robustness, and cost of the
variants.


## Numerical experiments

To reproduce the numerical experiments presented in this article, you need
to install [Julia](https://julialang.org/).
The numerical experiments presented in this article were performed using
Julia v1.10.14 on a MacBook Pro with an Apple M4 Max processor.

First, you need to download this repository, e.g., by cloning it with `git`
or by downloading an archive via the GitHub interface. Then, you need to start
Julia in the `code` directory of this repository and follow the instructions
described in the `README.md` file therein.

The directory `data` contains the results of the runs used in the article,
and the directory `figures` contains the figures created from them.


## Authors

- Joshua Lampert (University of Hamburg, Germany)
- Andrew R. Winters (Linköping University, Sweden)
- [Hendrik Ranocha](https://ranocha.de) (Johannes Gutenberg University Mainz, Germany)


## License

The code in this repository is published under the MIT license, see the
`LICENSE` file.


## Disclaimer

Everything is provided as is and without warranty. Use at your own risk!
