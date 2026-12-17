# spectraldr

The package represents work in progress on topic of spectral dimensionality 
reduction methods.

## Availability

The package is hosted on GitHub

[GitHub link](https://github.com/rikardstanic/spectraldr)

## Installation - PyPI

Run the following command to install package from PyPI

```bash
pip install spectraldr
```

## Notebooks - GitHub download

Notebooks are contained in `ipynb` folder at project root. 
Their main purpose was in writing the MDPI article associated with this project.
Some datasets used in notebooks are not distributed due to their unclear 
licensing terms.

## Source code - GitHub download

Source code for Python implementation of `spectraldr` is located in 

```src/spectraldr```

Source code for MATLAB implementation of MVU is located in 

```src/matlab```

---

## Requirements

Using Mvu class (Maximum Variance Unfolding) of `spectraldr` package requires 
MATLAB Runtime version 24.1.
MATLAB Runtime is not included in the `spectraldr` package and must be installed 
separately by the user.
It can be downloaded from:

[MATLAB Runtime webpage](https://www.mathworks.com/products/compiler/matlab-runtime.html)

Python version >=3.9 and <=3.11 is also required.

Conda environment that satisfies Python version requirement is advised in case 
later version of Python is installed on the machine.

---

## License

`spectraldr` is distributed under the terms of the 
GNU General Public License (GNU GPL), version 2 or, 
at the user's option, any later version (GPL-2.0-or-later).
The complete license text is available in the LICENSE.txt file.
This package includes a compiled MATLAB component that uses SeDuMi 1.3, 
which is also distributed under the GPL-2.0-or-later license.

---

## Contact

stanicrikard7@gmail.com