# Third-party components shipped in `app\`

| Component | License / note |
|---|---|
| **OpenFace 2.2** (CMU MultiComp Lab; T. Baltrusaitis et al.) - landmark/pose engine and its models (`app\model`, `app\AU_predictors`, `app\classifiers`) | **Academic / non-commercial.** See `licenses\OpenFace-license.txt` and `licenses\Copyright.txt`. Commercial use needs a license from Carnegie Mellon University. |
| OpenCV 4.1 (`opencv_world410.dll`, ffmpeg) | Apache-2.0 / LGPL (ffmpeg) |
| OpenBLAS (`openblas.dll`) and its runtime libraries | BSD-3-Clause |
| dlib (compiled into the native bridge) | Boost Software License |
| Accord.NET 3.8 | LGPL-2.1 |
| MathNet.Numerics, Newtonsoft.Json, ScottPlot, SkiaSharp, OpenCvSharp, Keras.NET, Numpy.NET, pythonnet | permissive (MIT / Apache-2.0 style) |
| ZeroMQ (libzmq, libsodium) | LGPL / ISC |
| Microsoft Visual C++ runtime DLLs (`vcruntime140.dll`, `msvcp140*.dll`, `concrt140.dll`, `vccorlib140.dll`) | redistributed app-local under the Visual Studio redistribution terms |
| TensorFlow / Keras (**not shipped**; installed by `setup_python.bat`) | Apache-2.0 |
| AGENet gaze network weights (`app\WholeModel_15thEpoch.h5`) | **TODO (maintainers):** state the license/terms of the weights and of the training data |

If you publish results obtained with this software, please cite OpenFace and the AGENet publication (**TODO: add reference**).
