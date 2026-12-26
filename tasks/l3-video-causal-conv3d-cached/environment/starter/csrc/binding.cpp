#include <pybind11/pybind11.h>
#include <torch/extension.h>
PYBIND11_MODULE(c2a_ext, m) {
    m.doc() = "Starter stub";
}
