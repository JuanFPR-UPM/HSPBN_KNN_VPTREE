#include <pybind11/pybind11.h>

namespace py = pybind11;

void pybindings_independence_tests(py::module& root);

void pybindings_learning(py::module& root) {
    pybindings_independence_tests(root);
}