#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/eigen.h>
#include <learning/independences/independence.hpp>
#include <learning/independences/hybrid/mixed_knncmi.hpp>
#include <util/util_types.hpp>

namespace py = pybind11;

using learning::independences::IndependenceTest,
    learning::independences::hybrid::MixedKMutualInformation;

using util::random_seed_arg;

class PyIndependenceTest : public IndependenceTest {
public:
    using IndependenceTest::IndependenceTest;

    double pvalue(const std::string& v1, const std::string& v2) const override {
        PYBIND11_OVERRIDE_PURE(double,           /* Return type */
                               IndependenceTest, /* Parent class */
                               pvalue,           /* Name of function in C++ (must match Python name) */
                               v1,
                               v2,
                               std::nullopt /* Argument(s) */
        );
    }

    double pvalue(const std::string& v1, const std::string& v2, const std::string& ev) const override {
        PYBIND11_OVERRIDE_PURE(double,           /* Return type */
                               IndependenceTest, /* Parent class */
                               pvalue,           /* Name of function in C++ (must match Python name) */
                               v1,
                               v2,
                               ev /* Argument(s) */
        );
    }

    double pvalue(const std::string& v1, const std::string& v2, const std::vector<std::string>& ev) const override {
        PYBIND11_OVERRIDE_PURE(double,           /* Return type */
                               IndependenceTest, /* Parent class */
                               pvalue,           /* Name of function in C++ (must match Python name) */
                               v1,
                               v2,
                               ev /* Argument(s) */
        );
    }

    int num_variables() const override {
        PYBIND11_OVERRIDE_PURE(int,              /* Return type */
                               IndependenceTest, /* Parent class */
                               num_variables     /* Name of function in C++ (must match Python name) */
        );
    }

    std::vector<std::string> variable_names() const override {
        PYBIND11_OVERRIDE_PURE(std::vector<std::string>, /* Return type */
                               IndependenceTest,         /* Parent class */
                               variable_names            /* Name of function in C++ (must match Python name) */
        );
    }

    const std::string& name(int i) const override {
        PYBIND11_OVERRIDE_PURE(const std::string&, /* Return type */
                               IndependenceTest,   /* Parent class */
                               name,               /* Name of function in C++ (must match Python name) */
                               i                   /* Argument(s) */
        );
    }

    bool has_variables(const std::string& name) const override {
        PYBIND11_OVERRIDE_PURE(bool,             /* Return type */
                               IndependenceTest, /* Parent class */
                               has_variables,    /* Name of function in C++ (must match Python name) */
                               name              /* Argument(s) */
        );
    }

    bool has_variables(const std::vector<std::string>& cols) const override {
        PYBIND11_OVERRIDE_PURE(bool,             /* Return type */
                               IndependenceTest, /* Parent class */
                               has_variables,    /* Name of function in C++ (must match Python name) */
                               cols              /* Argument(s) */
        );
    }
};

void pybindings_independence_tests(py::module& root) {
    py::class_<IndependenceTest, PyIndependenceTest, std::shared_ptr<IndependenceTest>> indep_test(
        root, "IndependenceTest", R"doc(
The :class:`IndependenceTest` is an abstract class defining an interface for a conditional test of independence.

An :class:`IndependenceTest` is defined over a set of variables and can calculate the p-value of any conditional test on
these variables.
)doc");
    indep_test
        .def(py::init<>(), R"doc(
Initializes an :class:`IndependenceTest`.
)doc")
        .def(
            "pvalue",
            [](IndependenceTest& self, const std::string& v1, const std::string& v2) { return self.pvalue(v1, v2); },
            py::arg("x"),
            py::arg("y"),
            R"doc(
Calculates the p-value of the unconditional test of independence :math:`x \perp y`.

:param x: A variable name.
:param y: A variable name.
:returns: The p-value of the unconditional test of independence :math:`x \perp y`.
)doc")
        .def(
            "pvalue",
            [](IndependenceTest& self, const std::string& v1, const std::string& v2, const std::string& cond) {
                return self.pvalue(v1, v2, cond);
            },
            py::arg("x"),
            py::arg("y"),
            py::arg("z"),
            R"doc(
Calculates the p-value of an univariate conditional test of independence :math:`x \perp y \mid z`.

:param x: A variable name.
:param y: A variable name.
:param z: A variable name.
:returns: The p-value of an univariate conditional test of independence :math:`x \perp y \mid z`.
)doc")
        .def(
            "pvalue",
            [](IndependenceTest& self, const std::string& v1, const std::string& v2, std::vector<std::string>& cond) {
                return self.pvalue(v1, v2, cond);
            },
            py::arg("x"),
            py::arg("y"),
            py::arg("z"),
            R"doc(
Calculates the p-value of a multivariate conditional test of independence :math:`x \perp y \mid \mathbf{z}`.

:param x: A variable name.
:param y: A variable name.
:param z: A list of variable names.
:returns: The p-value of a multivariate conditional test of independence :math:`x \perp y \mid \mathbf{z}`.
)doc")
        .def("num_variables", &IndependenceTest::num_variables, R"doc(
Gets the number of variables of the :class:`IndependenceTest`.

:returns: Number of variables of the :class:`IndependenceTest`.
)doc")
        .def("variable_names", &IndependenceTest::variable_names, R"doc(
Gets the list of variable names of the :class:`IndependenceTest`.

:returns: List of variable names of the :class:`IndependenceTest`.
)doc")
        .def("name", &IndependenceTest::name, py::arg("index"), R"doc(
Gets the variable name of the index-th variable.

:param index: Index of the variable.
:returns: Variable name at the ``index`` position.
)doc");

    {
        py::options options;
        options.disable_function_signatures();

        indep_test
            .def("has_variables",
                 py::overload_cast<const std::string&>(&IndependenceTest::has_variables, py::const_),
                 py::arg("variables"))
            .def("has_variables",
                 py::overload_cast<const std::vector<std::string>&>(&IndependenceTest::has_variables, py::const_),
                 py::arg("variables"),
                 R"doc(
has_variables(self: pybnesian.IndependenceTest, variables: str or List[str]) -> bool

Checks whether this :class:`IndependenceTest` has the given ``variables``.

:param variables: Name or list of variables.
:returns: True if the :class:`IndependenceTest` is defined over the set of ``variables``, False otherwise.
)doc");
    }

    py::class_<MixedKMutualInformation, IndependenceTest, std::shared_ptr<MixedKMutualInformation>>(
        root, "MixedKMutualInformation", R"doc(
This class implements a non-parametric independence test that is based on the estimation of the mutual information
using k-nearest neighbors, accelerated using vantage-point trees (VP-Trees). This independence is implemented for a mix of categorical and continuous data.

This independence test is based on both [MSCMI]_ and [MixedCMIKnn]_.
)doc")
        .def(py::init([](DataFrame df,
                         int k,
                         std::optional<unsigned int> seed,
                         int shuffle_neighbors,
                         int samples,
                         std::string scaling,
                         bool gamma_approx,
                         bool adaptive_k,
                         int tree_leafsize) {
                 if (scaling != "normalized_rank" && scaling != "min_max") {
                     throw std::invalid_argument("scaling must be either 'min_max' or 'normalized_rank'");
                 }
                 return MixedKMutualInformation(df,
                                                k,
                                                random_seed_arg(seed),
                                                shuffle_neighbors,
                                                samples,
                                                scaling,
                                                gamma_approx,
                                                adaptive_k,
                                                tree_leafsize);
             }),
             py::arg("df"),
             py::arg("k") = 10,
             py::arg("seed") = std::nullopt,
             py::arg("shuffle_neighbors") = 5,
             py::arg("samples") = 1000,
             py::arg("scaling") = "min_max",
             py::arg("gamma_approx") = true,
             py::arg("adaptive_k") = true,
             py::arg("tree_leafsize") = 16,
             R"doc(
Initializes a :class:`MixedKMutualInformation` for data ``df``. ``k`` is the number of neighbors in the k-nn model used to
estimate the mutual information.

This is a permutation independence test, so ``samples`` defines the number of permutations. ``shuffle neighbors``
(:math:`k_{perm}` in the original paper [MixedCMIKnn]_) defines how many neighbors are used to perform the conditional
permutations. ``adaptive k`` enforces an upper bound for both ``k`` and ``shuffle neighbors``, so they are not greater
than the smallest cluster size (discrete configuration), as suggested in [MixedCMIKnn]_.

:param df: DataFrame on which to calculate the independence tests.
:param k: number of neighbors in the k-nn model used to estimate the mutual information.
:param seed: A random seed number. If not specified or ``None``, a random seed is generated.
:param shuffle_neighbors: Number of neighbors used to perform the conditional permutation.
:param samples: Number of permutations for the :class:`MixedKMutualInformation`.
:param scaling: Transformation for the continuous variables to the [0,1] range. Can be either "min_max" or "normalized_rank".
:param gamma_approx: Whether or not to approximate the p-value by fitting a gamma distribution with the first three moments of the permutation statistics.
:param adaptive_k: If set to ``True``, upper bounds both ``k`` and ``shuffle neighbors`` to the minimum discrete configuration size, as in [MixedCMIKnn]_. If set to ``False``,
 allows the k-nn model to consider dependencies between distinct discrete values, and is more biased towards zero estimates as in [MSCMI]_.
:param tree_leafsize: Maximum size for the VP-Tree leaves to abandon pruning for a brute force approach.

)doc")
        .def(
            "mi",
            [](MixedKMutualInformation& self, const std::string& x, const std::string& y) { return self.mi(x, y); },
            py::arg("x"),
            py::arg("y"),
            R"doc(
Estimates the unconditional mutual information :math:`\text{MI}(x, y)`.

:param x: A variable name.
:param y: A variable name.
:returns: The unconditional mutual information :math:`\text{MI}(x, y)`.
)doc")
        .def(
            "mi",
            [](MixedKMutualInformation& self, const std::string& x, const std::string& y, const std::string& z) {
                return self.mi(x, y, z);
            },
            py::arg("x"),
            py::arg("y"),
            py::arg("z"),
            R"doc(
Estimates the univariate conditional mutual information :math:`\text{MI}(x, y \mid z)`.

:param x: A variable name.
:param y: A variable name.
:param z: A variable name.
:returns: The univariate conditional mutual information :math:`\text{MI}(x, y \mid z)`.
)doc")
        .def(
            "mi",
            [](MixedKMutualInformation& self,
               const std::string& x,
               const std::string& y,
               const std::vector<std::string>& z) { return self.mi(x, y, z); },
            py::arg("x"),
            py::arg("y"),
            py::arg("z"),
            R"doc(
Estimates the multivariate conditional mutual information :math:`\text{MI}(x, y \mid \mathbf{z})`.

:param x: A variable name.
:param y: A variable name.
:param z: A list of variable names.
:returns: The multivariate conditional mutual information :math:`\text{MI}(x, y \mid \mathbf{z})`.
)doc");
}
