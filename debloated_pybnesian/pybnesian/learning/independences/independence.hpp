#ifndef PYBNESIAN_LEARNING_INDEPENDENCES_INDEPENDENCE_HPP
#define PYBNESIAN_LEARNING_INDEPENDENCES_INDEPENDENCE_HPP

#include <string>
#include <vector>
#include <dataset/dataset.hpp>
#include <util/util_types.hpp>

namespace learning::independences {

class IndependenceTest {
public:
    using int_iterator = typename std::vector<int>::const_iterator;
    using string_iterator = typename std::vector<std::string>::const_iterator;

    virtual ~IndependenceTest(){};

    virtual double pvalue(const std::string& v1, const std::string& v2) const = 0;
    virtual double pvalue(const std::string& v1, const std::string& v2, const std::string& ev) const = 0;
    virtual double pvalue(const std::string& v1, const std::string& v2, const std::vector<std::string>& ev) const = 0;

    virtual int num_variables() const = 0;
    virtual std::vector<std::string> variable_names() const = 0;
    virtual const std::string& name(int i) const = 0;
    virtual bool has_variables(const std::string& name) const = 0;
    virtual bool has_variables(const std::vector<std::string>& cols) const = 0;
};

}  // namespace learning::independences

#endif  // PYBNESIAN_LEARNING_INDEPENDENCES_INDEPENDENCE_HPP