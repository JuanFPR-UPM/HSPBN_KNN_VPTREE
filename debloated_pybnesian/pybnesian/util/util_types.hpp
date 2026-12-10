#ifndef PYBNESIAN_UTIL_UTIL_TYPES_HPP
#define PYBNESIAN_UTIL_UTIL_TYPES_HPP
#include <random>
#include <optional>

namespace util {

class random_seed_arg {
public:
    random_seed_arg() : m_value(std::random_device{}()) {}
    random_seed_arg(unsigned int arg) : m_value(arg) {}
    random_seed_arg(std::optional<unsigned int> arg) {
        if (arg) {
            m_value = *arg;
        } else {
            m_value = std::random_device{}();
        }
    }

    operator unsigned int() { return m_value; }

private:
    unsigned int m_value;
};

}  // namespace util

#endif  // PYBNESIAN_UTIL_UTIL_TYPES_HPP