#include <anneal-core.hpp>

#include <cstring>
#include <iostream>

int main() {
    anneal::anneal_box_options_t options{};
    options.struct_size = sizeof(options);
    if (anneal::anneal_box_options_default(&options) != anneal::ANNEAL_SUCCESS) {
        std::cerr << anneal::anneal_last_error() << '\n';
        return 1;
    }
    if (std::strcmp(anneal::version(), ANNEAL_CORE_VERSION) != 0) {
        std::cerr << "Header and library versions differ\n";
        return 1;
    }
    std::cout << "Anneal " << anneal::version() << " starts with "
              << options.replicas << " replicas\n";
    return options.replicas > 0 && options.struct_size == sizeof(options) ? 0 : 1;
}
