#include "paged_ep/nvtx.hpp"

namespace paged_ep { const char* version(); }

int main() {
    PEP_RANGE("smoke");
    return paged_ep::version() != nullptr ? 0 : 1;
}