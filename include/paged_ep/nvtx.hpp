#pragma once
#if defined(PAGED_EP_HAS_NVTX)
  #include <nvtx3/nvtx3.hpp>
  #define PEP_CONCAT_(a, b) a##b
  #define PEP_CONCAT(a, b)  PEP_CONCAT_(a, b)
  #define PEP_RANGE(name) ::nvtx3::scoped_range PEP_CONCAT(pep_range_, __LINE__){name}
#else
  #define PEP_RANGE(name) ((void)0)
#endif