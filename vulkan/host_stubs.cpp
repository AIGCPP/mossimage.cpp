// Host-only test seam stubs for the CUDA-free Vulkan build (file_reader.cpp queries residency_query()).
#include "weights/test_seams.h"

namespace mi::weights::testing {

ResidencyQuery residency_query() { return ResidencyQuery::kAuto; }

}  // namespace mi::weights::testing
