// Host-only stub for the weights module's test seams that src/weights/file_reader.cpp calls. The CUDA backend's
// implementation also fails pinned allocations like cudaHostAlloc; this backend has no such seam, and the CLI only
// needs the residency query (kAuto: let the reader use cachestat when the kernel supports it).
#include "weights/test_seams.h"

namespace mi::weights::testing {

ResidencyQuery residency_query() { return ResidencyQuery::kAuto; }

}  // namespace mi::weights::testing
