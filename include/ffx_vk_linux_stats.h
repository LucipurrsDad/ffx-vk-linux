// Always-on bridge health counters (no tracing needed). A healthy frame-generation run presents ~2 real images per
// game frame, has no present errors and no refusals; cpuWaitMaxNs is the longest CPU semaphore wait in AMD's threads
// since the last ffxvkResetWaitMax(). Standalone so it can be included without the FidelityFX API headers.
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct FfxvkStats {
    uint64_t realPresents, realPresentErrors, cpuWaits, cpuWaitTimeouts, cpuWaitMaxNs, refusals;
} FfxvkStats;
__attribute__((visibility("default"))) void ffxvkGetStats(FfxvkStats* out);
__attribute__((visibility("default"))) void ffxvkResetWaitMax(void);

#ifdef __cplusplus
}
#endif
