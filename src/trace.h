// FFXVK_TRACE_RING: a low-overhead in-memory trace of the DLL's synchronisation (critical sections, events, CPU
// semaphore waits/signals, queue submissions with timeline values), dumped on demand (ffxvkTraceDump). Off by default.
#pragma once

#include <cstdint>
#include <vulkan/vulkan.h>

namespace ffxvk::trace {

bool enabled();
void record(const char* format, ...) __attribute__((format(printf, 1, 2)));
// timeline semaphores worth reporting in a dump (those waited on or signalled)
void noteSemaphore(VkSemaphore semaphore);
void submit(const char* who, VkQueue queue, uint32_t count, const VkSubmitInfo* submits);

// Always on (no FFXVK_TRACE_RING needed): a Windows stand-in refusing a call. Prints
// "ffxvk: refused <function> (line N): error E" to stderr once per call site and records it in the ring.
// Returns `code` so it slots into `return lastError() = refused(__func__, __LINE__, code), value;`.
uint32_t refused(const char* function, int line, uint32_t code);

// Always-on health counters (relaxed atomics; cheap). Exported through ffxvkGetStats.
void countPresent(int result);
void countCpuWait(uint64_t nanoseconds, int result);

} // namespace ffxvk::trace
