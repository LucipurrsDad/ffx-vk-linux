#include "trace.h"

#include "ffx_vk_linux_stats.h"

#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <mutex>
#include <set>
#include <string>
#include <utility>

namespace ffxvk::trace {
namespace {
constexpr size_t kEntries = 1u << 15;
struct Entry {
    std::atomic<uint64_t> sequence{0};   // 0: never written
    uint64_t ns = 0;
    uint32_t tid = 0;
    char text[200] = {};
};
std::array<Entry, kEntries> ring;
std::atomic<uint64_t> head{0};
std::mutex semaphoresMutex;
std::set<uint64_t> semaphores;

uint64_t now() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return uint64_t(t.tv_sec) * 1000000000ull + uint64_t(t.tv_nsec);
}
struct Counters {
    std::atomic<uint64_t> presents{0}, presentErrors{0}, cpuWaits{0}, cpuWaitTimeouts{0}, cpuWaitMaxNs{0}, refusals{0};
} counters;
std::mutex refusedMutex;
std::set<std::pair<std::string, int>> refusedSites;
} // namespace

uint32_t refused(const char* function, int line, uint32_t code) {
    counters.refusals.fetch_add(1, std::memory_order_relaxed);
    bool first;
    {
        std::lock_guard<std::mutex> lock(refusedMutex);
        first = refusedSites.emplace(function ? function : "?", line).second;
    }
    if (first)
        std::fprintf(stderr, "ffxvk: refused %s (win32 stand-in, line %d): error %u. Further refusals here are counted, not printed\n",
                     function ? function : "?", line, code);
    record("refused %s line %d error %u", function ? function : "?", line, code);
    return code;
}

void countPresent(int result) {
    counters.presents.fetch_add(1, std::memory_order_relaxed);
    if (result < 0) counters.presentErrors.fetch_add(1, std::memory_order_relaxed);
}

void countCpuWait(uint64_t nanoseconds, int result) {
    counters.cpuWaits.fetch_add(1, std::memory_order_relaxed);
    if (result == VK_TIMEOUT) counters.cpuWaitTimeouts.fetch_add(1, std::memory_order_relaxed);
    uint64_t seen = counters.cpuWaitMaxNs.load(std::memory_order_relaxed);
    while (nanoseconds > seen && !counters.cpuWaitMaxNs.compare_exchange_weak(seen, nanoseconds, std::memory_order_relaxed)) {}
}

bool enabled() {
    static const bool on = std::getenv("FFXVK_TRACE_RING") != nullptr;
    return on;
}

void record(const char* format, ...) {
    if (!enabled()) return;
    const uint64_t sequence = head.fetch_add(1, std::memory_order_relaxed) + 1;
    Entry& e = ring[sequence % kEntries];
    e.ns = now();
    e.tid = uint32_t(syscall(SYS_gettid));
    va_list args;
    va_start(args, format);
    std::vsnprintf(e.text, sizeof e.text, format, args);
    va_end(args);
    e.sequence.store(sequence, std::memory_order_release);
}

void noteSemaphore(VkSemaphore semaphore) {
    if (!enabled() || !semaphore) return;
    std::lock_guard<std::mutex> lock(semaphoresMutex);
    semaphores.insert(uint64_t(semaphore));
}

void submit(const char* who, VkQueue queue, uint32_t count, const VkSubmitInfo* submits) {
    if (!enabled()) return;
    for (uint32_t i = 0; i < count; ++i) {
        const VkTimelineSemaphoreSubmitInfo* tl = nullptr;
        for (auto* h = static_cast<const VkBaseInStructure*>(submits[i].pNext); h; h = h->pNext)
            if (h->sType == VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO) tl = reinterpret_cast<const VkTimelineSemaphoreSubmitInfo*>(h);
        std::string line;
        for (uint32_t w = 0; w < submits[i].waitSemaphoreCount; ++w) {
            noteSemaphore(submits[i].pWaitSemaphores[w]);
            char item[64];
            const bool timeline = tl && w < tl->waitSemaphoreValueCount && tl->pWaitSemaphoreValues;
            std::snprintf(item, sizeof item, " W%llx%s%llu", (unsigned long long)uint64_t(submits[i].pWaitSemaphores[w]),
                          timeline ? ">=" : ":bin", timeline ? (unsigned long long)tl->pWaitSemaphoreValues[w] : 0ull);
            line += item;
        }
        for (uint32_t g = 0; g < submits[i].signalSemaphoreCount; ++g) {
            noteSemaphore(submits[i].pSignalSemaphores[g]);
            char item[64];
            const bool timeline = tl && g < tl->signalSemaphoreValueCount && tl->pSignalSemaphoreValues;
            std::snprintf(item, sizeof item, " S%llx%s%llu", (unsigned long long)uint64_t(submits[i].pSignalSemaphores[g]),
                          timeline ? "=" : ":bin", timeline ? (unsigned long long)tl->pSignalSemaphoreValues[g] : 0ull);
            line += item;
        }
        record("submit[%s] q%llx cb%u%s", who, (unsigned long long)uintptr_t(queue), submits[i].commandBufferCount, line.c_str());
    }
}

} // namespace ffxvk::trace

extern "C" {

__attribute__((visibility("default"))) int ffxvkTraceEnabled(void) { return ffxvk::trace::enabled() ? 1 : 0; }

__attribute__((visibility("default"))) void ffxvkGetStats(FfxvkStats* out) {
    if (!out) return;
    out->realPresents = ffxvk::trace::counters.presents.load(std::memory_order_relaxed);
    out->realPresentErrors = ffxvk::trace::counters.presentErrors.load(std::memory_order_relaxed);
    out->cpuWaits = ffxvk::trace::counters.cpuWaits.load(std::memory_order_relaxed);
    out->cpuWaitTimeouts = ffxvk::trace::counters.cpuWaitTimeouts.load(std::memory_order_relaxed);
    out->cpuWaitMaxNs = ffxvk::trace::counters.cpuWaitMaxNs.load(std::memory_order_relaxed);
    out->refusals = ffxvk::trace::counters.refusals.load(std::memory_order_relaxed);
}
__attribute__((visibility("default"))) void ffxvkResetWaitMax(void) { ffxvk::trace::counters.cpuWaitMaxNs.store(0, std::memory_order_relaxed); }
__attribute__((visibility("default"))) void ffxvkTraceNote(const char* text) { ffxvk::trace::record("note %s", text ? text : ""); }

__attribute__((visibility("default"))) void ffxvkTraceSubmit(const char* who, VkQueue queue, uint32_t count, const VkSubmitInfo* submits) {
    ffxvk::trace::submit(who, queue, count, submits);
}

__attribute__((visibility("default"))) void ffxvkTraceDump(VkDevice device, PFN_vkGetSemaphoreCounterValue counterValue, unsigned last) {
    using namespace ffxvk::trace;
    if (!enabled()) return;
    const uint64_t end = head.load();
    const uint64_t count = std::min<uint64_t>({end, last ? last : kEntries, kEntries});
    std::fprintf(stderr, "==== ffx-vk-linux trace: last %llu of %llu events\n", (unsigned long long)count, (unsigned long long)end);
    const uint64_t t0 = count ? ring[(end - count + 1) % kEntries].ns : 0;
    for (uint64_t s = end - count + 1; s <= end; ++s) {
        const Entry& e = ring[s % kEntries];
        if (e.sequence.load(std::memory_order_acquire) != s) continue;
        std::fprintf(stderr, "%9.3f ms t%u %s\n", double(e.ns - t0) / 1e6, e.tid, e.text);
    }
    if (device && counterValue) {
        std::lock_guard<std::mutex> lock(semaphoresMutex);
        std::fprintf(stderr, "==== timeline semaphore values now\n");
        for (uint64_t h : semaphores) {
            uint64_t value = 0;
            if (counterValue(device, VkSemaphore(h), &value) == VK_SUCCESS)
                std::fprintf(stderr, "  %llx = %llu\n", (unsigned long long)h, (unsigned long long)value);
        }
    }
}

} // extern "C"
