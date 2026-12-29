#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>
namespace fh {
struct ArgCopy { // a captured kernel owns its arguments, like a hipGraph node does
    std::vector<std::vector<char>> bytes;
    std::vector<void*> ptr;
};
struct Op {
    enum K { Kernel, Graph, H2D, D2H, D2D, H2H, Memset, Sync, Wait, Record } kind = Kernel;
    std::string name;
    const void* func = nullptr;
    unsigned grid[3] = {1, 1, 1}, block[3] = {1, 1, 1};
    size_t bytes = 0;
    uint64_t host_args = 0;
    int nargs = 0, stream = 0;
    bool in_graph = false, captured = false, blocking = false, any_order = false;
    void* dst = nullptr;
    const void* src = nullptr;
    std::vector<uint64_t> raw;                       // argument values, only for watched kernels
    std::shared_ptr<ArgCopy> copy;                   // only while capturing
    long seq = 0;                                    // order of the first launch, kept when a graph node is launched again
    int bank = -1; // counter bank of a split-K projection kernel, -1 = the kernel has none
    const void* tail_counter = nullptr;                      // set if a residual update runs as the tail of this kernel
    int tail_total = 0;                                      // column blocks that have to arrive before it runs
    std::vector<std::pair<const void*, bool>> tail_args;     // its buffers, true = written
    std::string lora;                                        // set if LoRA stage 2 runs as the tail of this kernel (LoraTail), see fakehip.cpp
    std::vector<std::pair<const void*, bool>> lora_args;     // its buffers, true = written
    std::vector<std::pair<const void*, bool>> args;  // pointer, written
    std::shared_ptr<const std::vector<Op>> original; // Graph: the capture this graph was sorted from, nullptr = it was not sorted
};
void start();
std::vector<Op> stop();
struct Region {
    std::string tag;
    void* p;
    size_t n;
};
std::vector<Region>& regions();
bool is_host(const void*);
bool is_dev(const void*);
uintptr_t alloc_base(const void*);
std::string demangled(const void* f);
extern size_t dev_used, host_used;
extern std::function<void(const Op&, void**)> on_launch;
extern std::function<void(const Op&)> on_exec;
extern std::function<void()> on_sync;                                   // the CPU waited for the GPU
extern std::function<void(const void* dst, const void* src, size_t n)> on_copy;  // before a copy runs
std::vector<std::string>& watch();
}  // namespace fh
