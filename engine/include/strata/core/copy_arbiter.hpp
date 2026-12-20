// [claude] E1262: a software priority for host -> VRAM copies.
//
// The copy engines have no priority between streams: a long background refill queued in one go (E1229: 230 ms after a
// 32K read) delays every copy queued after it, the first token's included.  The arbiter gives the background a budget
// instead of a queue: background jobs are cut into chunks, at most ONE chunk is in flight, and no new chunk is issued
// while a foreground copy is announced (foreground_begin/end).  A foreground copy then waits at most for the chunk
// already on the wire (~0.3 ms per 4 MiB at ~14 GB/s), not for the whole refill.
//
// Two background classes: B1 (wanted soon, e.g. hot experts a loan evicted) is always drained before B2 (cold).
// Single-threaded except the foreground counter: post/pump/drain/close belong to one thread (the serve loop);
// foreground_begin/end may come from any thread.  Opt-in: nothing in the engine uses it unless a caller does.
#pragma once

#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>

namespace strata::core {

class CopyArbiter {
public:
    struct Job {
        uint8_t* dst = nullptr;          // device
        const uint8_t* src = nullptr;    // host (pinned for a real overlap; pageable works, through the driver's staging)
        size_t n = 0;
    };
    enum Class { B1 = 0, B2 = 1 };

    CopyArbiter() = default;
    CopyArbiter(const CopyArbiter&) = delete;
    CopyArbiter& operator=(const CopyArbiter&) = delete;
    ~CopyArbiter() { close(); }

    // device: the card the jobs go to (the stream and event are created there).  chunk_bytes: the largest piece issued
    // at once (rounded down to 4 KiB, at least 4 KiB).
    bool open(int device, size_t chunk_bytes, std::string& err) {
        close();
        int prev = 0;
        cudaGetDevice(&prev);
        if (cudaSetDevice(device) != cudaSuccess || cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&done_, cudaEventDisableTiming) != cudaSuccess) {
            err = std::string("copy arbiter: ") + cudaGetErrorString(cudaGetLastError());
            cudaSetDevice(prev);
            close();
            return false;
        }
        cudaSetDevice(prev);
        device_ = device;
        chunk_ = chunk_bytes < 4096 ? 4096 : chunk_bytes & ~(size_t) 4095;
        return true;
    }

    void close() {
        if (stream_ != nullptr) {
            cudaStreamSynchronize(stream_);
            cudaStreamDestroy(stream_);
        }
        if (done_ != nullptr) cudaEventDestroy(done_);
        stream_ = nullptr;
        done_ = nullptr;
        in_flight_ = false;
        q_[0].clear();
        q_[1].clear();
        queued_bytes_ = 0;
    }

    bool on() const { return stream_ != nullptr; }
    size_t chunk_bytes() const { return chunk_; }
    size_t queued_bytes() const { return queued_bytes_; }
    uint64_t chunks_issued() const { return chunks_; }

    void foreground_begin() { fg_.fetch_add(1, std::memory_order_acq_rel); }
    void foreground_end() { fg_.fetch_sub(1, std::memory_order_acq_rel); }
    bool foreground_busy() const { return fg_.load(std::memory_order_acquire) > 0; }

    void post(const Job& j, Class c = B2) {
        if (j.n == 0) return;
        q_[c].push_back(j);
        queued_bytes_ += j.n;
    }

    // Issues at most one chunk: none while a foreground copy is announced or the previous chunk is still on the wire.
    // Returns the bytes issued (0: nothing issued), -1 on a copy error (err set).
    long long pump(std::string& err) {
        if (stream_ == nullptr || foreground_busy()) return 0;
        if (in_flight_) {
            const cudaError_t e = cudaEventQuery(done_);
            if (e == cudaErrorNotReady) return 0;
            if (e != cudaSuccess) {
                err = std::string("copy arbiter: ") + cudaGetErrorString(e);
                return -1;
            }
            in_flight_ = false;
        }
        std::deque<Job>& q = !q_[B1].empty() ? q_[B1] : q_[B2];
        if (q.empty()) return 0;
        Job& j = q.front();
        const size_t n = j.n < chunk_ ? j.n : chunk_;
        if (cudaMemcpyAsync(j.dst, j.src, n, cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
            cudaEventRecord(done_, stream_) != cudaSuccess) {
            err = std::string("copy arbiter: ") + cudaGetErrorString(cudaGetLastError());
            return -1;
        }
        in_flight_ = true;
        ++chunks_;
        queued_bytes_ -= n;
        j.dst += n;
        j.src += n;
        j.n -= n;
        if (j.n == 0) q.pop_front();
        return (long long) n;
    }

    // Nothing queued and nothing on the wire.
    bool idle() {
        if (in_flight_ && cudaEventQuery(done_) == cudaSuccess) in_flight_ = false;
        return !in_flight_ && queued_bytes_ == 0;
    }

    // Everything queued, now and in order, then waits (shutdown, or a caller that must see the bytes: a cache shrink).
    bool drain(std::string& err) {
        if (stream_ == nullptr) return true;
        for (int c = 0; c < 2; ++c)
            for (const Job& j : q_[c])
                if (cudaMemcpyAsync(j.dst, j.src, j.n, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
                    err = std::string("copy arbiter drain: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
        q_[0].clear();
        q_[1].clear();
        queued_bytes_ = 0;
        if (cudaStreamSynchronize(stream_) != cudaSuccess) {
            err = std::string("copy arbiter drain: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        in_flight_ = false;
        return true;
    }

    cudaStream_t stream() const { return stream_; }
    int device() const { return device_; }

private:
    cudaStream_t stream_ = nullptr;
    cudaEvent_t done_ = nullptr;
    int device_ = -1;
    size_t chunk_ = 4u << 20;
    bool in_flight_ = false;
    std::deque<Job> q_[2];
    size_t queued_bytes_ = 0;
    uint64_t chunks_ = 0;
    std::atomic<int> fg_{0};
};

}  // namespace strata::core
