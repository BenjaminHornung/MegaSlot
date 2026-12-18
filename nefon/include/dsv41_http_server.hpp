#pragma once

#include "dsv41_engine.hpp"
#include "dsv41_tokenizer.hpp"
#include "http_server.hpp"

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace httplib {
class Server;
}

namespace hf {
namespace dsv41 {

class Dsv41HttpServer {
public:
    Dsv41HttpServer(Dsv41Engine& engine,
                    const Dsv41Tokenizer& tokenizer,
                    const ServerConfig& cfg);
    ~Dsv41HttpServer();

    Dsv41HttpServer(const Dsv41HttpServer&) = delete;
    Dsv41HttpServer& operator=(const Dsv41HttpServer&) = delete;

    void run();
    void stop();

private:
    Dsv41Engine& engine_;
    const Dsv41Tokenizer& tok_;
    ServerConfig cfg_;
    std::unique_ptr<httplib::Server> svr_;
    std::mutex gen_mtx_;
    std::atomic<bool> stop_requested_{false};
    std::atomic<bool> busy_{false};
    std::atomic<uint64_t> total_requests_{0};
    std::atomic<uint64_t> total_prompt_tokens_{0};
    std::atomic<uint64_t> total_cached_tokens_{0};
    std::atomic<uint64_t> total_output_tokens_{0};
    std::atomic<uint64_t> total_spec_steps_{0};
    std::atomic<uint64_t> total_spec_accepted_{0};
};

} // namespace dsv41
} // namespace hf
