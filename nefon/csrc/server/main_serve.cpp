#include "engine.hpp"
#include "tokenizer.hpp"
#include "http_server.hpp"
#include "serve_cli.hpp"
#include "inkling2_config.hpp"
#include "inkling2_chat.hpp"
#include "inkling2_dflash2.cuh"
#include "inkling2_dspark.cuh"
#include "inkling2_engine.hpp"
#include "inkling2_http_server.hpp"

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

using namespace hf;

static OpenAiHttpServer* g_server = nullptr;
static inkling2::Inkling2HttpServer* g_inkling2_server = nullptr;
static void on_signal(int) {
    if (g_server) g_server->stop();
    if (g_inkling2_server) g_inkling2_server->stop();
}

int main(int argc, char** argv) {
    ServeCliOptions opt;
    try {
        opt = parse_serve_cli(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }

    if (opt.show_version) {
        std::printf("nefon-serve %s\n", NEFON_VERSION);
        return 0;
    }
    if (opt.show_help) {
        print_serve_usage();
        return 0;
    }
    for (const auto& flag : opt.unknown_flags) {
        std::fprintf(stderr, "warning: unknown flag ignored: %s\n", flag.c_str());
    }

    if (opt.model_dir.empty()) {
        std::fprintf(stderr, "Error: --model <dir> is required. Run with --help for usage.\n");
        return 1;
    }

    apply_serve_cli_env(opt);

    try {
        if (detect_model_arch(opt.model_dir) == ModelArch::Inkling2_Loop) {
            std::string tok_dir = opt.model_dir;
            if (tok_dir.size() >= 5 && tok_dir.compare(tok_dir.size() - 5, 5, ".gguf") == 0) {
                auto slash = tok_dir.find_last_of('/');
                tok_dir = (slash == std::string::npos) ? "." : tok_dir.substr(0, slash);
            }
            inkling2::Inkling2Tokenizer tok;
            tok.load(tok_dir);

            inkling2::Inkling2Engine engine;
            inkling2::Inkling2EngineOptions iopt;
            iopt.device_id = opt.ecfg.device_id;
            if (opt.scfg.max_context_override > 0) {
                iopt.max_seq_len = opt.scfg.max_context_override;
            }
            if (opt.ecfg.vram_arena_mib > 0) {
                iopt.vram_budget_bytes = opt.ecfg.vram_arena_mib << 20;
            }
            engine.init(opt.model_dir, iopt);

            inkling2::DSparkDrafter dspark;
            inkling2::DFlash2Drafter dflash2;
            inkling2::DSparkDrafter* dspark_ptr = nullptr;
            inkling2::DFlash2Drafter* dflash2_ptr = nullptr;
            cudaDeviceProp prop{};
            (void)cudaGetDeviceProperties(&prop, iopt.device_id);
            const bool is_igpu = (prop.integrated != 0);
            {
                const std::string df2_path = tok_dir + "/dflash2.safetensors";
                const bool want_df2 = (std::getenv("NEFON_NO_DFLASH2") == nullptr) &&
                                      (std::getenv("NEFON_DSPARK") == nullptr);
                if (want_df2 && std::filesystem::exists(df2_path)) {
                    dflash2.init(df2_path, engine);
                    engine.enable_tap_capture(true);
                    engine.set_tap_callback([&dflash2](float* const taps[4], int p0, int M) {
                        dflash2.ingest_taps(taps, p0, M);
                    });
                    dflash2_ptr = &dflash2;
                } else {
                    const bool force_on  = (std::getenv("NEFON_DSPARK") != nullptr);
                    const bool force_off = (std::getenv("NEFON_NO_DSPARK") != nullptr);
                    const bool want_dspark = force_on || (!force_off && !is_igpu);
                    const std::string dspark_path = tok_dir + "/dspark-Inkling-2-Mini-Q8_0.gguf";
                    if (want_dspark && std::filesystem::exists(dspark_path)) {
                        dspark.init(dspark_path, engine, iopt.max_seq_len);
                        engine.enable_tap_capture(true);
                        engine.set_tap_callback([&dspark](float* const taps[4], int p0, int M) {
                            dspark.ingest_taps(taps, p0, M);
                        });
                        dspark_ptr = &dspark;
                    }
                }
            }

            if (opt.scfg.model_id == "qwen4-35b-a3b-heretic-exl3-4bpw") {
                opt.scfg.model_id = "inkling-2-mini";
            }
            inkling2::Inkling2HttpServer server(engine, tok, opt.scfg, dspark_ptr, dflash2_ptr, is_igpu);
            g_inkling2_server = &server;
            std::signal(SIGPIPE, SIG_IGN);
            std::signal(SIGINT, on_signal);
            std::signal(SIGTERM, on_signal);
            server.run();
            return 0;
        }

        Qwen4Tokenizer tok;
        tok.load(opt.model_dir);

        HyperFoldEngine engine;
        engine.init(opt.model_dir, opt.ecfg);

        opt.scfg.model_dir = opt.model_dir;  // enables the vision tower for multimodal requests
        OpenAiHttpServer server(engine, tok, opt.scfg);
        g_server = &server;
        std::signal(SIGPIPE, SIG_IGN);
        std::signal(SIGINT, on_signal);
        std::signal(SIGTERM, on_signal);
        server.run();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[FATAL] %s\n", e.what());
        return 1;
    }
    return 0;
}
