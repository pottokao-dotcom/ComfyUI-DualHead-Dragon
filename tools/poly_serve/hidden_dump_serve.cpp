// src/poly/hidden_dump.cpp - dh-hidden-dump: the engine as a text encoder.  Each prompt (token ids and pieces, as
// poly_tok writes them from templated strings) goes through eval() from position 0 in calls of max_rows() tokens,
// and Engine::tap hands back every layer's output rows; the ones asked for are written beside the final norm's rows
// (output_norm of the last layer's residual, what output.weight multiplies), in te_dump_gemma3's format, so the same
// reader takes either tool's file.
//
// dhd-med serve variant (ComfyUI-DualHeadDragon tools/poly_serve): same as upstream plus --serve.
// usage: poly_hidden_dump MODEL.gguf TOKENS.bin OUT.bin [options]   (kUsage)
// TOKENS.bin: repeated {u32 n, i32 ids[n], n x {u32 len, bytes} piece}
// OUT.bin   : u32 d, u32 n_extra, n_extra x i32 il; per prompt {u32 n, i32 ids[n], n x {u32 len, bytes} piece,
//             f32 h[n*d], n_extra x f32 layer[n*d], i32 argmax_last}
// layer il is the residual after block il+1 (llama.cpp's l_out-<il>); h is llama.cpp's t_embd (result_norm).
#include "engine.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

const char* const kUsage =
    "usage: poly_hidden_dump MODEL.gguf TOKENS.bin OUT.bin [options]\n"
    "  --layers L,L,...       the layers whose output rows are written beside h (default 19,23; 0-based, l_out-L)\n"
    "  --max-context N        the engine's context, the longest prompt (default 4096)\n"
    "  --prompt-batch N       the prompt's tokens one eval() takes (default the engine's, 1024)\n"
    "  --vram-reserve-mib N   VRAM left free after the expert cache is filled, as strata-poly's\n"
    "  --threads N            the CPU experts' threads\n"
    "  --no-gpu-experts       every routed expert on the CPU\n"
    "  --expert-profile FILE  the expert cache's order (read only)\n"
    "  --kv fp16|fp8          the attention caches' format (default fp16)\n"
    "  --cpu-share F          of a prompt batch's experts outside VRAM, the share the CPU computes (default 0: none,\n"
    "                         so the split does not follow timing; below 0: the engine's own, timed)\n"
    "  --adapt                let the expert cache change while prompts are read (default: frozen, no swaps, so a\n"
    "                         prompt's bits do not depend on the ones before it)\n"
    "  --repeat N             read the whole file N times (timing; only the last pass is written)\n"
    "  --images-list FILE     one .sve path per prompt (empty line = no picture)\n"
    "  --image-pad ID         pad token id to replace with picture rows (default 258880)\n"
    "  --serve                stay loaded: after each file read \"IN<TAB>OUT\" lines from stdin, print OK\n";

bool rd(FILE* f, void* p, size_t n) { return std::fread(p, 1, n, f) == n; }

int number(const std::string& opt, const char* v, long lo) {
    char* end = nullptr;
    errno = 0;
    const long n = std::strtol(v, &end, 10);
    if (end == v || *end || errno == ERANGE || n < lo || n > INT32_MAX)
        throw std::runtime_error(opt + " needs a whole number of at least " + std::to_string(lo));
    return (int) n;
}

struct Prompt {
    std::vector<int32_t> ids;
    std::vector<std::string> pieces;
};

void put(FILE* f, const void* p, size_t n) {
    if (std::fwrite(p, 1, n, f) != n) throw std::runtime_error("cannot write the output");
}


uint64_t fnv1a(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = (const uint8_t*) p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

struct Pictures {
    std::vector<float> rows;
    std::vector<strata::poly::Image> at;
};

std::string take_pictures(const std::string& path, int32_t pad, int n_embd, std::vector<int32_t>& ids, Pictures& out) {
    struct Record { int n, nx; size_t off; };
    std::vector<Record> records;
    out = Pictures{};
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return "cannot open " + path;
    std::string err;
    for (;;) {
        int32_t hdr[5];
        const size_t got = std::fread(hdr, sizeof(int32_t), 5, f);
        if (got == 0) break;
        if (got != 5 || hdr[0] != 0x31455653 || hdr[1] < 1 || hdr[1] > (1 << 20) || hdr[2] < 1 || hdr[3] < 1 ||
            (int64_t) hdr[2] * hdr[3] != hdr[1] || hdr[4] != n_embd) {
            err = "bad embeddings file (expected strata-vision records of width " + std::to_string(n_embd) + ")";
            break;
        }
        const size_t off = out.rows.size(), count = (size_t) hdr[1] * (size_t) n_embd;
        out.rows.resize(off + count);
        if (std::fread(out.rows.data() + off, sizeof(float), count, f) != count) { err = "short embeddings file"; break; }
        records.push_back({hdr[1], hdr[2], off});
    }
    std::fclose(f);
    if (!err.empty()) return err;
    size_t i = 0;
    for (size_t k = 0; k < records.size(); ++k) {
        const Record& r = records[k];
        while (i < ids.size() && ids[i] != pad) ++i;
        for (int j = 0; j < r.n; ++j)
            if (i + (size_t) j >= ids.size() || ids[i + (size_t) j] != pad)
                return "picture " + std::to_string(k + 1) + " has " + std::to_string(r.n) + " rows and prompt fewer places";
        const float* rows = out.rows.data() + r.off;
        const int32_t grid[2] = {r.n, r.nx};
        const uint64_t h = fnv1a(rows, (size_t) r.n * (size_t) n_embd * sizeof(float), fnv1a(grid, sizeof grid));
        for (int j = 0; j < r.n; ++j)
            ids[i + (size_t) j] = -1 - (int32_t) ((h + (uint64_t) j * 0x9E3779B97F4A7C15ull) >> 33);
        out.at.push_back({(int64_t) i, r.n, r.nx, rows});
        i += (size_t) r.n;
    }
    if (std::find(ids.begin() + (std::ptrdiff_t) i, ids.end(), pad) != ids.end())
        return "prompt has more pictures than embeddings file";
    if (!ids.empty() && ids.back() < 0) return "prompt cannot end in a picture";
    return {};
}

}  // namespace

int main(int argc, char** argv) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    if (!std::getenv("STRATA_SLOTS_WARP")) setenv("STRATA_SLOTS_WARP", "1", 0);   // strata-poly's default (main.cpp)
#endif
    try {
        if (argc < 4) throw std::runtime_error(kUsage);
        strata::poly::Options o;
        o.model = argv[1];
        o.max_context = 4096;
        o.draft = false;
        o.window = 1;
        o.cpu_share = 0.f;   // the engine's default (-1) splits by measured time: the bits would follow the timing
        std::vector<int> layers{19, 23};
        bool adapt = false;
        int repeat = 1;
        bool serve = false;   // dhd-med: keep the engine resident; after each file read one line "IN\tOUT" from stdin, answer "OK" on stdout
        std::string in_path = argv[2], out_path = argv[3];
        std::string images_list;
        int32_t image_pad = 258880;
        for (int i = 4; i < argc; ++i) {
            const std::string a = argv[i];
            auto val = [&]() -> const char* {
                if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
                return argv[++i];
            };
            if (a == "--layers") {
                layers.clear();
                std::string s = val();
                for (size_t p = 0; p < s.size();) {
                    size_t q = s.find(',', p);
                    if (q == std::string::npos) q = s.size();
                    if (q > p) layers.push_back(number(a, s.substr(p, q - p).c_str(), 0));
                    p = q + 1;
                }
            } else if (a == "--max-context") o.max_context = number(a, val(), 2);
            else if (a == "--prompt-batch") o.prompt_batch = number(a, val(), 1);
            else if (a == "--vram-reserve-mib") o.vram_reserve_mib = number(a, val(), 0);
            else if (a == "--threads") o.threads = number(a, val(), 0);
            else if (a == "--no-gpu-experts") o.gpu_experts = false;
            else if (a == "--cpu-share") o.cpu_share = std::strtof(val(), nullptr);
            else if (a == "--expert-profile") o.profile = val();
            else if (a == "--kv") {
                const std::string f = val();
                if (f == "fp16") o.kv_format = strata::poly::KvFmt::kFp16;
                else if (f == "fp8") o.kv_format = strata::poly::KvFmt::kFp8;
                else throw std::runtime_error("--kv is fp16 or fp8");
            } else if (a == "--adapt") adapt = true;
            else if (a == "--repeat") repeat = number(a, val(), 1);
            else if (a == "--images-list") images_list = val();
            else if (a == "--image-pad") image_pad = number(a, val(), 0);
            else if (a == "--serve") serve = true;
            else throw std::runtime_error("unknown option " + a + "\n" + kUsage);
        }
        if (!adapt) {
            o.freeze_experts = true;
            o.expert_swaps = 0;
        }


        const auto t_load = std::chrono::steady_clock::now();
        auto e = strata::poly::Engine::open(o);
        const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load).count();
        const int d = e->n_embd(), nl = e->n_layer(), nv = e->n_vocab();
        for (int il : layers)
            if (il >= nl) throw std::runtime_error("--layers: the model has " + std::to_string(nl) + " layers");
        std::fprintf(stderr,
                     "poly_hidden_dump: loaded in %.1f s: n_embd %d, %d layers, %d prompts, eval %d tokens a call, "
                     "%lld MiB VRAM free, %d of %d experts cached (%.2f GiB)%s\n",
                     load_s, d, nl, 0, e->max_rows(), (long long) e->vram_free_mib(),
                     e->cached_experts(), e->total_experts(), e->cached_gib(), adapt ? "" : ", frozen");

        // what the tap fills for the prompt being read
        std::vector<float> h;
        std::vector<std::vector<float>> lay(layers.size());
        std::vector<int64_t> got_h, got_l(layers.size());
        int64_t cur_n = 0;
        e->tap = [&](int il, const float* rows, int n, int64_t pos) {
            if (pos < 0 || pos + n > cur_n) throw std::runtime_error("tap: rows outside the prompt");
            if (il == nl) {
                std::memcpy(h.data() + (size_t) pos * d, rows, (size_t) n * d * sizeof(float));
                got_h[0] += n;
                return;
            }
            for (size_t k = 0; k < layers.size(); ++k)
                if (layers[k] == il) {
                    std::memcpy(lay[k].data() + (size_t) pos * d, rows, (size_t) n * d * sizeof(float));
                    got_l[k] += n;
                }
        };
        got_h.assign(1, 0);

        for (;;) {
        std::vector<Prompt> prompts;
        {
            FILE* fi = std::fopen(in_path.c_str(), "rb");
            if (!fi) throw std::runtime_error("cannot read " + in_path);
            uint32_t n;
            while (rd(fi, &n, 4)) {
                Prompt p;
                p.ids.resize(n);
                if (n && !rd(fi, p.ids.data(), 4 * (size_t) n)) throw std::runtime_error("TOKENS.bin ends early");
                for (uint32_t t = 0; t < n; ++t) {
                    uint32_t L;
                    if (!rd(fi, &L, 4)) throw std::runtime_error("TOKENS.bin ends early");
                    std::string s(L, '\0');
                    if (L && !rd(fi, &s[0], L)) throw std::runtime_error("TOKENS.bin ends early");
                    p.pieces.push_back(std::move(s));
                }
                if (n < 1 || (int64_t) n > o.max_context)
                    throw std::runtime_error("a prompt of " + std::to_string(n) + " tokens (1 to --max-context)");
                prompts.push_back(std::move(p));
            }
            std::fclose(fi);
        }


        std::vector<std::string> img_files(prompts.size());
        if (!images_list.empty()) {
            FILE* fl = std::fopen(images_list.c_str(), "rb");
            if (!fl) throw std::runtime_error("cannot read " + images_list);
            char buf[4096];
            size_t idx = 0;
            while (std::fgets(buf, sizeof buf, fl)) {
                size_t len = std::strlen(buf);
                while (len > 0 && (buf[len - 1] == '\n' || buf[len - 1] == '\r')) buf[--len] = 0;
                if (idx < img_files.size()) img_files[idx++] = buf;
            }
            std::fclose(fl);
            if (idx != prompts.size())
                throw std::runtime_error("images-list lines (" + std::to_string(idx) + ") != prompts (" + std::to_string(prompts.size()) + ")");
        }
        FILE* fo = nullptr;
        double total_s = 0;
        int64_t total_tok = 0;
        for (int pass = 0; pass < repeat; ++pass) {
            const bool write = pass == repeat - 1;
            if (write) {
                fo = std::fopen(out_path.c_str(), "wb");
                if (!fo) throw std::runtime_error("cannot write " + out_path);
                const uint32_t ud = (uint32_t) d, ne = (uint32_t) layers.size();
                put(fo, &ud, 4);
                put(fo, &ne, 4);
                for (int il : layers) {
                    const int32_t x = il;
                    put(fo, &x, 4);
                }
            }
            total_s = 0;
            total_tok = 0;
            for (size_t s = 0; s < prompts.size(); ++s) {
                const Prompt& p = prompts[s];
                const int n = (int) p.ids.size();
                std::vector<int32_t> eval_ids = p.ids;
                Pictures pics;
                if (!img_files[s].empty()) {
                    if (!e->sees()) throw std::runtime_error("model has no vision support");
                    std::string err = take_pictures(img_files[s], image_pad, d, eval_ids, pics);
                    if (!err.empty()) throw std::runtime_error("prompt " + std::to_string(s) + ": " + err);
                }
                cur_n = n;
                h.assign((size_t) n * d, 0.f);
                for (auto& v : lay) v.assign((size_t) n * d, 0.f);
                got_h[0] = 0;
                std::fill(got_l.begin(), got_l.end(), 0);
                const auto t0 = std::chrono::steady_clock::now();
                e->reset();
                e->images(pics.at.empty() ? nullptr : pics.at.data(), (int) pics.at.size());
                for (int i = 0; i < n;) {
                    int m = std::min(n - i, e->max_rows());
                    for (const auto& im : pics.at) {
                        if (i < im.at && i + m > im.at) m = (int) (im.at - i);
                        else if (i == im.at && im.n > e->max_rows()) throw std::runtime_error("picture rows exceed max_rows");
                    }
                    e->eval(eval_ids.data() + i, m, i + m == n);
                    i += m;
                }
                e->end_read();
                const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                total_s += sec;
                total_tok += n;
                if (got_h[0] != n) throw std::runtime_error("tap: h got " + std::to_string(got_h[0]) + " rows of " + std::to_string(n));
                for (size_t k = 0; k < layers.size(); ++k)
                    if (got_l[k] != n)
                        throw std::runtime_error("tap: layer " + std::to_string(layers[k]) + " got " +
                                                 std::to_string(got_l[k]) + " rows of " + std::to_string(n));
                const float* lg = e->logits();
                int32_t bi = 0;
                for (int x = 1; x < nv; ++x)
                    if (lg[x] > lg[bi]) bi = x;
                if (write) {
                    const uint32_t un = (uint32_t) n;
                    put(fo, &un, 4);
                    put(fo, p.ids.data(), 4 * (size_t) n);
                    for (const std::string& pc : p.pieces) {
                        const uint32_t L = (uint32_t) pc.size();
                        put(fo, &L, 4);
                        put(fo, pc.data(), pc.size());
                    }
                    put(fo, h.data(), h.size() * sizeof(float));
                    for (const auto& v : lay) put(fo, v.data(), v.size() * sizeof(float));
                    put(fo, &bi, 4);
                }
                std::fprintf(stderr, "prompt %zu: %d tokens %.3f s argmax %d\n", s, n, sec, bi);
            }
        }
        if (fo && std::fclose(fo) != 0) throw std::runtime_error("cannot write the output");
        const strata::poly::Stats& st = e->stats();
        std::fprintf(stderr,
                     "DONE %zu prompts %lld tokens %.3f s (%.1f tok/s); experts from VRAM %lld, CPU %lld, batch "
                     "cached %lld staged %lld\n",
                     prompts.size(), (long long) total_tok, total_s, total_s > 0 ? (double) total_tok / total_s : 0.0,
                     (long long) st.gpu_experts, (long long) st.cpu_experts, (long long) st.batch_cached,
                     (long long) st.batch_staged);
        if (!serve) break;
        std::fprintf(stdout, "OK\n");
        std::fflush(stdout);
        {
            char line[16384];
            if (!std::fgets(line, sizeof line, stdin)) break;
            std::string l(line);
            while (!l.empty() && (l.back() == '\n' || l.back() == '\r')) l.pop_back();
            const size_t tab = l.find('\t');
            if (tab == std::string::npos) throw std::runtime_error("serve: expected IN<TAB>OUT");
            in_path = l.substr(0, tab);
            out_path = l.substr(tab + 1);
            images_list.clear();
        }
        }
        return 0;
    } catch (const std::exception& x) {
        std::fprintf(stderr, "poly_hidden_dump: %s\n", x.what());
        return 1;
    }
}
