// Pack of Pups P2b oracle harness (lane A) — riir-infer-watch plan 001.
//
// Runs ONE token through the prism fork's llama.cpp build on CPU and dumps the
// layer-0 (and layer-17) MoE-block tensors through the eval callback:
//   hc_mixed (FFN input tap, pin i), router logits/probs/topk/weights, expert
//   gate/up/swiglu/down intermediates, ffn_moe_out, shared expert + gated,
//   ffn_out. Raw f32 (i32 for topk) one file per tensor + manifest.jsonl.
//
// Build: clang++ -std=c++17 -O2 -I include -I ggml/include harness.cpp \
//        -L build/bin -llama -Wl,-rpath,build/bin -o harness
#include "llama.h"
#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static const int CAPTURE_LAYERS[] = {0, 17};
static const char * CAPTURE_BASES[] = {
    "hc_mixed", "ffn_moe_logits", "ffn_moe_probs", "ffn_moe_topk",
    "ffn_moe_weights", "ffn_moe_weights_sum_clamped", "ffn_moe_weights_norm",
    "ffn_moe_gate", "ffn_moe_up", "ffn_moe_swiglu", "ffn_moe_down",
    "ffn_moe_out", "ffn_shexp", "shared_expert_gate_sigmoid",
    "ffn_shexp_gated", "ffn_out",
};

struct Dump {
    fs::path dir;
    FILE * manifest;
};

static bool want(const char * name) {
    const size_t nlen = strlen(name);
    for (int il : CAPTURE_LAYERS) {
        char suffix[16];
        snprintf(suffix, sizeof(suffix), "-%d", il);
        const size_t slen = strlen(suffix);
        if (nlen <= slen) continue;
        if (memcmp(name + nlen - slen, suffix, slen) != 0) continue;
        char base[128];
        snprintf(base, sizeof(base), "%.*s", (int)(nlen - slen), name);
        for (const char * b : CAPTURE_BASES) {
            if (strcmp(base, b) == 0) return true;
        }
    }
    return false;
}

static inline float read_elem(const ggml_tensor * t, size_t off) {
    const uint8_t * p = reinterpret_cast<const uint8_t *>(ggml_get_data(t)) + off;
    switch (t->type) {
        case GGML_TYPE_F32: { float v; memcpy(&v, p, 4); return v; }
        case GGML_TYPE_I32: { int32_t v; memcpy(&v, p, 4); return (float) v; }
        case GGML_TYPE_F16: {
            uint16_t h; memcpy(&h, p, 2);
            const uint32_t sign = (h & 0x8000u) << 16;
            uint32_t exp = (h >> 10) & 0x1fu, man = h & 0x3ffu;
            uint32_t bits;
            if (exp == 0) bits = sign;                    // zero / subnormal (flush ok)
            else if (exp == 31) bits = sign | 0x7f800000u | (man << 13);
            else {
                int e = (int) exp - 15 + 127;
                bits = sign | ((uint32_t) e << 23) | (man << 13);
            }
            float v; memcpy(&v, &bits, 4); return v;
        }
        case GGML_TYPE_BF16: {
            uint16_t h; memcpy(&h, p, 2);
            const uint32_t bits = ((uint32_t) h) << 16;
            float v; memcpy(&v, &bits, 4); return v;
        }
        default: fprintf(stderr, "dump: unhandled type %d for %s\n", (int) t->type, ggml_get_name(t)); exit(3);
    }
}

static void dump_tensor(Dump & d, const ggml_tensor * t) {
    const char * name = ggml_get_name(t);
    const bool is_i32 = t->type == GGML_TYPE_I32;
    const char * ext = is_i32 ? "i32" : "f32";
    fs::path f = d.dir / (std::string(name) + "." + ext);

    // element count over ne[0..3]
    int64_t n = 1;
    for (int i = 0; i < 4; ++i) n *= t->ne[i];
    std::vector<char> buf;
    if (is_i32) {
        buf.resize(n * sizeof(int32_t));
        int32_t * out = reinterpret_cast<int32_t *>(buf.data());
        for (int64_t i3 = 0; i3 < t->ne[3]; ++i3)
        for (int64_t i2 = 0; i2 < t->ne[2]; ++i2)
        for (int64_t i1 = 0; i1 < t->ne[1]; ++i1)
        for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
            const int64_t k = i0 + t->ne[0]*(i1 + t->ne[1]*(i2 + t->ne[2]*i3));
            const size_t off = i3*t->nb[3] + i2*t->nb[2] + i1*t->nb[1] + i0*t->nb[0];
            int32_t v; memcpy(&v, reinterpret_cast<const uint8_t*>(ggml_get_data(t)) + off, 4);
            out[k] = v;
        }
    } else {
        buf.resize(n * sizeof(float));
        float * out = reinterpret_cast<float *>(buf.data());
        for (int64_t i3 = 0; i3 < t->ne[3]; ++i3)
        for (int64_t i2 = 0; i2 < t->ne[2]; ++i2)
        for (int64_t i1 = 0; i1 < t->ne[1]; ++i1)
        for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
            const int64_t k = i0 + t->ne[0]*(i1 + t->ne[1]*(i2 + t->ne[2]*i3));
            const size_t off = i3*t->nb[3] + i2*t->nb[2] + i1*t->nb[1] + i0*t->nb[0];
            out[k] = read_elem(t, off);
        }
    }
    FILE * fp = fopen(f.c_str(), "wb");
    if (!fp) { fprintf(stderr, "dump: cannot open %s\n", f.c_str()); exit(3); }
    fwrite(buf.data(), 1, buf.size(), fp);
    fclose(fp);
    // manifest line: name,type,ne0,ne1,ne2,ne3,file
    fprintf(d.manifest, "%s,%s,%lld,%lld,%lld,%lld,%s\n", name, ext,
            (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2],
            (long long)t->ne[3], fs::path(f).filename().c_str());
    fflush(d.manifest);
    fprintf(stderr, "[dump] %s  ne=[%lld,%lld,%lld,%lld] %s\n", name,
            (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2],
            (long long)t->ne[3], ext);
}

// ggml_backend_sched_eval_callback: ask=true during graph build (want this
// tensor observed), ask=false when data is ready (dump it).
static bool cb_eval(struct ggml_tensor * t, bool ask, void * user_data) {
    Dump & d = *reinterpret_cast<Dump *>(user_data);
    const char * name = ggml_get_name(t);
    if (name == nullptr || name[0] == '\0') return false;
    if (ask) return want(name);
    if (want(name)) dump_tensor(d, t);
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <model.gguf> <dump-dir> [prompt]\n", argv[0]);
        return 2;
    }
    const char * model_path = argv[1];
    Dump dump{fs::path(argv[2]), nullptr};
    const char * prompt = argc > 3 ? argv[3] : "Hello";

    std::error_code ec;
    fs::create_directories(dump.dir, ec);
    dump.manifest = fopen((dump.dir / "manifest.jsonl").c_str(), "w");
    if (!dump.manifest) { fprintf(stderr, "cannot open manifest\n"); return 2; }

    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;          // CPU-only oracle (Metal does not carry PTQ1_S)
    mp.check_tensors = false;

    llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_batch = 2048;
    cp.n_ubatch = 2048;
    cp.cb_eval = cb_eval;
    cp.cb_eval_user_data = &dump;
    cp.no_perf = true;

    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "context init failed\n"); return 1; }
    llama_set_n_threads(ctx, 12, 12);

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const bool add_bos = llama_vocab_get_add_bos(vocab);
    llama_token tokens[8];
    const int n_tok = llama_tokenize(vocab, prompt, strlen(prompt), tokens, 8,
                                     add_bos, true);
    if (n_tok < 1) { fprintf(stderr, "tokenize failed\n"); return 1; }
    const llama_token id = tokens[0];   // first token only (1-token cell), pos 0
    fprintf(stderr, "[cell] token id = %d (add_bos=%d, n_tok=%d)\n",
            (int)id, (int)add_bos, n_tok);

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    if (llama_batch_ext_add_token(batch, 0, id) < 0) {
        fprintf(stderr, "batch add failed\n"); return 1;
    }
    llama_pos pos0 = 0;
    if (!llama_batch_ext_set_pos(batch, 0, &pos0)) {
        fprintf(stderr, "set_pos failed\n"); return 1;
    }
    llama_batch_ext_set_output_logits(batch, 0, true);

    const int64_t t0 = llama_time_us();
    const int32_t rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    const int64_t t1 = llama_time_us();
    fprintf(stderr, "[cell] llama_process rc=%d  %.3f s\n", (int)rc, (t1-t0)/1e6);

    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    fclose(dump.manifest);
    return rc == 0 ? 0 : 1;
}
