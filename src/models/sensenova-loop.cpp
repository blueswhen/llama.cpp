#include "models.h"
#include "llama-kv-cache.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

static constexpr uint32_t max_sinkhorn_iterations = 20;

void llama_model_sensenova_loop::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, true);
    llama_model_qwen35::load_arch_hparams(ml);
    ml.get_key(LLM_KV_LOOP_START, loop_start);
    ml.get_key(LLM_KV_LOOP_END,   loop_end);
    ml.get_key(LLM_KV_LOOP_COUNT, loop_count);
    ml.get_key(LLM_KV_HYPER_CONNECTION_START,               mhc_start);
    ml.get_key(LLM_KV_HYPER_CONNECTION_END,                 mhc_end);
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,               hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, hparams.dsv4_hc_sinkhorn_iters);
    ml.get_key(LLM_KV_HYPER_CONNECTION_PRE_SCALE,           mhc_pre_scale);
    ml.get_key(LLM_KV_HYPER_CONNECTION_FIXED_IDENTITY,      mhc_fixed_identity);

    const uint32_t n_layer = hparams.n_layer();
    if (hparams.n_layer_nextn > 1 || loop_count == 0 || loop_start >= loop_end || loop_end > n_layer) {
        throw std::runtime_error("invalid SenseNova Loop layer range or count");
    }
    const uint64_t extra = uint64_t(loop_count - 1) * (loop_end - loop_start);
    if (extra > n_layer - loop_end) {
        throw std::runtime_error("SenseNova Loop execution plan exceeds the block count");
    }
    const uint32_t n_physical = n_layer - extra;
    if (hparams.n_layer_nextn && hparams.is_recr(n_layer)) {
        throw std::runtime_error("SenseNova Loop MTP requires a full-attention layer");
    }
    if (mhc_start >= mhc_end || mhc_end > n_physical || hparams.dsv4_hc_mult != 2 ||
            hparams.dsv4_hc_sinkhorn_iters == 0 || hparams.dsv4_hc_sinkhorn_iters > max_sinkhorn_iterations || !std::isfinite(mhc_pre_scale) || mhc_pre_scale <= 0.0f) {
        throw std::runtime_error("unsupported SenseNova mHC configuration");
    }
    if (!((mhc_end <= loop_start) ||
          (mhc_start >= loop_start && mhc_end <= loop_end) ||
          (mhc_start >= loop_end))) {
        throw std::runtime_error("SenseNova mHC range crosses a Loop boundary");
    }

    layer_tensor_sources.resize(n_layer);
    for (uint32_t il = 0; il < n_layer; ++il) {
        const uint32_t physical = physical_layer(il);
        layer_tensor_sources[il] = physical < loop_end ? physical : il;
        if (hparams.is_recr(il) != hparams.is_recr(layer_tensor_sources[il])) {
            throw std::runtime_error("SenseNova Loop visits have different attention types");
        }
    }
    type = LLM_TYPE_UNKNOWN;
}

uint32_t llama_model_sensenova_loop::graph_nodes_per_tensor() const {
    uint32_t n_mhc = mhc_end - mhc_start;
    if (mhc_start >= loop_start && mhc_end <= loop_end) {
        n_mhc *= loop_count;
    }
    // Each visit has two Sinkhorn graphs, bounded by 80 nodes each for up to 20 iterations.
    const uint32_t sinkhorn_nodes = mhc_fixed_identity ? 0 : 160u * n_mhc;
    const uint32_t layer_nodes = 128u * hparams.n_layer() + sinkhorn_nodes;
    const size_t n_weights = std::max<size_t>(1, n_tensors());
    return 64u + uint32_t((layer_nodes + n_weights - 1) / n_weights);
}

uint32_t llama_model_sensenova_loop::physical_layer(uint32_t il) const {
    const uint32_t width = loop_end - loop_start;
    const uint32_t extra = (loop_count - 1) * width;
    if (il < loop_start) {
        return il;
    }
    if (il < loop_end + extra) {
        return loop_start + (il - loop_start) % width;
    }
    return il - extra;
}

void llama_model_sensenova_loop::load_arch_tensors(llama_model_loader & ml) {
    llama_model_qwen35::load_arch_tensors(ml);
    LLAMA_LOAD_LOCALS;
    const int flags = nextn_flags(ml).trunk;
    for (int il = 0; il < n_layer; ++il) {
        const uint32_t physical = physical_layer(il);
        if (layer_tensor_sources[il] != (uint32_t) il || physical < mhc_start || physical >= mhc_end) {
            continue;
        }
        auto & layer = layers[il];
        const int64_t n_route = mhc_fixed_identity ? 4 : 8;
        layer.hc_attn_fn   = create_tensor(tn(LLM_TENSOR_HC_ATTN_FN, "weight", il), {2*n_embd, n_route}, flags);
        layer.hc_attn_base = create_tensor(tn(LLM_TENSOR_HC_ATTN_FN, "bias",   il), {n_route}, flags);
        layer.hc_ffn_fn    = create_tensor(tn(LLM_TENSOR_HC_FFN_FN,  "weight", il), {2*n_embd, n_route}, flags);
        layer.hc_ffn_base  = create_tensor(tn(LLM_TENSOR_HC_FFN_FN,  "bias",   il), {n_route}, flags);
        for (const auto * router : {layer.hc_attn_fn, layer.hc_attn_base, layer.hc_ffn_fn, layer.hc_ffn_base}) {
            if (router && router->type != GGML_TYPE_F32) {
                throw std::runtime_error("SenseNova mHC router tensors must be F32");
            }
        }
    }
}

void llama_model_sensenova_loop::post_arch_tensors(llama_model_loader &) {
    // Share the physical layer after loading KV scales, keeping any scale supplied for the logical slot.
    for (uint32_t il = 0; il < layer_tensor_sources.size(); ++il) {
        const uint32_t source = layer_tensor_sources[il];
        if (source != il) {
            auto & layer = layers[il];
            auto * k_scale = layer.k_cache_s;
            auto * v_scale = layer.v_cache_s;
            layer = layers[source];
            if (k_scale) {
                layer.k_cache_s = k_scale;
            }
            if (v_scale) {
                layer.v_cache_s = v_scale;
            }
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_sensenova_loop::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        if (!layers[hparams.n_layer()].nextn.eh_proj) {
            throw std::runtime_error("SenseNova Loop MTP weights are not loaded");
        }
        return std::make_unique<graph_mtp>(params);
    }
    if (layers.empty() || !layers.front().attn_norm) {
        throw std::runtime_error("SenseNova Loop main model weights are not loaded");
    }
    return std::make_unique<graph>(params);
}

static void build_sinkhorn(ggml_context * ctx, ggml_tensor * mix[4], uint32_t iterations) {
    // Closed form of `iterations` rounds of 2x2 Sinkhorn normalization, exact up to rounding. The cross ratio
    // r = d0 - d1 never changes; with both columns normalized the logits are y + r/2 and y - r/2, and one round maps
    // tanh(y/2) to tanh(r/4)^2 * tanh(y/2), so n rounds collapse to one step with c = tanh(r/4)^(2(n-1)).
    ggml_tensor * d0 = ggml_sub(ctx, mix[0], mix[1]);
    ggml_tensor * d1 = ggml_sub(ctx, mix[2], mix[3]);
    ggml_tensor * half = ggml_scale(ctx, ggml_sub(ctx, d0, d1), 0.5f);
    ggml_tensor * y = ggml_sub(ctx, ggml_sub(ctx, ggml_softplus(ctx, ggml_neg(ctx, d1)), ggml_softplus(ctx, ggml_neg(ctx, d0))), half);
    if (iterations > 1) {
        // l = log((1-c)/(1+c)), in a form that keeps its precision when c is near 1
        ggml_tensor * mag = ggml_neg(ctx, ggml_abs(ctx, half));
        ggml_tensor * gap = ggml_log(ctx, ggml_neg(ctx, ggml_expm1(ctx, mag)));
        ggml_tensor * u = ggml_softplus(ctx, ggml_scale_bias(ctx, ggml_sub(ctx, mag, gap), 1.0f, std::log(2.0f)));
        ggml_tensor * l = ggml_log(ctx, ggml_tanh(ctx, ggml_scale(ctx, u, float(iterations - 1))));
        y = ggml_sub(ctx, ggml_add(ctx, y, ggml_softplus(ctx, ggml_sub(ctx, l, y))), ggml_softplus(ctx, ggml_add(ctx, y, l)));
    }
    // the columns sum to one, so only the first row is returned (mix[2], mix[3] are 1 - mix[0], 1 - mix[1]; see build_merge)
    mix[0] = ggml_sigmoid(ctx, ggml_add(ctx, y, half));
    mix[1] = ggml_sigmoid(ctx, ggml_sub(ctx, y, half));
    mix[2] = mix[3] = nullptr;
}

llama_model_sensenova_loop::graph::routing llama_model_sensenova_loop::graph::build_route(
        ggml_tensor * residual, ggml_tensor * weight, ggml_tensor * bias, int il) {
    const auto & loop = static_cast<const llama_model_sensenova_loop &>(model);
    const int64_t nt = residual->ne[2];
    ggml_tensor * flat = ggml_reshape_2d(ctx0, residual, 2*n_embd, nt);
    // The reference uses a separate RMS epsilon for the mHC router.
    flat = ggml_rms_norm(ctx0, flat, 1e-6f);
    ggml_tensor * logits = build_lora_mm(weight, flat);
    if (logits->op == GGML_OP_MUL_MAT) {
        ggml_prec_set_acc(logits, GGML_PREC_F32);
    }
    logits = ggml_add(ctx0, logits, bias);
    auto row = [&](int i) {
        return ggml_view_2d(ctx0, logits, 1, nt, logits->nb[1], i*logits->nb[0]);
    };

    routing result{};
    ggml_tensor * a = ggml_view_2d(ctx0, residual, n_embd, nt, residual->nb[2], 0);
    ggml_tensor * b = ggml_view_2d(ctx0, residual, n_embd, nt, residual->nb[2], residual->nb[1]);
    result.input = ggml_add(ctx0, ggml_mul(ctx0, a, ggml_sigmoid(ctx0, row(0))), ggml_mul(ctx0, b, ggml_sigmoid(ctx0, row(1))));
    if (loop.mhc_pre_scale != 1.0f) {
        result.input = ggml_scale(ctx0, result.input, loop.mhc_pre_scale);
    }
    result.post = ggml_scale(ctx0, ggml_sigmoid(ctx0, ggml_view_2d(ctx0, logits, 2, nt, logits->nb[1], 2*sizeof(float))), 2.0f);
    if (!loop.mhc_fixed_identity) {
        ggml_tensor * mix[4];
        for (int i = 0; i < 4; ++i) {
            mix[i] = row(4 + i);
        }
        build_sinkhorn(ctx0, mix, hparams.dsv4_hc_sinkhorn_iters);
        result.mix = ggml_concat(ctx0, mix[0], mix[1], 0);
    }
    cb(result.input, "mhc_input", il);
    return result;
}

ggml_tensor * llama_model_sensenova_loop::graph::build_merge(
        ggml_tensor * residual, ggml_tensor * branch, const routing & route) {
    const int64_t nt = branch->ne[1];
    ggml_tensor * a = ggml_view_2d(ctx0, residual, n_embd, nt, residual->nb[2], 0);
    ggml_tensor * b = ggml_view_2d(ctx0, residual, n_embd, nt, residual->nb[2], residual->nb[1]);
    ggml_tensor * next_a = a;
    ggml_tensor * next_b = b;
    if (route.mix) {
        // the columns of the mix sum to one: what one stream does not get, the other does
        ggml_tensor * w0 = ggml_view_2d(ctx0, route.mix, 1, nt, route.mix->nb[1], 0);
        ggml_tensor * w1 = ggml_view_2d(ctx0, route.mix, 1, nt, route.mix->nb[1], sizeof(float));
        next_a = ggml_add(ctx0, ggml_mul(ctx0, a, w0), ggml_mul(ctx0, b, w1));
        next_b = ggml_sub(ctx0, ggml_add(ctx0, a, b), next_a);
    }
    ggml_tensor * post_a = ggml_view_2d(ctx0, route.post, 1, nt, route.post->nb[1], 0);
    ggml_tensor * post_b = ggml_view_2d(ctx0, route.post, 1, nt, route.post->nb[1], sizeof(float));
    a = ggml_add(ctx0, next_a, ggml_mul(ctx0, branch, post_a));
    b = ggml_add(ctx0, next_b, ggml_mul(ctx0, branch, post_b));
    return ggml_reshape_3d(ctx0, ggml_concat(ctx0, a, b, 0), n_embd, 2, nt);
}

// Attention over the KV cache, one K/V head at a time when the cache is quantized. For batches the CUDA backend unpacks a
// quantized cache to F16 behind the attention op's output, for all K/V heads of the op at once: 384 MiB at 96k context. With
// one op per head that space is needed for one head only. The outputs are copied out because an op's output holds the
// unpacked cache for as long as it is alive. A single token reads the quantized cache in place and is left to build_attn.
static ggml_tensor * build_attn_split(llm_graph_context & g, llm_graph_input_attn_kv * inp,
        ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, float kq_scale, int il) {
    ggml_context * ctx0 = g.ctx0;
    const auto * mctx = inp->mctx;

    ggml_tensor * k_kv = mctx->get_k(ctx0, il);
    ggml_tensor * v_kv = mctx->get_v(ctx0, il);

    const bool split = g.cparams.flash_attn && !g.cparams.training && g.n_tokens > 1 &&
        ggml_is_quantized(k_kv->type) && ggml_is_quantized(v_kv->type) && k_kv->ne[1] > 1 && k_kv->ne[3] == 1 &&
        !inp->self_attn_mask.rows && !mctx->get_k_scale(il) && !mctx->get_v_scale(il);
    if (!split) {
        return g.build_attn(inp, nullptr, nullptr, q, k, v, nullptr, nullptr, nullptr, kq_scale, il);
    }

    if (inp->self_k_rot[il]) {
        q = llama_mul_mat_hadamard(ctx0, q, inp->self_k_rot[il]);
        k = llama_mul_mat_hadamard(ctx0, k, inp->self_k_rot[il]);
    }
    if (inp->self_v_rot[il]) {
        v = llama_mul_mat_hadamard(ctx0, v, inp->self_v_rot[il]);
    }

    // same order as build_attn: k last, for the fusion of the rope with the write to the cache
    ggml_build_forward_expand(g.gf, q);
    ggml_build_forward_expand(g.gf, v);
    ggml_build_forward_expand(g.gf, k);
    ggml_build_forward_expand(g.gf, mctx->cpy_k(ctx0, k, inp->get_k_idxs(), il));
    ggml_build_forward_expand(g.gf, mctx->cpy_v(ctx0, v, inp->get_v_idxs(), il));

    const int64_t n_kv_heads = k_kv->ne[1];
    const int64_t n_gqa      = q->ne[1]/n_kv_heads;

    ggml_tensor * cur = nullptr;
    std::vector<ggml_tensor *> heads;
    for (int64_t h = 0; h < n_kv_heads; ++h) {
        ggml_tensor * q_h = ggml_view_3d(ctx0, q,    q->ne[0],    n_gqa, q->ne[2],    q->nb[1],    q->nb[2],    h*n_gqa*q->nb[1]);
        ggml_tensor * k_h = ggml_view_3d(ctx0, k_kv, k_kv->ne[0], 1,     k_kv->ne[2], k_kv->nb[1], k_kv->nb[2], h*k_kv->nb[1]);
        ggml_tensor * v_h = ggml_view_3d(ctx0, v_kv, v_kv->ne[0], 1,     v_kv->ne[2], v_kv->nb[1], v_kv->nb[2], h*v_kv->nb[1]);
        cur = g.build_attn_mha(q_h, k_h, v_h, inp->self_attn_mask.raw, nullptr, nullptr, nullptr, nullptr, nullptr, 0, kq_scale, il);
        heads.push_back(ggml_cont(ctx0, cur));
        ggml_build_forward_expand(g.gf, heads.back());
    }
    cur = heads[0];
    for (size_t h = 1; h < heads.size(); ++h) {
        cur = ggml_concat(ctx0, cur, heads[h], 0);
    }
    g.cb(cur, "kqv_out", il);

    if (inp->self_v_rot[il]) {
        cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot[il]);
    }
    return cur;
}

// The gated attention of Qwen3.5 (llama_model_qwen35::graph_base::build_layer_attn) with the attention above.
static ggml_tensor * build_gated_attn(llm_graph_context & g, const llama_layer & layer, llm_graph_input_attn_kv * inp,
        ggml_tensor * cur, ggml_tensor * inp_pos, int il) {
    ggml_context * ctx0 = g.ctx0;
    const int64_t n_embd_head = g.hparams.n_embd_head_v();
    const int64_t n_head      = g.n_head;
    const int64_t n_head_kv   = g.n_head_kv;
    const int64_t n_tokens    = g.n_tokens;
    GGML_ASSERT(n_embd_head == g.hparams.n_embd_head_k());

    auto [QGcur, Kcur, Vcur] = g.build_qkv(layer, cur,
            n_embd_head * 2, n_head,
            n_embd_head,     n_head_kv,
            n_embd_head,     n_head_kv,
            il, false);

    const size_t es = ggml_element_size(QGcur);
    ggml_tensor * Qcur = ggml_view_3d(ctx0, QGcur, n_embd_head, n_head, n_tokens, es*n_embd_head*2, es*n_embd_head*2*n_head, 0);
    ggml_tensor * gate = ggml_view_3d(ctx0, QGcur, n_embd_head, n_head, n_tokens, es*n_embd_head*2, es*n_embd_head*2*n_head, es*n_embd_head);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);
    Qcur = g.build_rope(g.build_norm(Qcur, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il), inp_pos, il);
    Kcur = g.build_rope(g.build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il), inp_pos, il);
    g.cb(Qcur, "Qcur", il);
    g.cb(Kcur, "Kcur", il);
    g.cb(Vcur, "Vcur", il);

    const float kq_scale = g.hparams.f_attention_scale == 0.0f ? 1.0f/sqrtf(float(n_embd_head)) : g.hparams.f_attention_scale;
    cur = build_attn_split(g, inp, Qcur, Kcur, Vcur, kq_scale, il);
    // the sigmoid reads the strided gate view in place: gate the attention output per head
    cur = ggml_mul(ctx0, ggml_reshape_3d(ctx0, cur, n_embd_head, n_head, n_tokens), ggml_sigmoid(ctx0, gate));
    cur = ggml_reshape_2d(ctx0, cur, n_embd_head*n_head, n_tokens);
    cur = g.build_lora_mm(layer.wo, cur);
    g.cb(cur, "attn_output", il);
    return cur;
}

// The MTP block of Qwen3.5 (llama_model_qwen35::graph_mtp) with the attention above.
llama_model_sensenova_loop::graph_mtp::graph_mtp(const llm_graph_params & params) : llm_graph_context(params) {
    const int il = hparams.n_layer();
    const auto & layer = model.layers[il];
    ggml_tensor * head_norm = layer.nextn.shared_head_norm ? layer.nextn.shared_head_norm : model.output_norm;
    ggml_tensor * head      = layer.nextn.shared_head_head ? layer.nextn.shared_head_head : model.output;
    GGML_ASSERT(hparams.n_layer_nextn == 1 && layer.nextn.eh_proj && layer.nextn.enorm && layer.nextn.hnorm && head_norm && head);
    GGML_ASSERT(!model.d2t && "SenseNova Loop MTP drafts over the full vocabulary");

    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd);
    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);
    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);
    ASSERT_EMBD_OR_TOKEN(ubatch);
    ggml_tensor * tok_embd = ubatch.token ?
        ggml_get_rows(ctx0, layer.nextn.embed_tokens ? layer.nextn.embed_tokens : model.tok_embd, inp->tokens) : inp->embd;
    cb(tok_embd, "mtp_tok_embd", il);
    inp->h = build_inp_embd_state(inp.get(), hparams.n_embd);
    ggml_tensor * h_embd = inp->h;
    res->add_input(std::move(inp));

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();
    auto * inp_attn = build_attn_inp_kv();

    ggml_tensor * h_norm = build_norm(h_embd,   layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    ggml_tensor * cur = build_lora_mm(layer.nextn.eh_proj, ggml_concat(ctx0, e_norm, h_norm, 0));
    cb(cur, "mtp_eh_proj", il);

    ggml_tensor * residual = cur;
    cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
    cur = ggml_add(ctx0, build_gated_attn(*this, layer, inp_attn, cur, inp_pos, il), residual);

    residual = cur;
    cur = build_norm(cur, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il);
    cur = build_ffn(cur,
            layer.ffn_up,   nullptr,
            layer.ffn_gate, nullptr,
            layer.ffn_down, nullptr,
            nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
    cur = ggml_add(ctx0, cur, residual);

    cur = build_norm(cur, head_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    cur = build_lora_mm(head, ggml_get_rows(ctx0, cur, inp_out_ids));
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

llama_model_sensenova_loop::graph::graph(const llm_graph_params & params) : graph_base(params) {
    const auto & loop = static_cast<const llama_model_sensenova_loop &>(model);
    auto * inp = build_inp_mem_hybrid();
    ggml_tensor * inp_pos = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();
    ggml_tensor * cur = build_inp_embd(model.tok_embd);
    ggml_tensor * streams = nullptr;

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];
        const uint32_t physical = loop.physical_layer(il);
        const bool mhc = physical >= loop.mhc_start && physical < loop.mhc_end;
        res->t_layer_inp[il] = cur;
        // Start each visit to the mHC range from the reduced output of the previous visit.
        if (mhc && physical == loop.mhc_start) {
            streams = ggml_reshape_3d(ctx0, ggml_concat(ctx0, cur, cur, 0), n_embd, 2, cur->ne[1]);
        }
        routing attn_route{};
        ggml_tensor * residual = cur;
        if (mhc) {
            attn_route = build_route(streams, layer.hc_attn_fn, layer.hc_attn_base, il);
            cur = attn_route.input;
        }
        cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        if (hparams.is_recr(il)) {
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
            cur = build_gated_attn(*this, layer, inp->get_attn(), cur, inp_pos, il);
        }
        if (il == n_layer - 1 && crop_before_nextn(inp_out_ids)) {
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
            if (mhc) {
                streams = ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, streams, 2*n_embd, streams->ne[2]), inp_out_ids);
                streams = ggml_reshape_3d(ctx0, streams, n_embd, 2, cur->ne[1]);
                attn_route.post = ggml_get_rows(ctx0, attn_route.post, inp_out_ids);
                if (attn_route.mix) {
                    attn_route.mix = ggml_get_rows(ctx0, attn_route.mix, inp_out_ids);
                }
            } else {
                residual = ggml_get_rows(ctx0, residual, inp_out_ids);
            }
        }
        if (mhc) {
            streams = build_merge(streams, cur, attn_route);
            const routing ffn_route = build_route(streams, layer.hc_ffn_fn, layer.hc_ffn_base, il);
            cur = build_norm(ffn_route.input, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il);
            cur = build_layer_ffn(cur, il);
            streams = build_cvec(build_merge(streams, cur, ffn_route), il);
            ggml_tensor * a = ggml_view_2d(ctx0, streams, n_embd, streams->ne[2], streams->nb[2], 0);
            ggml_tensor * b = ggml_view_2d(ctx0, streams, n_embd, streams->ne[2], streams->nb[2], streams->nb[1]);
            cur = ggml_scale(ctx0, ggml_add(ctx0, a, b), 0.5f);
        } else {
            residual = ggml_add(ctx0, cur, residual);
            cur = build_norm(residual, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il);
            cur = ggml_add(ctx0, build_layer_ffn(cur, il), residual);
            cur = build_cvec(cur, il);
        }
        cb(cur, "l_out", il);
    }
    build_output(cur, inp_out_ids);
}
