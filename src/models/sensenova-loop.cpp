#include "models.h"

#include "llama-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

void llama_model_sensenova_loop::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, true);
    llama_model_qwen35::load_arch_hparams(ml);
    ml.get_key(LLM_KV_LOOP_START, hparams.loop_start);
    ml.get_key(LLM_KV_LOOP_END,   hparams.loop_end);
    ml.get_key(LLM_KV_LOOP_COUNT, hparams.loop_count);
    ml.get_key(LLM_KV_HYPER_CONNECTION_START,               hparams.mhc_start);
    ml.get_key(LLM_KV_HYPER_CONNECTION_END,                 hparams.mhc_end);
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,               hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, hparams.dsv4_hc_sinkhorn_iters);
    ml.get_key(LLM_KV_HYPER_CONNECTION_PRE_SCALE,           hparams.mhc_pre_scale);
    ml.get_key(LLM_KV_HYPER_CONNECTION_FIXED_IDENTITY,      hparams.mhc_fixed_identity);

    const uint32_t n_layer = hparams.n_layer();
    if (hparams.n_layer_nextn > 1 || hparams.loop_count == 0 || hparams.loop_start >= hparams.loop_end || hparams.loop_end > n_layer) {
        throw std::runtime_error("invalid SenseNova Loop layer range or count");
    }
    const uint64_t extra = uint64_t(hparams.loop_count - 1) * (hparams.loop_end - hparams.loop_start);
    if (extra > n_layer - hparams.loop_end) {
        throw std::runtime_error("SenseNova Loop execution plan exceeds the block count");
    }
    const uint32_t n_physical = n_layer - extra;
    if (hparams.n_layer_nextn && hparams.is_recr(n_layer)) {
        throw std::runtime_error("SenseNova Loop MTP requires a full-attention layer");
    }
    if (hparams.mhc_start >= hparams.mhc_end || hparams.mhc_end > n_physical || hparams.dsv4_hc_mult != 2 ||
            hparams.dsv4_hc_sinkhorn_iters == 0 || hparams.dsv4_hc_sinkhorn_iters > 20 || !std::isfinite(hparams.mhc_pre_scale) || hparams.mhc_pre_scale <= 0.0f) {
        throw std::runtime_error("unsupported SenseNova mHC configuration");
    }
    if (!((hparams.mhc_end <= hparams.loop_start) ||
          (hparams.mhc_start >= hparams.loop_start && hparams.mhc_end <= hparams.loop_end) ||
          (hparams.mhc_start >= hparams.loop_end))) {
        throw std::runtime_error("SenseNova mHC range crosses a Loop boundary");
    }

    layer_tensor_sources.resize(n_layer);
    for (uint32_t il = 0; il < n_layer; ++il) {
        const uint32_t physical = physical_layer(il);
        layer_tensor_sources[il] = physical < hparams.loop_end ? physical : il;
        if (hparams.is_recr(il) != hparams.is_recr(layer_tensor_sources[il])) {
            throw std::runtime_error("SenseNova Loop visits have different attention types");
        }
    }
    type = LLM_TYPE_UNKNOWN;

    const char * env = std::getenv("LLAMA_SENSENOVA_LOOP_KV_REUSE");
    const bool reuse_requested = env && std::strcmp(env, "1") == 0;
    reuse_loop_kv = reuse_requested && !ml.load_mtp;
    LLAMA_LOG_INFO("%s: SenseNova Loop full-attention KV reuse = %s%s\n", __func__,
            reuse_loop_kv ? "on" : "off", reuse_requested && ml.load_mtp ? " (MTP enabled)" : "");
}

uint32_t llama_model_sensenova_loop::graph_nodes_per_tensor() const {
    uint32_t n_mhc = hparams.mhc_end - hparams.mhc_start;
    if (hparams.mhc_start >= hparams.loop_start && hparams.mhc_end <= hparams.loop_end) {
        n_mhc *= hparams.loop_count;
    }
    // Budget for every logical visit and both Sinkhorn graphs per mHC layer even when visits share weights.
    const uint32_t layer_nodes = 128u * hparams.n_layer() + 48u * hparams.dsv4_hc_sinkhorn_iters * n_mhc;
    const size_t n_weights = std::max<size_t>(1, n_tensors());
    return 64u + uint32_t((layer_nodes + n_weights - 1) / n_weights);
}

uint32_t llama_model_sensenova_loop::physical_layer(uint32_t il) const {
    const uint32_t width = hparams.loop_end - hparams.loop_start;
    const uint32_t extra = (hparams.loop_count - 1) * width;
    if (il < hparams.loop_start) {
        return il;
    }
    if (il < hparams.loop_end + extra) {
        return hparams.loop_start + (il - hparams.loop_start) % width;
    }
    return il - extra;
}

int32_t llama_model_sensenova_loop::kv_cache_layer_reuse(int32_t il) const {
    if (!reuse_loop_kv || il < 0 || uint32_t(il) >= hparams.n_layer() || hparams.is_recr(il)) {
        return -1;
    }
    const uint32_t source = layer_tensor_sources[il];
    return source == uint32_t(il) ? -1 : int32_t(source);
}

void llama_model_sensenova_loop::load_arch_tensors(llama_model_loader & ml) {
    // Per-tensor scales are loaded after the shared layer aliases.
    for (const auto & item : ml.weights_map) {
        const auto type = item.second.tensor->type;
        if (type == GGML_TYPE_F8_E4M3 || type == GGML_TYPE_NVFP4) {
            throw std::runtime_error("SenseNova Loop does not support preserved FP8 or NVFP4 weights");
        }
    }
    llama_model_qwen35::load_arch_tensors(ml);
    LLAMA_LOAD_LOCALS;
    const int flags = nextn_flags(ml).trunk;
    for (int il = 0; il < n_layer; ++il) {
        const uint32_t physical = physical_layer(il);
        if (physical < hparams.mhc_start || physical >= hparams.mhc_end) {
            continue;
        }
        if (layer_tensor_sources[il] != (uint32_t) il) {
            layers[il] = layers[layer_tensor_sources[il]];
            continue;
        }
        auto & layer = layers[il];
        const int64_t n_route = hparams.mhc_fixed_identity ? 4 : 8;
        layer.hc_attn_fn   = create_tensor(tn(LLM_TENSOR_HC_ATTN_FN, "weight", il), {2*n_embd, n_route}, flags);
        layer.hc_attn_fn_b = create_tensor(tn(LLM_TENSOR_HC_ATTN_FN, "bias",   il), {n_route}, flags);
        layer.hc_ffn_fn    = create_tensor(tn(LLM_TENSOR_HC_FFN_FN,  "weight", il), {2*n_embd, n_route}, flags);
        layer.hc_ffn_fn_b  = create_tensor(tn(LLM_TENSOR_HC_FFN_FN,  "bias",   il), {n_route}, flags);
        for (const auto * router : {layer.hc_attn_fn, layer.hc_attn_fn_b, layer.hc_ffn_fn, layer.hc_ffn_fn_b}) {
            if (router && router->type != GGML_TYPE_F32) {
                throw std::runtime_error("SenseNova mHC router tensors must be F32");
            }
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_sensenova_loop::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<llama_model_qwen35::graph_mtp>(params);
    }
    return std::make_unique<graph>(params);
}

llama_model_sensenova_loop::graph::routing llama_model_sensenova_loop::graph::build_route(
        ggml_tensor * residual, ggml_tensor * weight, ggml_tensor * bias, int il) {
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
    if (hparams.mhc_pre_scale != 1.0f) {
        result.input = ggml_scale(ctx0, result.input, hparams.mhc_pre_scale);
    }
    result.post = ggml_scale(ctx0, ggml_sigmoid(ctx0, ggml_view_2d(ctx0, logits, 2, nt, logits->nb[1], 2*sizeof(float))), 2.0f);
    if (!hparams.mhc_fixed_identity) {
        ggml_tensor * mix[4];
        for (int i = 0; i < 4; ++i) {
            mix[i] = row(4 + i);
        }
        build_sinkhorn(ctx0, mix, hparams.dsv4_hc_sinkhorn_iters);
        result.mix = ggml_concat(ctx0, ggml_concat(ctx0, mix[0], mix[1], 0), ggml_concat(ctx0, mix[2], mix[3], 0), 0);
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
        auto mix = [&](int i) { return ggml_view_2d(ctx0, route.mix, 1, nt, route.mix->nb[1], i*sizeof(float)); };
        next_a = ggml_add(ctx0, ggml_mul(ctx0, a, mix(0)), ggml_mul(ctx0, b, mix(1)));
        next_b = ggml_add(ctx0, ggml_mul(ctx0, a, mix(2)), ggml_mul(ctx0, b, mix(3)));
    }
    ggml_tensor * post_a = ggml_view_2d(ctx0, route.post, 1, nt, route.post->nb[1], 0);
    ggml_tensor * post_b = ggml_view_2d(ctx0, route.post, 1, nt, route.post->nb[1], sizeof(float));
    a = ggml_add(ctx0, next_a, ggml_mul(ctx0, branch, post_a));
    b = ggml_add(ctx0, next_b, ggml_mul(ctx0, branch, post_b));
    return ggml_reshape_3d(ctx0, ggml_concat(ctx0, a, b, 0), n_embd, 2, nt);
}

bool llama_model_sensenova_loop::graph::use_fused_mhc() const {
    if (!loras->empty() || hdmd || n_embd > INT32_MAX ||
            !std::isfinite(hparams.f_norm_rms_eps) || hparams.f_norm_rms_eps <= 0.0f) {
        return false;
    }

    const auto & loop = static_cast<const llama_model_sensenova_loop &>(model);
    ggml_backend_dev_t checked_device = nullptr;
    for (int il = 0; il < n_layer; ++il) {
        const uint32_t physical = loop.physical_layer(il);
        if (physical < hparams.mhc_start || physical >= hparams.mhc_end) {
            continue;
        }

        // The last-layer output crop uses the separate stream graph.
        if (il == n_layer - 1) {
            return false;
        }
        const auto device = model.dev_layer(il);
        const auto type = device ? ggml_backend_dev_type(device) : GGML_BACKEND_DEVICE_TYPE_CPU;
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            return false;
        }
        const auto & layer = model.layers[il];
        for (const auto * t : {layer.hc_attn_fn, layer.hc_attn_fn_b, layer.hc_ffn_fn, layer.hc_ffn_fn_b,
                              layer.attn_norm, layer.attn_post_norm}) {
            if (!t || t->type != GGML_TYPE_F32 || !t->buffer ||
                    ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer)) != device) {
                return false;
            }
        }

        if (device != checked_device) {
            const ggml_context_ptr probe(ggml_init({6*ggml_tensor_overhead(), nullptr, true}));
            auto * ctx = probe.get();
            auto * streams = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, 2, n_tokens);
            auto * route = ggml_hc_route_2(ctx, streams, layer.hc_attn_fn, layer.hc_attn_fn_b, layer.attn_norm,
                    hparams.f_norm_rms_eps, hparams.mhc_pre_scale, hparams.dsv4_hc_sinkhorn_iters);
            auto * branch = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
            auto * post = ggml_view_2d(ctx, route, 2, n_tokens, route->nb[1], n_embd*sizeof(float));
            auto * mix = hparams.mhc_fixed_identity ? nullptr : ggml_view_3d(ctx, route, 2, 2, n_tokens,
                    2*sizeof(float), route->nb[1], (n_embd + 2)*sizeof(float));
            auto * merge = ggml_dsv4_hc_post(ctx, branch, streams, post, mix);
            if (!ggml_backend_dev_supports_op(device, route) || !ggml_backend_dev_supports_op(device, merge)) {
                return false;
            }
            checked_device = device;
        }
    }
    return true;
}

ggml_tensor * llama_model_sensenova_loop::graph::build_fused_mhc(
        ggml_tensor * streams, int il, bool attn,
        llm_graph_input_mem_hybrid * memory, ggml_tensor * pos) {
    const int64_t d = streams->ne[0];
    const int64_t nt = streams->ne[2];
    const auto & layer = model.layers[il];
    auto * weight = attn ? layer.hc_attn_fn : layer.hc_ffn_fn;
    auto * bias = attn ? layer.hc_attn_fn_b : layer.hc_ffn_fn_b;
    auto * norm = attn ? layer.attn_norm : layer.attn_post_norm;
    auto * route = ggml_hc_route_2(ctx0, streams, weight, bias, norm, hparams.f_norm_rms_eps,
            hparams.mhc_pre_scale, hparams.dsv4_hc_sinkhorn_iters);
    cb(route, "mhc_route", il);
    auto * input = ggml_view_2d(ctx0, route, d, nt, route->nb[1], 0);
    auto * post = ggml_view_2d(ctx0, route, 2, nt, route->nb[1], d*sizeof(float));
    auto * mix = hparams.mhc_fixed_identity ? nullptr
        : ggml_view_3d(ctx0, route, 2, 2, nt, 2*sizeof(float), route->nb[1], (d + 2)*sizeof(float));
    auto * branch = attn
        ? (hparams.is_recr(il) ? build_layer_attn_linear(memory->get_recr(), input, il)
                              : build_layer_attn(memory->get_attn(), input, pos, il))
        : build_layer_ffn(input, il);
    auto * result = ggml_dsv4_hc_post(ctx0, branch, streams, post, mix);
    cb(result, attn ? "mhc_merge_attn" : "mhc_merge_ffn", il);
    return result;
}

llama_model_sensenova_loop::graph::graph(const llm_graph_params & params) : graph_base(params) {
    const auto & loop = static_cast<const llama_model_sensenova_loop &>(model);
    auto * inp = build_inp_mem_hybrid();
    ggml_tensor * inp_pos = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();
    ggml_tensor * cur = build_inp_embd(model.tok_embd);
    ggml_tensor * streams = nullptr;
    const bool fused_mhc = use_fused_mhc();

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];
        const uint32_t physical = loop.physical_layer(il);
        const bool mhc = physical >= hparams.mhc_start && physical < hparams.mhc_end;
        res->t_layer_inp[il] = cur;
        if (mhc && fused_mhc) {
            if (physical == hparams.mhc_start) {
                streams = ggml_reshape_3d(ctx0, cur, n_embd, 1, cur->ne[1]);
                streams = ggml_repeat_4d(ctx0, streams, n_embd, 2, cur->ne[1], 1);
            }
            streams = build_fused_mhc(streams, il, true, inp, inp_pos);
            streams = build_fused_mhc(streams, il, false, inp, inp_pos);
            streams = build_cvec(streams, il);
            ggml_tensor * a = ggml_view_2d(ctx0, streams, n_embd, streams->ne[2], streams->nb[2], 0);
            ggml_tensor * b = ggml_view_2d(ctx0, streams, n_embd, streams->ne[2], streams->nb[2], streams->nb[1]);
            cur = ggml_scale(ctx0, ggml_add(ctx0, a, b), 0.5f);
            cb(cur, "l_out", il);
            continue;
        }
        // Start each visit to the mHC range from the reduced output of the previous visit.
        if (mhc && physical == hparams.mhc_start) {
            streams = ggml_reshape_3d(ctx0, ggml_concat(ctx0, cur, cur, 0), n_embd, 2, cur->ne[1]);
        }
        routing attn_route{};
        ggml_tensor * residual = cur;
        if (mhc) {
            attn_route = build_route(streams, layer.hc_attn_fn, layer.hc_attn_fn_b, il);
            cur = attn_route.input;
        }
        cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        if (hparams.is_recr(il)) {
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
            cur = build_layer_attn(inp->get_attn(), cur, inp_pos, il);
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
            const routing ffn_route = build_route(streams, layer.hc_ffn_fn, layer.hc_ffn_fn_b, il);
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
