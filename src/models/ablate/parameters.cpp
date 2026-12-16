#include "models/ablate/parameters.h"

#include <stdexcept>

namespace infernix::models {

std::vector<std::array<float, 2>> ablate_visit_alphas(const artifact::AblateSidecar& sidecar,
                                                      const std::span<const AblateVisit> visits) {
    using Lane = artifact::AblateSidecar::Lane;
    std::vector<AblateVisit> once;
    if (visits.empty()) {
        for (std::uint32_t layer = 0; layer < sidecar.n_layers; ++layer) { once.push_back({.layer = layer, .pass = 0}); }
    }
    const std::span<const AblateVisit> order = visits.empty() ? std::span<const AblateVisit>(once) : visits;
    std::vector<std::array<float, 2>> out(order.size(), {0.0F, 0.0F});
    for (std::size_t v = 0; v < order.size(); ++v) {
        const AblateVisit visit = order[v];
        if (visit.layer >= sidecar.n_layers || visit.pass >= sidecar.passes[visit.layer]) {
            throw std::logic_error("--ablate: a visit outside the sidecar's layers and passes");
        }
        for (const Lane lane : {Lane::Attn, Lane::Mlp}) {
            out[v][static_cast<std::size_t>(lane)] = sidecar.alpha_for(visit.layer, lane, visit.pass);
        }
    }
    return out;
}

std::optional<AblateParameters> prepare_ablate(const AblateSidecarBinding* binding, std::uint32_t layers,
                                               std::uint32_t hidden_size, const std::span<const AblateVisit> visits,
                                               const bool allow_extended, const bool allow_post_layer) {
    if (binding == nullptr) { return std::nullopt; }
    const artifact::AblateSidecar& sidecar = binding->sidecar;
    if (sidecar.n_layers != layers || sidecar.hidden_size != hidden_size ||
        sidecar.d_host.size() != static_cast<std::size_t>(sidecar.rows()) * sidecar.hidden_size) {
        throw std::logic_error("--ablate: the sidecar does not match the model it was bound to");
    }
    if (!allow_extended && sidecar.uses_extended_features()) {
        throw std::invalid_argument(
            "--ablate: relu clamping, post-layer residual cuts, decode-only mode, thinking-channel directions and "
            "conjunction gates are not implemented on this model");
    }
    if (!allow_post_layer && sidecar.site == artifact::AblateSidecar::CutSite::PostLayer) {
        throw std::invalid_argument(
            "--ablate: post-layer residual cuts (alpha_residual_per_layer) are currently implemented on Inkling 2 only");
    }
    const std::vector<std::array<float, 2>> alphas = ablate_visit_alphas(sidecar, visits);
    AblateParameters out;
    out.clamp          = sidecar.clamp;
    out.site           = sidecar.site;
    out.thinking_mode  = sidecar.thinking_mode;
    out.decode_only    = sidecar.decode_only;
    out.has_thinking   = sidecar.has_thinking;
    out.floor          = sidecar.floor;
    out.thinking_floor = sidecar.thinking_floor;
    out.direction      = DeviceBuffer(sidecar.d_host.size() * sizeof(float));
    out.direction.copy_from_host(sidecar.d_host.data(), out.direction.bytes);
    const auto* base        = static_cast<const float*>(out.direction.p);
    const auto cut_mode     = sidecar.clamp == artifact::AblateSidecar::ClampMode::Relu ? ops::CutMode::Relu
                                                                                        : ops::CutMode::TwoSided;
    const bool think_both   = sidecar.thinking_mode == artifact::AblateSidecar::ThinkingMode::Both;
    const float* t_base     = nullptr;
    if (sidecar.has_thinking) {
        if (sidecar.d_thinking_host.size() != static_cast<std::size_t>(sidecar.thinking_rows()) * sidecar.hidden_size) {
            throw std::logic_error("--ablate: the thinking direction does not match the model it was bound to");
        }
        out.thinking_direction = DeviceBuffer(sidecar.d_thinking_host.size() * sizeof(float));
        out.thinking_direction.copy_from_host(sidecar.d_thinking_host.data(), out.thinking_direction.bytes);
        t_base = static_cast<const float*>(out.thinking_direction.p);
        out.thinking_cuts.resize(alphas.size());
    }
    out.cuts.resize(alphas.size());
    for (std::size_t v = 0; v < alphas.size(); ++v) {
        const std::uint32_t layer = visits.empty() ? static_cast<std::uint32_t>(v) : visits[v].layer;
        const std::uint32_t pass  = visits.empty() ? 0U : visits[v].pass;
        float t_alpha             = 0.0F;
        const float* t_dir        = nullptr;
        if (sidecar.has_thinking) {
            t_alpha = sidecar.alpha_thinking_for(layer, pass);
            if (t_alpha != 0.0F) {
                t_dir                = t_base + sidecar.d_thinking_row_offset(layer);
                out.thinking_cuts[v] = ops::DirectionCut{.direction = t_dir,
                                                         .alpha     = t_alpha,
                                                         .floor     = sidecar.thinking_floor,
                                                         .mode      = cut_mode};
            }
        }
        for (const AblateParameters::Lane lane : {AblateParameters::Lane::Attn, AblateParameters::Lane::Mlp}) {
            const float alpha    = alphas[v][static_cast<std::size_t>(lane)];
            const bool bind_think = t_dir != nullptr &&
                                    (lane == AblateParameters::Lane::Mlp ||
                                     (sidecar.site == artifact::AblateSidecar::CutSite::LaneWrite && alpha != 0.0F));
            if (alpha != 0.0F || bind_think) {
                ops::DirectionCut entry;
                entry.mode = cut_mode;
                if (alpha != 0.0F) {
                    entry.direction = base + sidecar.d_row_offset(layer);
                    entry.alpha     = alpha;
                    entry.floor     = sidecar.floor;
                }
                if (bind_think) {
                    entry.thinking_direction = t_dir;
                    entry.thinking_alpha     = t_alpha;
                    entry.thinking_floor     = sidecar.thinking_floor;
                    entry.thinking_both      = think_both;
                }
                out.cuts[v][static_cast<std::size_t>(lane)] = entry;
            }
        }
    }
    return out;
}

} // namespace infernix::models
