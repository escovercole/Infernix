#pragma once

// Ablation sidecar (`--ablate`, docs/ablate.md): one write direction d plus a per-layer, per-lane alpha table, read
// from one safetensors file. A model that takes it cuts, at each hooked lane of layer L and per token column:
//     y -= alpha * dot(d, y_col) * d
// Two lanes are cut independently: `attn` is the attention (mixer) output before it is added to the residual, `mlp`
// the MLP output before it is added.
//
// This is the format reader and its validation, host only. A model binds a sidecar to its own geometry and owns the
// device copy (models/ablate/binding.h and parameters.h).
//
// FORMAT "ablate-direction-v3": a safetensors file whose __metadata__ holds exactly "format" (this name) and "config"
// (one JSON object, as text: safetensors metadata values are strings), and whose tensors are "direction" (F32,
// [1, H] for a shared unit direction or [n_layers, H] for a per-layer stack) and, with a gate, "gate". The config holds
// alpha_attn_per_layer / alpha_mlp_per_layer (or alpha_per_layer for both lanes), a REQUIRED "generation" block saying
// where the direction came from (the engine logs it, so a running server names the cut it applies), an optional
// "artifact_id" naming the artifact it was fitted on, and an optional "gate_fit" (the fitter's record of the gate's
// calibration, not read). Every other key or tensor is refused, so a misspelt table cannot load as an uncut lane.
//
// A table's value for a layer is one alpha, the cut on every pass of that layer; on a layer the model runs more than
// once (Inkling 2's looped core) it may instead be a list of one alpha per pass, in pass order. A list on a layer the
// model runs once, or of another length, is refused.
//
// An optional "gate" object (--dynamic-ablation on, docs/ablate.md): {"layers": [L...], "weights": [w...],
// "thresholds": {"off": tau_off, "on": tau_on}, "calibration": how the thresholds were chosen}, with its rows in the
// "gate" tensor (F32 [layers, H], each row unit length). A request is cut when sum_i w_i dot(row_i, layer L_i's output at the
// end of one of its user messages, on the layer's last visit) reaches the threshold of its form (and every later
// request of the conversation is cut too); the rows are the gate's own (the cut's direction may be one shared vector),
// used as stored.
//
// The alpha table is concrete on purpose. Parameterizations (bands, tapers, heretic-style shapes) belong in the
// fitter, which expands them into this table before it writes a sidecar; the engine stays a plain, deterministic
// applier.

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace infernix::artifact {

class AblateSidecar {
public:
    // Which residual-write lane of a layer a cut applies to.
    enum class Lane : std::uint8_t { Attn = 0, Mlp = 1, kLanes = 2 };
    // Two-sided projection removal (y -= alpha (d.y) d) or one-sided ReLU clamping
    // (if d.y > floor: y -= alpha (d.y - floor) d).
    enum class ClampMode : std::uint8_t { TwoSided = 0, Relu = 1 };
    // Where the cut acts: on the pre-add lane writes (attn/mlp) or on the post-layer residual h = bf16(cand + m).
    enum class CutSite : std::uint8_t { LaneWrite = 0, PostLayer = 1 };
    // How the thinking-channel direction (u_cot) combines with u_ans inside <|content_thinking|>:
    // Replace uses u_cot alone; Both applies u_ans and u_cot as two independent sequential clamps.
    enum class ThinkingMode : std::uint8_t { Replace = 0, Both = 1 };
    // How the refusal gate decides: weighted sum across layers vs per-layer conjunction (min_i(dot_i - t_i) > 0).
    enum class GateRule : std::uint8_t { WeightedSum = 0, Conjunction = 1 };
    // Which prompt positions the gate probes: every user turn end, or strictly the final prompt token.
    enum class GateScope : std::uint8_t { UserTurns = 0, FinalPromptToken = 1 };

    std::uint32_t hidden_size = 0;
    std::uint32_t n_layers    = 0;
    bool per_layer_direction  = false;
    ClampMode clamp           = ClampMode::TwoSided;
    CutSite site              = CutSite::LaneWrite;
    bool decode_only          = false; // prefill runs stock; clamping applies to decode/continuation tokens only
    float floor               = 0.0F;  // ReLU floor for answer/default direction
    bool has_thinking         = false; // optional thinking-channel direction (u_cot) for two-phase split-span clamp
    bool per_layer_thinking_direction = false;
    ThinkingMode thinking_mode = ThinkingMode::Replace;
    float thinking_floor      = 0.0F;  // ReLU floor for thinking direction
    std::string generation;  // provenance, flattened to one line for the startup log
    std::string artifact_id; // the artifact the direction was fitted on; empty when the sidecar names none

    std::vector<float> d_host;          // shared: [H]; per-layer stack: [n_layers * H]; every row unit length or zero
    std::vector<float> d_thinking_host; // optional thinking-channel direction (u_cot), same layout rules as d_host
    std::vector<std::uint32_t> passes;  // [layer]: how many times one forward runs the layer (1 outside a loop)
    // [lane][layer][pass]; layers absent from a table are 0 on every pass (no cut on that lane).
    // When site == CutSite::PostLayer, alpha[Lane::Mlp] holds the post-layer residual betas and alpha[Lane::Attn] is 0.
    std::array<std::vector<std::vector<float>>, 2> alpha;
    // [layer][pass] for the optional thinking-channel clamp (empty when !has_thinking).
    std::vector<std::vector<float>> alpha_thinking;

    // The refusal gate (--dynamic-ablation):
    // - WeightedSum: score = sum_i weights[i] * dot(row i, h_{layers[i]}); fires when score >= threshold(thinking).
    // - Conjunction: score = min_i (dot(row i, h_{layers[i]}) - layer_thresholds(thinking)[i]); fires when score > 0.
    struct Gate {
        GateRule rule   = GateRule::WeightedSum;
        GateScope scope = GateScope::UserTurns;
        std::vector<std::uint32_t> layers; // ascending, distinct
        std::vector<double> weights;       // one a layer, finite (WeightedSum)
        double threshold_off = 0.0, threshold_on = 0.0;
        std::vector<double> layer_thresholds_off; // one a layer, finite (Conjunction)
        std::vector<double> layer_thresholds_on;  // one a layer, finite (Conjunction)
        std::vector<float> direction; // [layers][H], each row unit length (checked), used as stored
        std::string calibration;      // the rule and the prompts the thresholds came from (the startup log names it)
        [[nodiscard]] double threshold(bool thinking) const noexcept {
            return rule == GateRule::Conjunction ? 0.0 : (thinking ? threshold_on : threshold_off);
        }
        [[nodiscard]] const std::vector<double>& layer_thresholds(bool thinking) const noexcept {
            return thinking ? layer_thresholds_on : layer_thresholds_off;
        }
        [[nodiscard]] bool triggered(double score, bool thinking) const noexcept {
            return rule == GateRule::Conjunction ? (score > 0.0) : (score >= threshold(thinking));
        }
    };
    std::optional<Gate> gate;

    // Reads and validates the sidecar file `path` against a model's geometry: its layer count, write width and, for a
    // model that runs some layers more than once, each layer's pass count (`layer_passes`, one entry per layer; empty
    // when every layer runs once). Any contract violation throws std::runtime_error.
    [[nodiscard]] static AblateSidecar load(const std::filesystem::path& path, std::uint32_t n_layers,
                                            std::uint32_t hidden_size,
                                            std::span<const std::uint32_t> layer_passes = {});

    // The alpha a lane cuts with on `pass` (0-based) of `layer`; 0 outside the tables.
    [[nodiscard]] float alpha_for(const std::uint32_t layer, const Lane lane, const std::uint32_t pass = 0) const noexcept {
        const auto& a = alpha[static_cast<std::size_t>(lane >= Lane::kLanes ? Lane::Mlp : lane)];
        if (layer >= static_cast<std::uint32_t>(a.size())) { return 0.0F; }
        const auto& per_pass = a[layer];
        return pass < static_cast<std::uint32_t>(per_pass.size()) ? per_pass[pass] : 0.0F;
    }
    [[nodiscard]] float alpha_thinking_for(const std::uint32_t layer, const std::uint32_t pass = 0) const noexcept {
        if (!has_thinking || layer >= static_cast<std::uint32_t>(alpha_thinking.size())) { return 0.0F; }
        const auto& per_pass = alpha_thinking[layer];
        return pass < static_cast<std::uint32_t>(per_pass.size()) ? per_pass[pass] : 0.0F;
    }
    // True when the lane cuts this layer on any pass.
    [[nodiscard]] bool lane_cut(std::uint32_t layer, Lane lane) const noexcept;
    // True when the thinking channel cuts this layer on any pass.
    [[nodiscard]] bool layer_thinking_cut(std::uint32_t layer) const noexcept;
    // True when either lane cuts this layer on any pass (its direction row is then read).
    [[nodiscard]] bool layer_cut(const std::uint32_t layer) const noexcept {
        return lane_cut(layer, Lane::Attn) || lane_cut(layer, Lane::Mlp);
    }
    // True when the lane cuts the layer's passes with different alphas.
    [[nodiscard]] bool per_pass(std::uint32_t layer, Lane lane) const noexcept;
    // How many layers a lane cuts on any pass (for the startup log).
    [[nodiscard]] std::uint32_t layers_cut(Lane lane) const noexcept;
    // How many layers the thinking channel cuts on any pass.
    [[nodiscard]] std::uint32_t thinking_layers_cut() const noexcept;
    // True when the sidecar uses extended v3 features (ReLU, post-layer residual cuts, decode-only, thinking-channel
    // directions, conjunction gates, or final-prompt-token gate scope; implemented on Inkling 2, Qwen4 and Qwen3.5).
    [[nodiscard]] bool uses_extended_features() const noexcept {
        return clamp != ClampMode::TwoSided || site != CutSite::LaneWrite || decode_only || has_thinking ||
               (gate && (gate->rule != GateRule::WeightedSum || gate->scope != GateScope::UserTurns));
    }
    // Direction rows: one shared vector, or one per layer.
    [[nodiscard]] std::uint32_t rows() const noexcept { return per_layer_direction ? n_layers : 1U; }
    [[nodiscard]] std::uint32_t thinking_rows() const noexcept {
        return !has_thinking ? 0U : (per_layer_thinking_direction ? n_layers : 1U);
    }
    // Row offset into the direction: one row per layer for a stack, always row 0 when shared.
    [[nodiscard]] std::size_t d_row_offset(const std::uint32_t layer) const noexcept {
        return per_layer_direction ? static_cast<std::size_t>(layer) * hidden_size : 0U;
    }
    [[nodiscard]] std::size_t d_thinking_row_offset(const std::uint32_t layer) const noexcept {
        return per_layer_thinking_direction ? static_cast<std::size_t>(layer) * hidden_size : 0U;
    }
    // The direction this layer cuts along, host side: the shared vector, or its row of the stack.
    [[nodiscard]] const float* host_d(const std::uint32_t layer = 0) const noexcept {
        return d_host.empty() ? nullptr : d_host.data() + d_row_offset(layer);
    }
    [[nodiscard]] const float* host_d_thinking(const std::uint32_t layer = 0) const noexcept {
        return d_thinking_host.empty() ? nullptr : d_thinking_host.data() + d_thinking_row_offset(layer);
    }
};

inline const char* to_string(AblateSidecar::Lane lane) {
    return lane == AblateSidecar::Lane::Attn ? "attn" : "mlp";
}

} // namespace infernix::artifact
