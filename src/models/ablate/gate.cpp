#include "models/ablate/gate.h"

#include "core/content_hash.h"
#include "runtime/prefix_cache/block_hash.h"

#include <cmath>
#include <cstring>
#include <iterator>
#include <limits>

namespace infernix::models::ablate {

double gate_score(const Gate& gate, const std::uint16_t* rows, std::uint32_t hidden, bool thinking) noexcept {
    if (gate.rule == artifact::AblateSidecar::GateRule::Conjunction) {
        const auto& thresholds = gate.layer_thresholds(thinking);
        double min_margin      = std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i < gate.layers.size(); ++i) {
            const float* d         = gate.direction.data() + i * hidden;
            const std::uint16_t* x = rows + i * hidden;
            double dot             = 0.0;
            for (std::uint32_t h = 0; h < hidden; ++h) {
                const std::uint32_t bits = std::uint32_t{x[h]} << 16U;
                float v                  = 0.0F;
                std::memcpy(&v, &bits, sizeof(v));
                dot += static_cast<double>(d[h]) * static_cast<double>(v);
            }
            if (!std::isfinite(dot)) { return std::numeric_limits<double>::quiet_NaN(); }
            const double margin = dot - thresholds[i];
            if (margin < min_margin) { min_margin = margin; }
        }
        return min_margin;
    }
    double score = 0.0;
    for (std::size_t i = 0; i < gate.layers.size(); ++i) {
        const float* d         = gate.direction.data() + i * hidden;
        const std::uint16_t* x = rows + i * hidden;
        double dot             = 0.0;
        for (std::uint32_t h = 0; h < hidden; ++h) {
            const std::uint32_t bits = std::uint32_t{x[h]} << 16U;
            float v                  = 0.0F;
            std::memcpy(&v, &bits, sizeof(v));
            dot += static_cast<double>(d[h]) * static_cast<double>(v);
        }
        score += gate.weights[i] * dot;
    }
    return score;
}

std::uint64_t cut_extra(std::uint64_t extra) noexcept {
    std::uint64_t z = extra ^ 0x6375742d67617465ULL; // "cut-gate"
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
}

std::vector<std::uint64_t> cut_extras(std::vector<std::uint64_t> extras, std::size_t tokens) {
    extras.resize(tokens / runtime::prefix_cache::kBlockTokens, 0U);
    for (std::uint64_t& e : extras) { e = cut_extra(e); }
    return extras;
}

std::optional<double> GateTable::find(std::uint64_t key) {
    const auto it = map_.find(key);
    if (it == map_.end()) { return std::nullopt; }
    order_.splice(order_.end(), order_, it->second.order);
    return it->second.score;
}

void GateTable::put(std::uint64_t key, double score) {
    const auto [it, added] = map_.try_emplace(key, Entry{score, order_.end()});
    if (!added) {
        it->second.score = score; // the same prompt through the same turn: the same value
        order_.splice(order_.end(), order_, it->second.order);
        return;
    }
    order_.push_back(key);
    it->second.order = std::prev(order_.end());
    if (order_.size() > kEntries) {
        map_.erase(order_.front());
        order_.pop_front();
    }
}

std::uint64_t gate_digest(const Gate& gate) {
    std::vector<std::byte> bytes;
    const auto append = [&bytes](const void* data, std::size_t size) {
        const auto* first = static_cast<const std::byte*>(data);
        bytes.insert(bytes.end(), first, first + size);
    };
    append(gate.layers.data(), gate.layers.size() * sizeof(gate.layers[0]));
    append(gate.weights.data(), gate.weights.size() * sizeof(gate.weights[0]));
    append(gate.direction.data(), gate.direction.size() * sizeof(gate.direction[0]));
    // Keep the exact digest of existing WeightedSum + UserTurns gates; mix rule/scope/layer_thresholds otherwise.
    if (gate.rule != artifact::AblateSidecar::GateRule::WeightedSum ||
        gate.scope != artifact::AblateSidecar::GateScope::UserTurns) {
        const std::uint8_t meta[2] = {static_cast<std::uint8_t>(gate.rule), static_cast<std::uint8_t>(gate.scope)};
        append(meta, sizeof(meta));
        append(gate.layer_thresholds_off.data(), gate.layer_thresholds_off.size() * sizeof(double));
        append(gate.layer_thresholds_on.data(), gate.layer_thresholds_on.size() * sizeof(double));
    }
    return content_hash(bytes.data(), bytes.size());
}

std::vector<std::byte> save_gate_scores(const Gate& gate, const GateTable& table) {
    std::vector<std::byte> out;
    const auto append = [&out](const auto& value) {
        const auto* bytes = reinterpret_cast<const std::byte*>(&value);
        out.insert(out.end(), bytes, bytes + sizeof(value));
    };
    append(gate_digest(gate));
    append(static_cast<std::uint64_t>(table.size()));
    table.for_each([&](std::uint64_t key, double score) {
        append(key);
        append(score);
    });
    return out;
}

std::size_t load_gate_scores(const Gate& gate, std::span<const std::byte> bytes, GateTable& table) noexcept {
    constexpr std::size_t kHead  = 2 * sizeof(std::uint64_t);
    constexpr std::size_t kEntry = 2 * sizeof(std::uint64_t);
    if (bytes.size() < kHead || (bytes.size() - kHead) % kEntry != 0) { return 0; }
    std::uint64_t digest = 0, count = 0;
    std::memcpy(&digest, bytes.data(), sizeof(digest));
    std::memcpy(&count, bytes.data() + sizeof(digest), sizeof(count));
    std::size_t taken = 0;
    try {
        if (digest != gate_digest(gate) || count != (bytes.size() - kHead) / kEntry || count > GateTable::kEntries) {
            return 0;
        }
        for (std::uint64_t i = 0; i < count; ++i) {
            std::uint64_t key = 0;
            double score      = 0.0;
            std::memcpy(&key, bytes.data() + kHead + i * kEntry, sizeof(key));
            std::memcpy(&score, bytes.data() + kHead + i * kEntry + sizeof(key), sizeof(score));
            if (std::isfinite(score)) {
                table.put(key, score);
                ++taken;
            }
        }
    } catch (...) {} // no memory for a table entry: the turns are probed again
    return taken;
}

} // namespace infernix::models::ablate
