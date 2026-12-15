#include "models/inkling2/program/program_impl.h"

namespace infernix::models::inkling2::detail {

std::uint32_t ProgramImpl::decide_gates(std::span<const std::uint32_t> lanes) {
    if (forward_.gate_captured() != lanes.size() * gate_->layers.size()) {
        throw std::logic_error("Inkling 2: the gate probe's rows were not captured once per lane and layer");
    }
    const auto wait = Clock::now();
    CUDA_CHECK(cudaStreamSynchronize(device_.stream));
    wait_ns_ += elapsed_ns(wait);
    // A stalled MoE call left wrong expert output (finish_sample's check): no decision is read from it.
    check_moe_error();
    std::uint32_t cut = 0;
    for (std::size_t s = 0; s < lanes.size(); ++s) {
        Lane& lane           = lanes_[lanes[s]];
        const GateTurn turn  = lane.gate_pending.front();
        const double score   = gate_score(gate_row(static_cast<std::uint32_t>(s)), lane.gate_thinking);
        lane.gate_pending.erase(lane.gate_pending.begin());
        const std::size_t index = lane.gate_probed_turns++;
        // A turn's score is a function of the prompt's tokens through it, and so is the highest of the turns': the
        // table keeps that (a NaN adds nothing: a non-finite hidden state never reaches a threshold).
        if (std::isfinite(score)) {
            lane.gate_max = std::max(lane.gate_max, score);
            record_gate(gate_turn_key(turn.key, lane.gate_thinking), lane.gate_max);
        } else {
            warn_gate_score();
        }
        if (gate_->triggered(lane.gate_max, lane.gate_thinking)) {
            lane.gate         = Lane::Gate::Cut; // one turn's is enough: the conversation stays cut
            lane.gate_trigger = static_cast<std::uint32_t>(index);
            lane.gate_decided = true;
        } else if (lane.gate_pending.empty()) {
            lane.gate         = Lane::Gate::Stock;
            lane.gate_decided = true;
        }
        cut += lane.gate == Lane::Gate::Cut ? 1U : 0U;
    }
    return cut;
}

std::vector<GateTurn> ProgramImpl::gate_turns(std::span<const TokenId> tokens, std::uint32_t n, std::span<const std::uint64_t> image_keys, const std::vector<PromptImage>* images) const {
    std::vector<GateTurn> out;
    if (n == 0) { return out; }
    std::uint64_t h   = 0xcbf29ce484222325ULL;
    std::size_t image = 0;
    const auto finish_key = [&](std::uint32_t pos) {
        std::uint64_t key = h ^ (std::uint64_t{pos} * 0x9E3779B97F4A7C15ULL);
        if (images != nullptr) {
            while (image < images->size() && (*images)[image].first_token <= pos) { ++image; }
            if (image > 0) {
                key ^= image_keys[image - 1];
                key *= 0x100000001b3ULL;
            }
        }
        return key;
    };
    if (gate_ != nullptr && gate_->scope == artifact::AblateSidecar::GateScope::FinalPromptToken) {
        for (std::uint32_t i = 0; i < n; ++i) {
            h ^= static_cast<std::uint32_t>(tokens[i]);
            h *= 0x100000001b3ULL;
        }
        out.push_back({n - 1U, finish_key(n - 1U)});
        return out;
    }
    bool open = false;
    for (std::uint32_t i = 0; i < n; ++i) {
        h ^= static_cast<std::uint32_t>(tokens[i]);
        h *= 0x100000001b3ULL;
        if (tokens[i] == o_.gate_user_token) { open = true; }
        if (!open || tokens[i] != o_.gate_end_token) { continue; }
        open = false;
        out.push_back({i, finish_key(i)});
    }
    return out;
}

bool ProgramImpl::lane_thinking_before(Lane& lane, std::uint32_t pos) const noexcept {
    if (!p_.ablate || !p_.ablate->has_thinking || o_.gate_think_start_token < 0 || o_.gate_end_token < 0) {
        return false;
    }
    const std::uint32_t limit = std::min<std::uint32_t>(pos, static_cast<std::uint32_t>(lane.tokens.size()));
    std::uint32_t start       = 0;
    bool open                 = false;
    if (limit >= lane.thinking_pos) {
        start = lane.thinking_pos;
        open  = lane.thinking_open;
    }
    for (std::uint32_t i = start; i < limit; ++i) {
        if (lane.tokens[i] == o_.gate_think_start_token) {
            open = true;
        } else if (lane.tokens[i] == o_.gate_end_token) {
            open = false;
        }
    }
    lane.thinking_pos  = limit;
    lane.thinking_open = open;
    return open;
}

std::uint32_t ProgramImpl::restart_cut(std::uint32_t index) {
    namespace pc = runtime::prefix_cache;
    Lane& lane   = lanes_[index];
    settle_prefill_events(lane, true);
    const bool reuse                  = lane.prefix.reuse;
    std::vector<std::uint64_t> extras = lane.prefix.extras;
    release_prefix(index);
    release_pages(index);
    const std::span<const TokenId> prompt(lane.tokens.data(), lane.prompt_tokens);
    lane.prefix.resume.reset(); // the stock pass's source: the cut pass resumes from its own (bind_cut_source)
    lane.prefix.reuse  = reuse && prefix_ != nullptr && !prefix_failed_;
    lane.prefix.saves  = prefix_saves_;
    lane.prefix.extras = cut_extras(std::move(extras), lane.prompt_tokens);
    lane.prefix.hashes = pc::block_lookup_hashes(prompt, lane.prefix.extras);
    lane.prefix.base   = 0;
    lane.processed     = 0;
    lane.replay        = false;
    lane.gate_recompute = true;
    set_gate_byte(index, true);
    clear_unpackable(index);
    if (lane.penalties) {
        CUDA_CHECK(cudaMemsetAsync(lane_counts(index), 0, static_cast<std::size_t>(vocab_) * 4, device_.stream));
    }
    // An earlier cut turn's state (a conversation the gate cut before) serves as a resume's would; else a root start.
    if (!(lane.prefix.reuse && bind_cut_source(index))) { zero_lane_state(index); }
    if (lane.prefix.reuse) {
        plan_lane_taps(index, prompt, lane.prefix.hashes, lane.prefix.extras, lane.tap_hints, lane.images);
    }
    const std::uint32_t told = lane.counted;
    lane.gate_stock_tokens   = told - std::min(told, lane.reused_prompt); // the stock pass's positions, replays apart
    lane.counted             = std::max(lane.processed, lane.reused_prompt);
    lane.timed               = lane.processed; // the cut pass is timed from its first position
    return told > lane.counted ? told - lane.counted : 0U;
}

bool ProgramImpl::bind_cut_source(std::uint32_t index) {
    namespace pc = runtime::prefix_cache;
    Lane& lane   = lanes_[index];
    if (!prefix_ || prefix_failed_) { return false; }
    prefix_->poll();
    pc::PrefixCacheIndex& cache = prefix_->index();
    const std::span<const TokenId> prompt(lane.tokens.data(), lane.prompt_tokens);
    const pc::MatchResult match = cache.match(prompt, lane.prefix.hashes, lane.prefix.extras, lane.prompt_tokens);
    const auto spans = image_spans(lane.images);
    const pc::MatchCandidate* best = nullptr;
    for (const pc::MatchCandidate& c : match.candidates) {
        if (c.path_blocks == 0 || c.filling_blocks != 0 || c.ssd_bytes != 0 || c.ssd_only_blocks != 0 ||
            excluded(spans, c.frontier) || c.frontier >= lane.prompt_tokens) {
            continue;
        }
        if (best == nullptr || c.frontier > best->frontier) { best = &c; }
    }
    if (best == nullptr || !cache.valid(best->snapshot)) { return false; }
    QuoteImpl quote;
    quote.snapshot = best->snapshot;
    quote.frontier = best->frontier;
    quote.path.assign(match.path.begin(), match.path.begin() + best->path_blocks);
    const std::uint32_t k     = quote.frontier / pc::kBlockTokens;
    const pc::SnapshotView view = cache.snapshot(quote.snapshot);
    if (view.frontier != quote.frontier || quote.path.size() != k || view.host != pc::CopyState::Resident ||
        k == 0 || view.anchor != quote.path.back()) {
        return false;
    }
    std::uint32_t host_only = 0;
    for (const pc::NodeRef node : quote.path) {
        if (!cache.valid(node)) { return false; }
        const pc::NodeView n = cache.node(node);
        if (n.device == pc::CopyState::Filling || (n.device != pc::CopyState::Resident && n.host != pc::CopyState::Resident)) {
            return false;
        }
        host_only += n.device != pc::CopyState::Resident ? 1U : 0U;
    }
    pc::PathPin pins(cache, quote.path); // held through the room-making below
    const std::uint64_t end = std::min<std::uint64_t>(lane.prompt_tokens, std::uint64_t{quote.frontier} + o_.prefill_chunk);
    const std::uint32_t own  = pages_through(end) > k ? pages_through(end) - k : 0U;
    const std::uint32_t need = own + host_only;
    if (pool_->available_pages() < need && (!room_possible(index, need) || !make_room(need))) { return false; }
    reserve_pages(index, own);
    bind_snapshot(index, quote, k);
    (void)pins.release(); // the lane's now (released with it)
    return true;
}

void ProgramImpl::upload(const CallPlan& call, bool map) {
    std::span<const std::uint8_t> cut_mode;
    if (use_col_mode_) {
        const std::size_t cols = call.tokens.size();
        if (!call.cut_mode.empty()) {
            cut_mode  = call.cut_mode;
            call_cut_ = std::any_of(cut_mode.begin(), cut_mode.end(), [](std::uint8_t m) { return m != 0; });
        } else {
            cut_mode_scratch_.assign(cols, 0);
            call_cut_ = false;
            if (map && !(call.prompt && decode_only_)) {
                const bool track_thinking = p_.ablate && p_.ablate->has_thinking && o_.gate_think_start_token >= 0 &&
                                            o_.gate_end_token >= 0;
                std::size_t i = 0;
                while (i < cols) {
                    const std::int32_t phys = call.lane[i];
                    std::size_t run_end     = i + 1;
                    while (run_end < cols && call.lane[run_end] == phys) { ++run_end; }
                    const std::uint32_t logical =
                        phys >= 0 && static_cast<std::size_t>(phys) < lanes_.size()
                            ? static_cast<std::uint32_t>(phys)
                            : tree_source_lane_;
                    const bool lane_cut = gate_ == nullptr || lanes_[logical].gate == Lane::Gate::Cut;
                    if (lane_cut) {
                        bool thinking = track_thinking && !call.prompt
                                            ? lane_thinking_before(lanes_[logical],
                                                                   static_cast<std::uint32_t>(call.position[i]))
                                            : false;
                        for (std::size_t t = i; t < run_end; ++t) {
                            if (track_thinking && !call.prompt) {
                                if (call.tokens[t] == o_.gate_think_start_token) {
                                    thinking = true;
                                } else if (call.tokens[t] == o_.gate_end_token) {
                                    thinking = false;
                                }
                            }
                            cut_mode_scratch_[t] = (track_thinking && !call.prompt && thinking) ? 2U : 1U;
                        }
                        call_cut_ = true;
                    }
                    i = run_end;
                }
            }
            cut_mode = cut_mode_scratch_;
        }
    } else if (gate_ != nullptr) {
        // --dynamic-ablation: whether the call runs the cut instances (run_forward).
        call_cut_ = o_.causal_scoring ? score_cut_
                                      : std::any_of(call.lane.begin(), call.lane.end(), [&](std::int32_t l) {
                                            return lanes_[static_cast<std::size_t>(l)].gate == Lane::Gate::Cut;
                                        });
    }
    if (map) {
        map_call_pages(call);
        if (prefix_) { order_after_cache(call); }
    }
    slot_ = (slot_ + 1) % kStagingSlots;
    if (slot_used_[slot_]) { CUDA_CHECK(cudaEventSynchronize(slot_events_[slot_])); }
    forward_.upload(call, staging_ + slot_ * forward_.upload_words(), device_.stream, cut_mode);
    CUDA_CHECK(cudaEventRecord(slot_events_[slot_], device_.stream));
    slot_used_[slot_] = true;
}

} // namespace infernix::models::inkling2::detail
