#pragma once

#include "core/tensor.h"
#include "infernix/ops/offloaded_sparse_moe.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops {

enum class CutMode : std::uint8_t { TwoSided = 0, Relu = 1 };

// One lane's cut (--ablate, docs/ablate.md): a unit direction and its strength at one layer, with optional one-sided
// ReLU clamping and a second thinking-channel direction (selected when a lane's mode byte is 2). Inactive (no active
// answer or thinking direction) means no cut: the calls below are then the plain inject's.
struct DirectionCut {
    const float* direction = nullptr; // FP32 [H] on the device, unit length
    float alpha            = 0.0F;
    float floor            = 0.0F; // ReLU threshold when mode == CutMode::Relu
    CutMode mode           = CutMode::TwoSided;

    // Optional thinking-channel clamp active when a column's lane mode byte is 2:
    // - thinking_both == false: replaces `direction` with `thinking_direction`
    // - thinking_both == true: applies `direction` then `thinking_direction` sequentially as two independent clamps
    const float* thinking_direction = nullptr; // FP32 [H] on the device, unit length
    float thinking_alpha            = 0.0F;
    float thinking_floor            = 0.0F;
    bool thinking_both              = false;

    // --dynamic-ablation / thinking-phase lane switch (null: every column runs mode 1). With it, column t belongs to
    // sequence t / width of the call, whose state slot is slots[t / width] (I32, device), and reads lane_on[slot]
    // (U8, one byte a lane, device): 0 = stock (plain inject's bits), 1 = answer cut (`direction`), 2 = thinking cut.
    // Both are read after the kernel's programmatic wait, so a CUDA Graph replays them as the stream last wrote them.
    const std::uint8_t* lane_on = nullptr;
    const std::int32_t* slots   = nullptr;
    std::int32_t width          = 1;

    [[nodiscard]] bool answer_active() const noexcept { return direction != nullptr && alpha != 0.0F; }
    [[nodiscard]] bool thinking_active() const noexcept {
        return thinking_direction != nullptr && thinking_alpha != 0.0F;
    }
    [[nodiscard]] bool active() const noexcept { return answer_active() || thinking_active(); }
};

/**
 * Op: direction cut and inject (directional ablation of a residual write; docs/ablate.md)
 *
 * Math / indexing:
 *   For each column t, with y = the lane's output column y[:, t] and c[t] = sum_h dir[h] * y[h, t]:
 *     residual[s*H + h, t] = bf16(residual[s*H + h, t] + inject[s, t] * (y[h, t] - alpha * c[t] * dir[h]))
 *   hyper_connection_cut_inject takes y as given. moe_combine_cut_inject first forms y as moe_combine_inject does:
 *     y[h, t] = bf16(sum_k weights[k, t] * outputs[h, t*K + k] + shared_gate[t] * shared[h, t]), k in rank order.
 *
 * Logical shapes:
 *   y BF16 [H, T]; dir FP32 [H]; inject FP32 [S, T]; residual BF16 [S*H, T]. outputs BF16 [H, T*K], routing.weights
 *   FP32 [K, T], routing.shared_gate FP32 [T], shared BF16 [H, T]. T >= 1.
 *
 * Supported domain:
 *   H a multiple of 8, at most 4096; S in [1, 4]; K in [1, 16]; alpha finite in (0, 4]; no column mask. An inactive
 *   cut runs hyper_connection_inject / moe_combine_inject unchanged. With a lane switch (DirectionCut::lane_on):
 *   width >= 1 and slots holding a valid lane index for every sequence t / width of the call; a column whose lane's
 *   byte is 0 is injected uncut: residual = bf16(residual + inject * y), the plain inject's arithmetic and bits (the
 *   combine's y formed as moe_combine_inject's), and a column whose byte is non-zero gets the cut above.
 *
 * Numeric:
 *   c and the cut value are FP32; the cut value is not rounded before the inject, so each residual element keeps the
 *   inject's one BF16 rounding (round to nearest even). The combine's y is BF16-rounded, as moe_combine_inject's is.
 *   A column's bits depend only on that column (not on T or the column's position), and repeat call for call.
 *
 * Effects:
 *   residual is updated in place; y, outputs, shared, inject and dir are only read. residual must not overlap them.
 *
 * Workspace: none.
 *
 * Execution:
 *   A programmatic dependent of the preceding kernel while a CUDA Graph captures (as the plain inject); otherwise
 *   stream-ordered.
 */
void hyper_connection_cut_inject(const Tensor& y, const DirectionCut& cut, const Tensor& inject, Tensor& residual,
                                 cudaStream_t stream);

void moe_combine_cut_inject(const Tensor& outputs, const MoeRouting& routing, const Tensor& shared,
                            const DirectionCut& cut, const Tensor& inject, Tensor& residual, cudaStream_t stream);

/**
 * Op: residual delta cut (the single-stream residual of Qwen3.5 and Qwen3.5-MoE; docs/ablate.md)
 *
 * The lane has already written its output into x by its own kernels; `before` is x as it was before that write. The
 * cut removes the direction's component of what the write added.
 *
 * Math / indexing:
 *   For each column t, with delta[h, t] = x[h, t] - before[h, t] and c[t] = sum_h dir[h] * delta[h, t]:
 *     x[h, t] = bf16(x[h, t] - alpha * c[t] * dir[h])
 *
 * Logical shapes: before and x BF16 [H, T]; dir FP32 [H]. T >= 1.
 *
 * Supported domain: H a multiple of 8, at most 8192; alpha finite in (0, 4]. An inactive cut leaves x unchanged.
 *   With a lane switch (DirectionCut::lane_on): width >= 1 and slots holding a valid lane index for every sequence
 *   t / width of the call; a column whose lane's byte is 0 is left as the lane's write left it (the uncut bits), a
 *   column whose byte is non-zero gets the cut. The bytes and slots are read when the kernel runs.
 *
 * Numeric:
 *   delta, c and the cut value are FP32 (delta exact unless the two BF16 values are 2^16 apart in magnitude; c in a
 *   fixed order per column); x is rounded
 *   to BF16 once more (round to nearest even), so a cut too small to move a residual element keeps its bits. Against
 *   the ideal x0 + y - alpha (dir . y) dir of a lane output y written as bf16(x0 + y) with rounding error r, the
 *   result is x0 + y + (r - alpha (dir . r) dir) plus that last rounding: the lane write's own error, its component
 *   along dir scaled by 1 - alpha. A column's bits depend only on that column.
 *
 * Effects: x is updated in place; before and dir are only read; x must not overlap them.
 *
 * Workspace: none. Execution: stream-ordered; graph-capturable.
 */
void residual_delta_cut(const Tensor& before, const DirectionCut& cut, Tensor& x, cudaStream_t stream);

} // namespace infernix::ops
