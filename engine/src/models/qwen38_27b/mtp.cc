// MTP speculative decoding (QJET_MTP=D, D drafted tokens a step): the checkpoint's one "nextn" layer as the drafter,
// the math of llama.cpp's qwen35 MTP graph. Its input for position p is eh_proj(norm(embedding of token p) |
// norm(final hidden state of p - 1)); it is an ordinary attention layer plus MLP with its own KV, kept as one more
// layer of the paged KV (so checkpoints and parked sequences carry it); its output predicts token p + 1 through the
// target's lm_head and is the hidden input of the next drafted position.
//
// The drafts are verified by the 27B's machinery (GDN replay of the accepted rows) and accepted by the position-keyed
// sampler (spec_chain_accept), so the tokens do not depend on what was drafted. The step is driven from the host,
// without CUDA graphs. One sequence per step.
#include <algorithm>
#include <cstring>

#include "common.h"
#include "model.h"

namespace q27 {
using namespace dims;

// One pass of the MTP layer over T rows: tokens ids_[0..T), the previous positions' hidden states mtp_h_ rows
// [0, T), positions p0 ... kv_only: writes its KV and stops. Else leaves its output before the last norm in x_.
void Model::mtp_pass(int T, int p0, bool kv_only) {
  const int extra = kLayers;
  mark("mtp input");
  embed_gather(w_.embed, ids_, T, kHidden, x_, s_, mm_, kVocab);
  float* en = big1_;
  float* hn = big1_ + size_t(T) * kHidden;
  float* both = big2_;
  rmsnorm_quant<M27>(x_, w_.mtp_enorm, T, kEps, en, qg(), s_);
  rmsnorm_quant<M27>(mtp_h_, w_.mtp_hnorm, T, kEps, hn, qg(), s_);
  const size_t row = size_t(kHidden) * sizeof(float);
  Q27_CUDA(cudaMemcpy2DAsync(both, 2 * row, en, row, row, T, cudaMemcpyDeviceToDevice, s_));
  Q27_CUDA(cudaMemcpy2DAsync(both + kHidden, 2 * row, hn, row, row, T, cudaMemcpyDeviceToDevice, s_));
  quant_in(w_.mtp_proj, both, T, 2 * kHidden);
  gemm_q("mtp proj", w_.mtp_proj, T, x_, false);
  // The layer's attention at its own positions.
  Q27_CUDA(cudaMemcpyAsync(mtp_posd_, &p0, 4, cudaMemcpyHostToDevice, s_));
  int32_t* const pos_dev = pos_dev_;
  const int pos = pos_;
  pos_dev_ = mtp_posd_, pos_ = p0, mtp_kv_only_ = kv_only;
  attn(extra, T);
  pos_dev_ = pos_dev, pos_ = pos, mtp_kv_only_ = false;
  if (!kv_only) mlp(extra, T);
}

// The MTP KV of a prompt chunk (positions pos_ .. pos_ + T - 1, ids_ and x_ as chunk left them). x_'s last row stays.
void Model::mtp_fill(int T) {
  const size_t row = size_t(kHidden) * sizeof(float);
  float* last = x_ + size_t(T - 1) * kHidden;
  Q27_CUDA(cudaMemcpyAsync(mtp_save_, last, row, cudaMemcpyDeviceToDevice, s_));
  // Rows 1 .. T: this chunk's final hidden states; row 0: that of the position before it.
  rmsnorm_quant<M27>(x_, w_.final_norm, T, kEps, mtp_h_ + kHidden, qg(), s_);
  Q27_CUDA(cudaMemcpyAsync(mtp_h_, mtp_hlast_, row, cudaMemcpyDeviceToDevice, s_));
  Q27_CUDA(cudaMemcpyAsync(mtp_hlast_, mtp_h_ + size_t(T) * kHidden, row, cudaMemcpyDeviceToDevice, s_));
  mtp_pass(T, pos_, true);
  Q27_CUDA(cudaMemcpyAsync(last, mtp_save_, row, cudaMemcpyDeviceToDevice, s_));
}

// ids[0] = the anchor (the last token, not fed yet, at position pos_), ids[1 .. D] = the drafts (greedy).
void Model::mtp_draft(int32_t* ids, int D) {
  ids[0] = spec_last_;
  const size_t row = size_t(kHidden) * sizeof(float);
  const auto& lm = w_.lm_head;
  uint8_t* sf = aq_ + size_t(2 * kMaxBatchRows) * (kHidden / 2);
  for (int j = 0; j < D; j++) {
    // (the hidden input: the target's at first, then the MTP's own output)
    if (j == 0) Q27_CUDA(cudaMemcpyAsync(mtp_h_, mtp_hlast_, row, cudaMemcpyDeviceToDevice, s_));
    Q27_CUDA(cudaMemcpyAsync(ids_, &ids[j], 4, cudaMemcpyHostToDevice, s_));
    mtp_pass(1, pos_ + j, false);
    mark("mtp head");
    if (j + 1 < D) rmsnorm_quant<M27>(x_, w_.mtp_norm, 1, kEps, mtp_h_, qg(), s_);
    quant_fp4x2(x_, w_.mtp_norm, 1, kHidden, kEps, lm.in_scale, aq_, sf, s_);
    skinny_fp4_a4x2(1, kVocab, kHidden, aq_, sf, lm.w, lm.sf, lm.alpha.alpha[0], logits_, s_);
    topk_rows(logits_, 1, kVocab, 1, tv_, ti_, s_);
    Q27_CUDA(cudaMemcpyAsync(&ids[j + 1], ti_, 4, cudaMemcpyDeviceToHost, s_));
    Q27_CUDA(cudaStreamSynchronize(s_));
  }
}

// One step: draft, verify (the anchor's row and the drafts'), accept, and the MTP's KV of the accepted rows.
int Model::mtp_step(int32_t* out) {
  batch_exit();
  SpecSampling smp = spec_smp_;
  smp.pen.counts = smp.penalized() ? pen_ : nullptr;
  smp.bias = smp.biased ? bias_list() : nullptr;
  int32_t budget = 0;
  Q27_CUDA(cudaMemcpyAsync(&budget, budget_, 4, cudaMemcpyDeviceToHost, s_));
  Q27_CUDA(cudaStreamSynchronize(s_));
  int32_t ids[kSpecBlock];
  int D;
  if (smp.masked) {
    Q27_CHECK(spec_drafted_, "spec_step: a masked sequence's step is drafted first (spec_draft)");
    spec_drafted_ = false;
    D = mtp_drafted_;
    memcpy(ids, mtp_ids_, sizeof ids);
  } else {
    // (logprobs: plain steps)
    D = smp.logprobs >= 0 ? 0 : std::clamp(budget - 1, 0, mtp_);
    Q27_CHECK(pos_ + D + 1 <= max_pages_ * kPageTokens, "sequence longer than max_tokens");
    ensure_pages(pos_ + D + 1);
    mtp_draft(ids, D);
  }
  const int W = D + 1;
  Q27_CUDA(cudaMemcpyAsync(ids_ver_, ids, size_t(W) * 4, cudaMemcpyHostToDevice, s_));
  // (the GDN verify computes the rows of the tree's path to its leaf)
  const int8_t leaf = int8_t(W - 1);
  Q27_CUDA(cudaMemcpyAsync(&tree_->leaf[0], &leaf, 1, cudaMemcpyHostToDevice, s_));
  Q27_CUDA(cudaMemcpyAsync(&tree_->n, &W, 4, cudaMemcpyHostToDevice, s_));
  verify_paths_ = 1;
  verify_ = true;
  chunk(ids_ver_, W, false);
  verify_ = false;
  // The rows' final hidden states (the MTP's inputs, behind the anchor's own: row 0).
  const size_t row = size_t(kHidden) * sizeof(float);
  rmsnorm_quant<M27>(x_, w_.final_norm, W, kEps, mtp_h_ + kHidden, qg(), s_);
  Q27_CUDA(cudaMemcpyAsync(mtp_h_, mtp_hlast_, row, cudaMemcpyDeviceToDevice, s_));
  logits(x_, W);
  mark("accept");
  if (smp.bias) {
    BiasLanes bl;
    bl.list[0] = smp.bias, bl.pos[0] = pos_dev_, bl.depth[0] = tree_->depth;
    bias_logits(logits_, kVocab, bl, LaneRows::one(W), s_);
  }
  if (smp.masked) {
    Q27_CUDA(cudaMemcpyAsync(mask_dev_, mask_host_, size_t(W) * kMaskWords * 4, cudaMemcpyHostToDevice, s_));
    mask_logits(logits_, kVocab, mask_dev_, kMaskWords, LaneRows::one(W), 1u, s_);
  }
  const int k = smp.temperature <= 0.f ? 1 : std::clamp(smp.top_k <= 0 ? 64 : smp.top_k, 1, 64);
  const bool lp = smp.logprobs >= 0;
  const int ld = smp.pen.counts ? 64 : std::max(k, smp.logprobs);
  topk_rows(logits_, W, kVocab, ld, tv_, ti_, s_);
  if (smp.pen.counts) {
    Q27_CUDA(cudaMemcpyAsync(block_ids_, ids, size_t(W) * 4, cudaMemcpyHostToDevice, s_));
    penalize_chain(tv_, ti_, W, smp.pen, block_ids_, s_);
  }
  uint64_t rng[2];
  Q27_CUDA(cudaMemcpyAsync(rng, rng_, sizeof rng, cudaMemcpyDeviceToHost, s_));
  Q27_CUDA(cudaStreamSynchronize(s_));
  int32_t* res = block_ids_ + 0;  // [0]: tokens, then the tokens
  spec_chain_accept(tv_, ti_, k, ld, ids_ver_ + 1, D, smp.temperature, smp.top_p, smp.min_p, rng[0], pos_ + 1, res, s_);
  int32_t got[kSpecBlock + 1];
  Q27_CUDA(cudaMemcpyAsync(got, res, size_t(W + 1) * 4, cudaMemcpyDeviceToHost, s_));
  Q27_CUDA(cudaStreamSynchronize(s_));
  int n = got[0];
  Q27_CHECK(n >= 1 && n <= W, "spec_step: bad token count");
  n = taken_tokens(got + 1, n, std::max(budget, 1), [&](int32_t t) {
    for (int32_t s : smp.stop)
      if (s >= 0 && t == s) return true;
    return false;
  });
  Q27_CUDA(cudaMemcpyAsync(ncommit_, &n, 4, cudaMemcpyHostToDevice, s_));
  if (lp) {
    LogprobLanes ln;
    ln.n[0] = smp.logprobs;
    const bool raw = smp.pen.counts != nullptr;
    spec_logprobs(LaneRows::one(W), logits_, kVocab, raw ? lpv_ : tv_, raw ? lpi_ : ti_, raw ? kMaxTopLogprobs : ld, ln,
                  tree_, cpath_, ncommit_, ids_ver_, lp_dev_, par_, s_);
  }
  const int slot = par_host_;
  if (smp.pen.counts) count_tokens(pen_, res + 1, n, 1, s_);
  // The accepted rows' MTP KV: token ids[i] behind the hidden state before it.
  Q27_CUDA(cudaMemcpyAsync(mtp_hlast_, mtp_h_ + size_t(n) * kHidden, row, cudaMemcpyDeviceToDevice, s_));
  Q27_CUDA(cudaMemcpyAsync(ids_, ids_ver_, size_t(n) * 4, cudaMemcpyDeviceToDevice, s_));
  mtp_pass(n, pos_, true);
  spec_advance(pos_dev_, ncommit_, par_, sbuf_, rng_, s_, budget_);
  Q27_CUDA(cudaStreamSynchronize(s_));
  profile_collect();
  par_host_ ^= 1;
  spec_pending_ = true;
  set_sbuf(sbuf_host_ ^ 1);
  memcpy(out, got + 1, size_t(n) * 4);
  last_lp_[0].n = 0;
  if (lp) last_lp_[0] = lp_[slot];
  last_block_ = W;
  stat_steps_++, stat_tokens_ += n;
  pos_ += n;
  seq_ids_.push_back(spec_last_);
  seq_ids_.insert(seq_ids_.end(), out, out + n - 1);
  spec_last_ = out[n - 1];
  return n;
}

}  // namespace q27
