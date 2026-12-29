// Qwen4 single-file Basalt v2 pack adapter (one-copy dense_i8 / head_i8 / hc_fp8 / v6 NVFP4 experts).
// Registers direct slices and lazy SafeTensors views under the GGUF tensor names expected by Qwen4Model::load,
// including GgType::kNVFP4 views for routed experts so Basalt runs on v0.16.0's native NVFP4 decode/prefill/offload.
#include "safetensors.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <exception>
#include <map>
#include <mutex>
#include <sstream>
#include <thread>
#include <vector>

#include "check.h"

namespace q27 {
namespace {

constexpr int kF32 = 0, kQ8_0 = 8, kNv = 200;  // kNv == int(GgType::kNVFP4)
constexpr int64_t kExpertStride = 1769488;
constexpr int kThreads = 8;

float bf16_to_f32(uint16_t u) { return std::bit_cast<float>(uint32_t(u) << 16); }

void q8_block(const float* x, uint8_t* out) {
  float mx = 0.f;
  for (int j = 0; j < 32; ++j) mx = std::max(mx, std::fabs(x[j]));
  const float d = mx / 127.f;
  const __half scale = __float2half(d);
  std::memcpy(out, &scale, 2);
  for (int j = 0; j < 32; ++j) out[j + 2] = d ? uint8_t(int8_t(std::round(x[j] / d))) : 0;
}

template <class F>
void parallel(int64_t n, F fn) {
  const int nt = int(std::min<int64_t>(n, kThreads));
  if (nt <= 1) {
    for (int64_t i = 0; i < n; ++i) fn(i);
    return;
  }
  std::vector<std::thread> th;
  std::exception_ptr err;
  std::mutex mu;
  for (int t = 0; t < nt; ++t)
    th.emplace_back([&, t] {
      try {
        for (int64_t i = t; i < n; i += nt) fn(i);
      } catch (...) {
        std::lock_guard<std::mutex> g(mu);
        err = std::current_exception();
      }
    });
  for (auto& x : th) x.join();
  if (err) std::rethrow_exception(err);
}

struct DenseEntry {
  int64_t off = 0, n = 0, k = 0;
};

struct I8Entry {
  std::string section;
  int64_t offset = 0, scales_offset = 0, n = 0, k = 0;
};

struct HcFp8Entry {
  int64_t codes = 0, scales = 0, n = 0, k = 0;
};

void read_i8_rows(const SafeTensors& f, const I8Entry& e, int64_t r0, int64_t nr, uint8_t* dst) {
  const int64_t rb = e.k / 32 * 34;
  std::vector<float> scales(size_t(nr), 0.f);
  f.read_range(e.section, e.scales_offset + r0 * 4, nr * 4, scales.data());
  std::vector<uint8_t> codes(size_t(std::min<int64_t>(nr, 1024) * e.k));
  for (int64_t i = 0; i < nr; ++i) {
    if (i % 1024 == 0) {
      const int64_t batch = std::min<int64_t>(1024, nr - i);
      f.read_range(e.section, e.offset + (r0 + i) * e.k, batch * e.k, codes.data());
    }
    const __half scale = __float2half(scales[size_t(i)]);
    uint8_t* out = dst + i * rb;
    const uint8_t* row = codes.data() + (i % 1024) * e.k;
    for (int64_t j = 0; j < e.k; j += 32, out += 34) {
      std::memcpy(out, &scale, 2);
      std::memcpy(out + 2, row + j, 32);
    }
  }
}

void read_bf16_as_q8(const SafeTensors& f, const DenseEntry& e, int64_t r0, int64_t nr, uint8_t* dst) {
  const int64_t rb = e.k / 32 * 34;
  std::vector<uint16_t> src(size_t(nr * e.k));
  f.read_range("basalt/dense", e.off + r0 * e.k * 2, nr * e.k * 2, src.data());
  for (int64_t i = 0; i < nr; ++i) {
    uint8_t* out = dst + i * rb;
    const uint16_t* row = src.data() + i * e.k;
    for (int64_t j = 0; j < e.k; j += 32, out += 34) {
      float v[32];
      for (int c = 0; c < 32; ++c) v[c] = bf16_to_f32(row[j + c]);
      q8_block(v, out);
    }
  }
}

const float* fp8_e4m3_lut() {
  static const auto lut = [] {
    std::array<float, 256> t{};
    for (int i = 0; i < 256; ++i) {
      const int e = (i >> 3) & 15;
      t[size_t(i)] = std::ldexp(float((i & 7) + (e ? 8 : 0)), std::max(e, 1) - 10) * (i >= 128 ? -1.f : 1.f);
    }
    return t;
  }();
  return lut.data();
}

void read_hc_fp8_rows(const SafeTensors& f, const HcFp8Entry& e, int64_t r0, int64_t nr, uint8_t* dst) {
  const float* lut = fp8_e4m3_lut();
  const int64_t rb = e.k / 32 * 34;
  std::vector<uint8_t> codes(size_t(nr * e.k));
  std::vector<uint16_t> scales(size_t(nr), 0);
  f.read_range("basalt/hc_fp8", e.codes + r0 * e.k, nr * e.k, codes.data());
  f.read_range("basalt/hc_fp8", e.scales + r0 * 2, nr * 2, scales.data());
  for (int64_t i = 0; i < nr; ++i) {
    const float sc = bf16_to_f32(scales[size_t(i)]);
    uint8_t* out = dst + i * rb;
    const uint8_t* row = codes.data() + i * e.k;
    for (int64_t j = 0; j < e.k; j += 32, out += 34) {
      float v[32];
      for (int c = 0; c < 32; ++c) v[c] = lut[row[j + c]] * sc;
      q8_block(v, out);
    }
  }
}

}  // namespace

void SafeTensors::basalt_tensors() {
  auto text = [&](const std::string& name, int64_t limit) {
    const auto len = info(name).nbytes;
    Q27_CHECK(len > 0 && len <= limit, "invalid Basalt section size: " + name);
    std::string s(size_t(len), '\0');
    read(name, s.data());
    return s;
  };
  Json m = Json::parse(text("basalt/meta", 32 << 20));
  auto& kv = m.obj.at("gguf_kv");
  Q27_CHECK(kv["general.architecture"].as_str() == "qwen4exp" &&
                kv["qwen4exp.block_count"].as_int() == 40 && m.has("dense_i8") && m.has("hc_fp8") && m.has("head_i8"),
            "expected Qwen4-35B one-copy Basalt pack with dense_i8, hc_fp8 and head_i8");
  gguf_ = true;
  meta_.kind = Json::Object;
  for (auto& [k, v] : kv.obj)
    if (v.kind != Json::Array) meta_.obj[k] = std::move(v);

  std::istringstream layout(text("basalt/experts.layout", 65536));
  std::string line;
  std::getline(layout, line);
  Q27_CHECK(line.starts_with("# experts v6:") && info("basalt/experts").nbytes == 40 * 256 * kExpertStride,
            "expected Basalt v6 NVFP4 experts");
  for (int i = 0; i < 40; ++i) {
    int l, gu, d;
    int64_t offset, bytes;
    Q27_CHECK((layout >> l >> gu >> d >> offset >> bytes) && l == i && gu == 40 && d == 40 &&
                  offset == int64_t(i) * 256 * kExpertStride && bytes == kExpertStride,
              "invalid Basalt type-40 expert layout");
  }

  auto direct = [&](const std::string& name, const std::string& section, int64_t off, int64_t n, int64_t k, int type,
                    int64_t rb) {
    TensorInfo t = info(section);
    Q27_CHECK(n > 0 && k > 0 && rb > 0 && off >= 0 && off <= t.nbytes && n <= (t.nbytes - off) / rb,
              "invalid Basalt tensor: " + name);
    t.dtype = "GGML", t.ggml = type, t.shape = {n, k}, t.offset += off, t.nbytes = n * rb, t.row_bytes = rb;
    tensors_[name] = t;
  };
  for (bool ple : {false, true}) {
    const std::string name = ple ? "per_layer_token_embd.weight" : "token_embd.weight";
    const Json& t = m["tensors"][name];
    const int64_t k = ple ? 128 : 2048, n = ple ? 160003584 : 248320;
    const int type = ple ? 20 : 8;
    Q27_CHECK(t["type_id"].as_int() == type && t["shape"][0].as_int() == k && t["shape"][1].as_int() == n,
              "unsupported Basalt embedding: " + name);
    direct(name, "basalt/gguf", t["offset"].as_int(), n, k, type, k / 32 * (ple ? 18 : 34));
  }

  // Parse dense.index: direct tensors go straight to tensors_; BF16 tensors adapted/merged by views stay in maps.
  std::map<std::string, DenseEntry> dense_bf16;
  std::istringstream index(text("basalt/dense.index", 1 << 20));
  while (std::getline(index, line)) {
    if (line.empty() || line[0] == '#' || line.starts_with("token_embd.weight ")) continue;
    std::istringstream row(line);
    std::string name;
    int flags, kind;
    int64_t off, bytes, aux, auxbytes, k, n;
    Q27_CHECK((row >> name >> flags >> kind >> off >> bytes >> aux >> auxbytes >> k >> n) &&
                  (name.starts_with("blk.") || name.starts_with("output")),
              "bad Basalt dense index");
    if (!kind) continue;
    if (!n) n = 1;
    const int type = kind == 2 ? 0 : kind == 4 ? 30 : 1;
    Q27_CHECK((kind == 2 || kind == 4 || kind == 5) && k > 0 && k <= 8192 && n > 0 && n <= 248320 &&
                  bytes == n * k * (type == 0 ? 4 : 2),
              "unsupported Basalt dense tensor: " + name);
    const bool router = kind == 4 && name.find("ffn_gate_inp") != std::string::npos;
    const bool combined = kind == 4 && (name.find("_inject.") != std::string::npos ||
                                        name.find("ssm_beta.") != std::string::npos ||
                                        name.find("ssm_alpha.") != std::string::npos);
    if (router) {
      const DenseEntry e{off, n, k};
      TensorInfo ti{"GGML", {n, k}, -1, 0, n * k * 4, 0, kF32, k * 4};
      add_view(name, std::move(ti), [this, e](int64_t at, int64_t len, void* dst) {
        Q27_CHECK(at % 4 == 0 && len % 4 == 0, "basalt router view: float alignment");
        const int64_t count = len / 4;
        std::vector<uint16_t> src(static_cast<size_t>(count));
        read_range("basalt/dense", e.off + (at / 4) * 2, count * 2, src.data());
        auto* out = static_cast<float*>(dst);
        for (int64_t i = 0; i < count; ++i) out[i] = bf16_to_f32(src[size_t(i)]);
      });
    } else if (combined) {
      dense_bf16[name] = {off, n, k};
    } else {
      direct(name, "basalt/dense", off, n, k, type, bytes / n);
    }
  }

  // Combine ssm_beta + ssm_alpha -> ssm_beta_alpha (Q8_0) for each GDN layer.
  for (int i = 0; i < 40; ++i) {
    const std::string b = "blk." + std::to_string(i) + ".";
    auto ib = dense_bf16.find(b + "ssm_beta.weight");
    auto ia = dense_bf16.find(b + "ssm_alpha.weight");
    if (ib == dense_bf16.end()) continue;
    Q27_CHECK(ia != dense_bf16.end() && ib->second.k == ia->second.k && ib->second.k % 32 == 0,
              b + "ssm_beta/alpha shape mismatch");
    const DenseEntry eb = ib->second, ea = ia->second;
    const int64_t rows = eb.n + ea.n, k = eb.k, rb = k / 32 * 34;
    TensorInfo ti{"GGML", {rows, k}, -1, 0, rows * rb, 0, kQ8_0, rb};
    add_view(b + "ssm_beta_alpha.weight", std::move(ti), [this, eb, ea, rb](int64_t at, int64_t len, void* dst) {
      Q27_CHECK(at % rb == 0 && len % rb == 0, "basalt ssm_beta_alpha: whole rows");
      const int64_t r0 = at / rb, r1 = r0 + len / rb;
      auto* out = static_cast<uint8_t*>(dst);
      if (r0 < eb.n) {
        const int64_t nr = std::min(r1, eb.n) - r0;
        read_bf16_as_q8(*this, eb, r0, nr, out);
      }
      if (r1 > eb.n) {
        const int64_t a0 = std::max(r0, eb.n) - eb.n;
        const int64_t nr = r1 - std::max(r0, eb.n);
        read_bf16_as_q8(*this, ea, a0, nr, out + (std::max(r0, eb.n) - r0) * rb);
      }
    });
  }

  // Row-int8 weights (dense_i8 + head_i8) -> Q8_0 views; GDN attn_qkv + attn_gate -> attn_qkv_gate.
  std::map<std::string, I8Entry> qkv_parts;
  auto register_i8 = [&](const std::string& name, const Json& t, const std::string& section) {
    if (name.starts_with("mtp.") || name.find("indexer.") != std::string::npos) return;
    Q27_CHECK(name.starts_with("blk.") || name == "output.weight", "invalid Basalt i8 tensor");
    const int64_t n = t["out"].as_int(), k = t["in"].as_int();
    const int64_t start = t.has("offset") ? t["offset"].as_int() : 0;
    const int64_t sc_off = t["scales_offset"].as_int();
    Q27_CHECK(n > 0 && k > 0 && k % 32 == 0 && start >= 0 && start <= info(section).nbytes - n * k,
              "invalid Basalt i8 tensor: " + name);
    const I8Entry e{section, start, sc_off, n, k};
    if (name.ends_with(".attn_qkv.weight") || name.ends_with(".attn_gate.weight")) {
      qkv_parts[name] = e;
      return;
    }
    const int64_t rb = k / 32 * 34;
    TensorInfo ti{"GGML", {n, k}, -1, 0, n * rb, 0, kQ8_0, rb};
    add_view(name, std::move(ti), [this, e, rb](int64_t at, int64_t len, void* dst) {
      Q27_CHECK(at % rb == 0 && len % rb == 0, "basalt i8 view: whole rows");
      read_i8_rows(*this, e, at / rb, len / rb, static_cast<uint8_t*>(dst));
    });
  };
  for (const auto& [name, t] : m["dense_i8"]["tensors"].obj) register_i8(name, t, "basalt/dense_i8");
  register_i8("output.weight", m["head_i8"], "basalt/head_i8");
  for (int i = 0; i < 40; ++i) {
    const std::string b = "blk." + std::to_string(i) + ".";
    auto iq = qkv_parts.find(b + "attn_qkv.weight");
    auto ig = qkv_parts.find(b + "attn_gate.weight");
    if (iq == qkv_parts.end()) continue;
    Q27_CHECK(ig != qkv_parts.end() && iq->second.k == ig->second.k, b + "attn_qkv/gate mismatch");
    const I8Entry eq = iq->second, eg = ig->second;
    const int64_t rows = eq.n + eg.n, k = eq.k, rb = k / 32 * 34;
    TensorInfo ti{"GGML", {rows, k}, -1, 0, rows * rb, 0, kQ8_0, rb};
    add_view(b + "attn_qkv_gate.weight", std::move(ti), [this, eq, eg, rb](int64_t at, int64_t len, void* dst) {
      Q27_CHECK(at % rb == 0 && len % rb == 0, "basalt attn_qkv_gate: whole rows");
      const int64_t r0 = at / rb, r1 = r0 + len / rb;
      auto* out = static_cast<uint8_t*>(dst);
      if (r0 < eq.n) {
        const int64_t nr = std::min(r1, eq.n) - r0;
        read_i8_rows(*this, eq, r0, nr, out);
      }
      if (r1 > eq.n) {
        const int64_t g0 = std::max(r0, eq.n) - eq.n;
        const int64_t nr = r1 - std::max(r0, eq.n);
        read_i8_rows(*this, eg, g0, nr, out + (std::max(r0, eq.n) - r0) * rb);
      }
    });
  }

  // Hyper-connection FP8 tensors -> Q8_0 views; blk.<i>.hc_*_down + hc_*_inject -> hc_*_down_inject.
  for (const auto& [name, t] : m["hc_fp8"]["tensors"].obj) {
    if (name.starts_with("mtp.")) continue;
    const int64_t n = t["rows"].as_int(), k = t["cols"].as_int();
    Q27_CHECK((n == 256 && k == 8192) || (n == 8192 && k == 256), "bad Basalt hyper-connection shape");
    const HcFp8Entry e{t["codes"].as_int(), t["scales"].as_int(), n, k};
    const int64_t rb = k / 32 * 34;
    if (name.starts_with("blk.") && name.ends_with("_down.weight")) {
      const std::string stem = name.substr(0, name.size() - std::strlen("_down.weight"));
      const auto inj_it = dense_bf16.find(stem + "_inject.weight");
      Q27_CHECK(inj_it != dense_bf16.end() && inj_it->second.k == k, "missing Basalt hc inject: " + stem);
      const DenseEntry inj = inj_it->second;
      const int64_t rows = e.n + inj.n;
      TensorInfo ti{"GGML", {rows, k}, -1, 0, rows * rb, 0, kQ8_0, rb};
      add_view(stem + "_down_inject.weight", std::move(ti), [this, e, inj, rb](int64_t at, int64_t len, void* dst) {
        Q27_CHECK(at % rb == 0 && len % rb == 0, "basalt hc_down_inject: whole rows");
        const int64_t r0 = at / rb, r1 = r0 + len / rb;
        auto* out = static_cast<uint8_t*>(dst);
        if (r0 < e.n) {
          const int64_t nr = std::min(r1, e.n) - r0;
          read_hc_fp8_rows(*this, e, r0, nr, out);
        }
        if (r1 > e.n) {
          const int64_t j0 = std::max(r0, e.n) - e.n;
          const int64_t nr = r1 - std::max(r0, e.n);
          read_bf16_as_q8(*this, inj, j0, nr, out + (std::max(r0, e.n) - r0) * rb);
        }
      });
    } else {
      TensorInfo ti{"GGML", {n, k}, -1, 0, n * rb, 0, kQ8_0, rb};
      add_view(name, std::move(ti), [this, e, rb](int64_t at, int64_t len, void* dst) {
        Q27_CHECK(at % rb == 0 && len % rb == 0, "basalt hc_fp8 view: whole rows");
        read_hc_fp8_rows(*this, e, at / rb, len / rb, static_cast<uint8_t*>(dst));
      });
    }
  }

  // Routed experts (basalt/experts, type-40 v6) -> GgType::kNVFP4 views (148 bytes per 256 values).
  // Each v6 64-value block is 4 E4M3 scales + 32 bytes in GGML split-half nibble order (low=0..7, high=8..15 per
  // 16-value sub-block); GgType::kNVFP4 expects interleaved pair order (low=2i, high=2i+1), 16 scales, float alpha.
  static constexpr const char* kExpNames[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
  for (int layer = 0; layer < 40; ++layer) {
    const std::string b = "blk." + std::to_string(layer) + ".";
    for (int mat = 0; mat < 3; ++mat) {
      const int64_t rows = mat == 2 ? 2048 : 512;
      const int64_t cols = mat == 2 ? 512 : 2048;
      const int64_t rb = (cols / 256) * 148;
      TensorInfo ti{"GGML", {256, rows, cols}, -1, 0, 256 * rows * rb, 0, kNv, rb};
      add_view(b + kExpNames[mat], std::move(ti), [this, layer, mat, rows, cols, rb](int64_t at, int64_t len, void* dst) {
        Q27_CHECK(at % rb == 0 && len % rb == 0, "basalt experts view: whole rows");
        const int64_t r0 = at / rb, r1 = r0 + len / rb;
        const int64_t e0 = r0 / rows, e1 = (r1 + rows - 1) / rows;
        const int64_t chunks = cols / 64, units_per_row = cols / 256;
        parallel(e1 - e0, [&](int64_t idx) {
          const int64_t e = e0 + idx;
          const int64_t a = std::max(r0, e * rows) - e * rows;
          const int64_t nr = std::min(r1, (e + 1) * rows) - (e * rows + a);
          const int64_t blob_off = (int64_t(layer) * 256 + e) * kExpertStride;
          float alpha = 0.f;
          read_range("basalt/experts", blob_off + 1769472 + int64_t(mat) * 4, 4, &alpha);
          Q27_CHECK(alpha == 0.f || (alpha * 4096.f >= 6.2e-5f && alpha * 4096.f <= 65000.f),
                    "basalt expert alpha out of kNVFP4 f16*2^-12 range");
          std::vector<uint8_t> raw(size_t(nr * chunks * 36));
          read_range("basalt/experts", blob_off + (int64_t(mat) * 16384 + a * chunks) * 36, int64_t(raw.size()),
                     raw.data());
          uint8_t* out = static_cast<uint8_t*>(dst) + (e * rows + a - r0) * rb;
          const int64_t n_units = nr * units_per_row;
          for (int64_t u = 0; u < n_units; ++u, out += 148) {
            const uint8_t* blk = raw.data() + u * 144;
            for (int q = 0; q < 4; ++q) {
              const uint8_t* sb = blk + q * 36;
              std::memcpy(out + 128 + q * 4, sb, 4);
              for (int s = 0; s < 4; ++s) {
                const uint8_t* p = sb + 4 + s * 8;
                uint8_t* d = out + q * 32 + s * 8;
                d[0] = uint8_t((p[0] & 0xF) | ((p[1] & 0xF) << 4));
                d[1] = uint8_t((p[2] & 0xF) | ((p[3] & 0xF) << 4));
                d[2] = uint8_t((p[4] & 0xF) | ((p[5] & 0xF) << 4));
                d[3] = uint8_t((p[6] & 0xF) | ((p[7] & 0xF) << 4));
                d[4] = uint8_t((p[0] >> 4) | (p[1] & 0xF0));
                d[5] = uint8_t((p[2] >> 4) | (p[3] & 0xF0));
                d[6] = uint8_t((p[4] >> 4) | (p[5] & 0xF0));
                d[7] = uint8_t((p[6] >> 4) | (p[7] & 0xF0));
              }
            }
            std::memcpy(out + 144, &alpha, 4);
          }
        });
      });
    }
  }
}

}  // namespace q27
