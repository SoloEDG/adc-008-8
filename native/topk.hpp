#pragma once
// ADC-008 · Stable top-K candidate selection shared by the Metal service and
// the portable C++ unit tests. This header is standard C++17 with no
// Objective-C / Metal dependency so the ranking semantics can be compiled
// and sanitizer-checked on Linux as well as on the macOS service build.
//
// Contract (see README "Top-K 候选查询"):
//   * Scores are the service's per-candidate FP32 ReLU outputs; the fixed
//     model exposes exactly kCategoryCount (32) candidates.
//   * Candidates are ordered best-first by (score DESC, index ASC). The
//     index tie-break makes equal scores (notably exact ReLU zeros) have a
//     single stable, independently verifiable order.
//   * Selection is a pure function of the caller's score array: no global or
//     per-service sort cache is kept, so two requests with identical scores
//     can never borrow each other's ordering result.
//   * Non-finite scores are never ordered: selectTopK reports
//     nonFiniteScores and leaves candidates empty; the service turns that
//     into a per-request reject (nonfinite_score). Non-finite request
//     vectors are rejected at admission (nonfinite_vector).
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace adc008::topk {

// The resident service model is fixed at 64 inputs -> 32 category scores.
inline constexpr std::size_t kCategoryCount = 32;
inline constexpr long long kMaxRequestedK = static_cast<long long>(kCategoryCount);

struct Candidate {
  std::size_t index; // zero-based candidate/category coordinate, 0..N-1
  float score;       // exact FP32 score produced by the fused path
};

struct Selection {
  std::vector<Candidate> candidates; // best-first; empty when requested k == 0
  std::size_t categoryCount = 0;     // N scanned
  long long requestedK = 0;         // k as requested by the client
  std::size_t returned = 0;         // candidates.size()
  bool requestedMoreThanCategories = false; // k > N (core clamp semantics)
  bool nonFiniteScores = false;      // a non-finite score was encountered
};

enum class TopKRange { Ok, Negative, ExceedsCategories };

// Validate a client-supplied count against the fixed candidate total.
// The service policy is strict: k == 0 is a valid empty result,
// 1 <= k <= N returns the top k, and k > N is rejected.
inline TopKRange checkRequestedK(long long k,
                                std::size_t categories = kCategoryCount) {
  if (k < 0) return TopKRange::Negative;
  if (k > static_cast<long long>(categories)) return TopKRange::ExceedsCategories;
  return TopKRange::Ok;
}

inline const char* rejectReason(TopKRange range) {
  switch (range) {
    case TopKRange::Negative:            return "invalid_topk";
    case TopKRange::ExceedsCategories:   return "topk_exceeds_categories";
    case TopKRange::Ok:                  return "";
  }
  return "invalid_topk";
}

// Convert a JSON number (parsed as double by the Foundation layer) into a
// non-negative integer count. Booleans are handled by the caller via the
// NSNumber type encoding; this helper also rejects NaN/Inf and fractions.
inline bool normalizeCountDouble(double d, long long& out) {
  if (!std::isfinite(d)) return false;
  if (d < 0.0) return false;
  if (d != std::floor(d)) return false;
  if (d > static_cast<double>(std::numeric_limits<long long>::max())) return false;
  out = static_cast<long long>(d);
  return true;
}

// Strict total order over FINITE scores. Callers must only invoke selection
// after the finite guard; the comparator is a valid strict weak ordering
// (equal float bits compare equal and fall through to the index tie-break).
inline bool ranksBefore(const float* scores, std::size_t a, std::size_t b) {
  const float sa = scores[a];
  const float sb = scores[b];
  if (sa != sb) return sa > sb;
  return a < b;
}

// Return the k highest-scoring candidates of scores[0..n).
//   k == 0            -> empty Selection (no score inspection required)
//   0 < k < n         -> exactly k candidates, sorted best-first
//   k >= n            -> all n candidates sorted best-first
//   k < 0             -> std::invalid_argument
//   any non-finite    -> Selection with nonFiniteScores=true (no candidates)
// The implementation uses partial_sort for k < n (O(N log k)) and a full
// sort when all candidates are requested; it scales to candidate totals far
// beyond the fixed 32-category service.
inline Selection selectTopK(const float* scores, std::size_t n, long long k) {
  if (k < 0) throw std::invalid_argument("topK must be a non-negative integer");
  Selection result;
  result.categoryCount = n;
  result.requestedK = k;
  if (k == 0) return result;

  for (std::size_t i = 0; i < n; ++i) {
    if (!std::isfinite(scores[i])) {
      result.nonFiniteScores = true;
      return result;
    }
  }

  const std::size_t want = std::min(n, static_cast<std::size_t>(k));
  std::vector<std::size_t> order(n);
  std::iota(order.begin(), order.end(), std::size_t{0});
  auto comparator = [&](std::size_t a, std::size_t b) {
    return ranksBefore(scores, a, b);
  };
  if (want == n) {
    std::sort(order.begin(), order.end(), comparator);
  } else {
    std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(want),
                      order.end(), comparator);
  }

  result.candidates.reserve(want);
  for (std::size_t j = 0; j < want; ++j) {
    const std::size_t idx = order[j];
    result.candidates.push_back(Candidate{idx, scores[idx]});
  }
  result.returned = want;
  result.requestedMoreThanCategories = k > static_cast<long long>(n);
  return result;
}

// Format a float exactly like the service's legacy output path
// (ostringstream with precision 9, default float notation), which round-trips
// IEEE-754 binary32 values through the JSON text.
inline std::string formatScore(float value) {
  std::ostringstream out;
  out << std::setprecision(9) << value;
  return out.str();
}

// Serialize candidates as the canonical JSON array:
// [{"index":0,"score":0.9},...]
inline std::string candidatesJson(const std::vector<Candidate>& candidates) {
  std::string json;
  json.push_back('[');
  for (std::size_t i = 0; i < candidates.size(); ++i) {
    if (i) json.push_back(',');
    json += "{\"index\":";
    json += std::to_string(candidates[i].index);
    json += ",\"score\":";
    json += formatScore(candidates[i].score);
    json.push_back('}');
  }
  json.push_back(']');
  return json;
}

// Best-effort recovery of the "id" string from a JSONL line that Foundation
// rejected as non-strict JSON (e.g. Python's NaN/Infinity tokens). Service
// ids are restricted to [A-Za-z0-9_-]{1,80}, so the first quoted value
// after the "id" key is safe to return; the caller re-validates it.
inline std::string extractIdFromJsonLine(const std::string& line) {
  const std::string key = "\"id\"";
  std::size_t search = 0;
  while ((search = line.find(key, search)) != std::string::npos) {
    std::size_t p = search + key.size();
    auto skipWs = [&](std::size_t q) {
      while (q < line.size() &&
             (line[q] == ' ' || line[q] == '\t' || line[q] == '\n' || line[q] == '\r')) {
        ++q;
      }
      return q;
    };
    p = skipWs(p);
    if (p < line.size() && line[p] == ':') {
      p = skipWs(p + 1);
      if (p < line.size() && line[p] == '"') {
        const std::size_t end = line.find('"', p + 1);
        if (end != std::string::npos) return line.substr(p + 1, end - p - 1);
      }
    }
    search += key.size();
  }
  return std::string();
}

// Detect bare non-finite JSON tokens (NaN, Infinity, -Infinity) that appear
// outside of quoted strings. A scanner that tracks string state keeps ids
// or reason strings containing those substrings from being misclassified.
inline bool lineContainsNonFiniteToken(const std::string& line) {
  bool inString = false;
  bool escaped = false;
  for (std::size_t i = 0; i < line.size();) {
    const char c = line[i];
    if (inString) {
      if (escaped) escaped = false;
      else if (c == '\\') escaped = true;
      else if (c == '"') inString = false;
      ++i;
      continue;
    }
    if (c == '"') {
      inString = true;
      ++i;
      continue;
    }
    if (c == 'N' && line.compare(i, 3, "NaN") == 0) return true;
    if (c == 'I' && line.compare(i, 8, "Infinity") == 0) return true;
    if (c == '-' && i + 1 < line.size() && line[i + 1] == 'I' &&
        line.compare(i + 1, 8, "Infinity") == 0) {
      return true;
    }
    ++i;
  }
  return false;
}

} // namespace adc008::topk
