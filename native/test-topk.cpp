// Portable checks for the stable top-K core shared with native/service.mm.
// Built and run by scripts/test-all.sh with ASan/UBSan (same convention as
// native/test-cpu.cpp); also compiles with plain g++/clang++.
#include "topk.hpp"

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

using adc008::topk::Candidate;
using adc008::topk::Selection;
using adc008::topk::TopKRange;
using adc008::topk::candidatesJson;
using adc008::topk::checkRequestedK;
using adc008::topk::extractIdFromJsonLine;
using adc008::topk::formatScore;
using adc008::topk::lineContainsNonFiniteToken;
using adc008::topk::normalizeCountDouble;
using adc008::topk::rejectReason;
using adc008::topk::selectTopK;

static int failures = 0;
#define CHECK(cond)                                                                 \
  do {                                                                              \
    if (!(cond)) {                                                                  \
      std::cerr << "CHECK failed: " #cond " (" << __FILE__ << ":" << __LINE__       \
                << ")\n";                                                           \
      ++failures;                                                                   \
    }                                                                               \
  } while (0)

static std::vector<float> fixedModelBias() {
  // Mirror the seed=20261209 xorshift stream of native/kernels.hpp Input:
  // 64 inputs + 64*32 weights are drawn first, then the 32 bias values.
  uint32_t state = 20261209;
  auto next = [&]() {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return static_cast<float>(static_cast<int>(state % 2001) - 1000) / 1000.0f;
  };
  for (std::size_t i = 0; i < 64 + 64 * 32; ++i) (void)next();
  std::vector<float> bias(32);
  for (std::size_t n = 0; n < 32; ++n) bias[n] = next();
  return bias;
}

int main() {
  // --- Hand-built ranking with a three-way exact tie -----------------------
  const std::vector<float> hand = {0.5f, 0.9f, 0.9f, 0.1f, 0.9f, 0.0f};
  {
    Selection r = selectTopK(hand.data(), hand.size(), 3);
    CHECK(!r.nonFiniteScores);
    CHECK(r.returned == 3);
    CHECK(r.candidates.size() == 3);
    CHECK(r.candidates[0].index == 1 && r.candidates[0].score == 0.9f);
    CHECK(r.candidates[1].index == 2 && r.candidates[1].score == 0.9f);
    CHECK(r.candidates[2].index == 4 && r.candidates[2].score == 0.9f);
  }
  {
    Selection all = selectTopK(hand.data(), hand.size(), 6);
    const std::size_t expectIdx[] = {1, 2, 4, 0, 3, 5};
    CHECK(all.returned == 6);
    for (std::size_t j = 0; j < 6; ++j) CHECK(all.candidates[j].index == expectIdx[j]);
  }
  {
    Selection one = selectTopK(hand.data(), hand.size(), 1);
    CHECK(one.candidates.size() == 1 && one.candidates[0].index == 1); // lowest tie index
  }
  {
    Selection zero = selectTopK(hand.data(), hand.size(), 0);
    CHECK(zero.candidates.empty() && zero.returned == 0);
    CHECK(zero.categoryCount == 6 && zero.requestedK == 0);
  }
  {
    Selection over = selectTopK(hand.data(), hand.size(), 10);
    CHECK(over.returned == 6);
    CHECK(over.requestedMoreThanCategories);
    const std::size_t expectIdx[] = {1, 2, 4, 0, 3, 5};
    for (std::size_t j = 0; j < 6; ++j) CHECK(over.candidates[j].index == expectIdx[j]);
  }
  {
    bool threw = false;
    try { (void)selectTopK(hand.data(), hand.size(), -1); }
    catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
  }

  // --- All-equal scores: strict ascending index order for every k ----------
  {
    std::vector<float> eq(32, 0.0f);
    for (long long k : {0LL, 1LL, 5LL, 32LL}) {
      Selection r = selectTopK(eq.data(), eq.size(), k);
      const std::size_t want = static_cast<std::size_t>(k);
      CHECK(r.returned == want);
      for (std::size_t j = 0; j < want; ++j) CHECK(r.candidates[j].index == j);
    }
  }

  // --- Fixed-seed zero-vector model scores: 17 exact ReLU-zero ties --------
  {
    std::vector<float> bias = fixedModelBias();
    std::vector<float> scores(32);
    std::vector<std::size_t> zeroIdx;
    for (std::size_t n = 0; n < 32; ++n) {
      scores[n] = std::max(0.0f, bias[n]); // zero input -> GEMM sum is 0
      if (scores[n] == 0.0f) zeroIdx.push_back(n);
    }
    const std::size_t expectedZeros[] = {0, 2, 4, 6, 7, 9, 10, 11, 12, 14,
                                        18, 19, 20, 22, 23, 28, 30};
    CHECK(zeroIdx.size() == 17);
    for (std::size_t j = 0; j < zeroIdx.size(); ++j) CHECK(zeroIdx[j] == expectedZeros[j]);

    Selection k32 = selectTopK(scores.data(), 32, 32);
    CHECK(k32.returned == 32);
    // The trailing 17 entries are exactly the zero-tie indices ascending.
    for (std::size_t j = 0; j < 17; ++j)
      CHECK(k32.candidates[15 + j].index == expectedZeros[j]);
    // Overall order is non-increasing score with index tie-break.
    for (std::size_t j = 1; j < 32; ++j) {
      const Candidate& a = k32.candidates[j - 1];
      const Candidate& b = k32.candidates[j];
      CHECK(a.score > b.score || (a.score == b.score && a.index < b.index));
    }
    Selection k20 = selectTopK(scores.data(), 32, 20);
    CHECK(k20.returned == 20);
    for (std::size_t j = 0; j < 5; ++j)
      CHECK(k20.candidates[15 + j].index == expectedZeros[j]); // first five zero ties
    Selection k17 = selectTopK(scores.data(), 32, 17);
    CHECK(k17.returned == 17);
    // 15 positive scores occupy ranks 0..14, then the first two zero ties.
    CHECK(k17.candidates[15].index == 0 && k17.candidates[16].index == 2);
  }

  // --- Non-finite scores are rejected as a class, never mis-ordered -------
  {
    std::vector<float> infScores = {1.0f, std::numeric_limits<float>::infinity(), 0.5f};
    Selection r = selectTopK(infScores.data(), 3, 2);
    CHECK(r.nonFiniteScores && r.candidates.empty());
    Selection zeroK = selectTopK(infScores.data(), 3, 0);
    CHECK(!zeroK.nonFiniteScores && zeroK.candidates.empty());
    std::vector<float> nanScores = {std::nanf(""), 1.0f, 2.0f};
    CHECK(selectTopK(nanScores.data(), 3, 1).nonFiniteScores);
    std::vector<float> negInf = {-std::numeric_limits<float>::infinity(), 1.0f};
    CHECK(selectTopK(negInf.data(), 2, 1).nonFiniteScores);
  }

  // --- Count validation / normalization ------------------------------------
  CHECK(checkRequestedK(0) == TopKRange::Ok);
  CHECK(checkRequestedK(32) == TopKRange::Ok);
  CHECK(checkRequestedK(1) == TopKRange::Ok);
  CHECK(checkRequestedK(33) == TopKRange::ExceedsCategories);
  CHECK(checkRequestedK(-1) == TopKRange::Negative);
  CHECK(std::string(rejectReason(TopKRange::ExceedsCategories)) == "topk_exceeds_categories");
  CHECK(std::string(rejectReason(TopKRange::Negative)) == "invalid_topk");
  long long parsed = -7;
  CHECK(normalizeCountDouble(3.0, parsed) && parsed == 3);
  CHECK(normalizeCountDouble(0.0, parsed) && parsed == 0);
  CHECK(!normalizeCountDouble(3.5, parsed));
  CHECK(!normalizeCountDouble(-1.0, parsed));
  CHECK(!normalizeCountDouble(std::nan(""), parsed));
  CHECK(!normalizeCountDouble(std::numeric_limits<double>::infinity(), parsed));

  // --- JSON serialization of the canonical candidate array -----------------
  {
    const std::vector<Candidate> cs = {{1, 0.5f}, {0, 1.0f}};
    CHECK(candidatesJson(cs) == "[{\"index\":1,\"score\":0.5},{\"index\":0,\"score\":1}]");
    CHECK(candidatesJson({}) == "[]");
    CHECK(formatScore(0.0f) == "0");
    CHECK(formatScore(0.5f) == "0.5");
    // precision-9 text round-trips binary32 exactly back to the same float.
    for (float v : {0.9f, 10.994012f, -0.264f, 3.484f, 0.0000001f, 123456.0f})
      CHECK(std::stof(formatScore(v)) == v);
  }

  // --- Non-strict JSON recovery helpers ------------------------------------
  CHECK(extractIdFromJsonLine("{\"id\":\"req-42\",\"vector\":[1]}") == "req-42");
  CHECK(extractIdFromJsonLine("{\"a\":1,\"id\":\"x_y-z\",\"b\":2}") == "x_y-z");
  // Python json.dumps emits spaces after ':' and ',' and NaN tokens.
  CHECK(extractIdFromJsonLine("{\"id\": \"nf-nan\", \"vector\": [NaN, NaN], \"topK\": 3}") == "nf-nan");
  CHECK(extractIdFromJsonLine("not json") == "");
  CHECK(lineContainsNonFiniteToken("{\"vector\":[NaN]}"));
  CHECK(lineContainsNonFiniteToken("{\"vector\": [NaN, Infinity, -Infinity]}"));
  CHECK(lineContainsNonFiniteToken("{\"vector\":[Infinity]}"));
  CHECK(lineContainsNonFiniteToken("{\"vector\":[-Infinity]}"));
  CHECK(!lineContainsNonFiniteToken("{\"id\":\"NaN\",\"vector\":[1]}"));
  CHECK(!lineContainsNonFiniteToken("{\"id\":\"ok\",\"vector\":[1.5,-2.25]}"));
  CHECK(!lineContainsNonFiniteToken("{\"note\":\"Infinity is in a string\"}"));

  // --- Randomized property checks against an independent oracle -------------
  {
    std::mt19937 rng(20261209u);
    std::uniform_real_distribution<float> dist(-100.0f, 100.0f);
    for (int trial = 0; trial < 3000; ++trial) {
      const std::size_t n = 1 + static_cast<std::size_t>(rng() % 200);
      std::vector<float> scores(n);
      for (float& v : scores) v = dist(rng);
      // Sprinkle exact ties sometimes.
      if (trial % 7 == 0 && n >= 4) {
        for (std::size_t i = 0; i < n; i += 3) scores[i] = scores[0];
      }
      const long long k = static_cast<long long>(rng() % (n + 2)); // 0..n+1
      Selection r = selectTopK(scores.data(), n, k);
      CHECK(!r.nonFiniteScores);
      const std::size_t want = std::min(n, static_cast<std::size_t>(k));
      CHECK(r.candidates.size() == want);
      std::vector<std::size_t> oracle(n);
      std::iota(oracle.begin(), oracle.end(), std::size_t{0});
      std::sort(oracle.begin(), oracle.end(), [&](std::size_t a, std::size_t b) {
        if (scores[a] != scores[b]) return scores[a] > scores[b];
        return a < b;
      });
      for (std::size_t j = 0; j < want; ++j) {
        CHECK(r.candidates[j].index == oracle[j]);
        CHECK(r.candidates[j].score == scores[oracle[j]]);
      }
      for (std::size_t j = 1; j < r.candidates.size(); ++j) {
        const Candidate& a = r.candidates[j - 1];
        const Candidate& b = r.candidates[j];
        CHECK(a.score > b.score || (a.score == b.score && a.index < b.index));
      }
    }
  }

  // --- Scale: generic core stays cheap when the candidate pool grows -------
  {
    const std::size_t n = 65536;
    const long long k = 64;
    std::vector<float> big(n);
    for (std::size_t i = 0; i < n; ++i)
      big[i] = static_cast<float>((i * 2654435761u) % 100000u) / 137.0f - 360.0f;
    auto start = std::chrono::steady_clock::now();
    Selection r = selectTopK(big.data(), n, k);
    double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - start)
                    .count();
    CHECK(r.returned == static_cast<std::size_t>(k));
    CHECK(!r.nonFiniteScores);
    for (std::size_t j = 1; j < r.candidates.size(); ++j) {
      const Candidate& a = r.candidates[j - 1];
      const Candidate& b = r.candidates[j];
      CHECK(a.score > b.score || (a.score == b.score && a.index < b.index));
    }
    // Generous bound also holds under ASan/UBSan in CI; selection is O(N log k).
    CHECK(ms < 500.0);
    std::cout << "scale selectTopK N=" << n << " k=" << k << " took " << ms << " ms\n";
  }

  if (failures != 0) {
    std::cerr << "topk core tests failed: " << failures << "\n";
    return 1;
  }
  std::cout << "stable top-K core: hand ties, zero/equal patterns, k=0/32/>32, "
               "non-finite, JSON, recovery, 3000 randomized trials and N=65536 scale passed\n";
  return 0;
}
