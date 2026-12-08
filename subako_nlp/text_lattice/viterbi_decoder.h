// Copyright 2026 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef SUBAKO_NLP_TEXT_LATTICE_VITERBI_DECODER_H_
#define SUBAKO_NLP_TEXT_LATTICE_VITERBI_DECODER_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <queue>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/functional/function_ref.h"
#include "absl/log/log.h"
#include "absl/types/span.h"
#include "subako_nlp/text_lattice/decoder.h"
#include "subako_nlp/text_lattice/text_lattice.h"
#include "subako_nlp/text_lattice/viterbi_decoder_node_data.h"

namespace subako_nlp {

template <typename T>
concept ViterbiDecoderNodeConcept = requires(T* t) {
  []<typename B>(TextLatticeViterbiDecoderNodeData<B>*) {}(t);
};

// A link on the path to EOS used by TextLatticeViterbiPathToEnd.
template <typename NodeT, typename StateT>
struct TextLatticeViterbiPathLink {
  NodeT* node = nullptr;
  TextLatticeViterbiPathLink* next = nullptr;
  [[no_unique_address]] StateT constraint_state;
};

// The path from the current search frontier towards EOS.
// Following `Iterator` traverses nodes in left-to-right (forward) text order.
template <typename NodeT, typename StateT>
class TextLatticeViterbiPathToEnd {
 public:
  using Link = TextLatticeViterbiPathLink<NodeT, StateT>;

  struct State {
    const NodeT* node = nullptr;
    const StateT& state;
  };

  class Iterator {
   public:
    using iterator_category = std::forward_iterator_tag;
    using value_type = State;
    using difference_type = std::ptrdiff_t;
    using pointer = void;
    using reference = State;

    Iterator() = default;

    State operator*() const {
      return State{hyp_->node, hyp_->constraint_state};
    }

    Iterator& operator++() {
      if (hyp_ != nullptr) hyp_ = hyp_->next;
      return *this;
    }

    Iterator operator++(int) {
      Iterator tmp = *this;
      ++(*this);
      return tmp;
    }

    bool operator==(const Iterator& other) const { return hyp_ == other.hyp_; }
    bool operator!=(const Iterator& other) const { return hyp_ != other.hyp_; }

   private:
    friend class TextLatticeViterbiPathToEnd;
    explicit Iterator(const Link* hyp) : hyp_(hyp) {}
    const Link* hyp_ = nullptr;
  };

  explicit TextLatticeViterbiPathToEnd(const Link* top = nullptr) : top_(top) {}

  Iterator begin() const { return Iterator(top_); }
  Iterator end() const { return Iterator(nullptr); }
  bool empty() const { return top_ == nullptr; }

 private:
  const Link* top_ = nullptr;
};

// Constraint states must define `is_closed_set_eligible() const -> bool` to
// indicate whether the state is Markovian and can be safely deduplicated in the
// closed set.
template <typename StateT>
concept HasClosedSetEligibility = requires(const StateT& s) {
  { s.is_closed_set_eligible() } -> std::convertible_to<bool>;
};

// Finds the maximum score path in a lattice using the given scoring function.
//
// See `ViterbiDecoderNodeData` for the requirements on `LatticeT::value_type`.
template <typename LatticeT>
  requires ViterbiDecoderNodeConcept<typename LatticeT::value_type>
class TextLatticeViterbiDecoder : public TextLatticeDecoderInterface<LatticeT> {
  static_assert(
      std::is_base_of_v<TextLattice<LatticeT, typename LatticeT::value_type,
                                    typename LatticeT::allocator_type,
                                    typename LatticeT::read_only_type>,
                        LatticeT>,
      "ViterbiDecoder Lattice must inherit from TextLattice");
  static_assert(ViterbiDecoderNodeConcept<typename LatticeT::value_type>,
                "ViterbiDecoder Node must inherit from "
                "TextLatticeViterbiDecoderNodeData<>");

 public:
  using NodeT = typename LatticeT::value_type;

 private:
  struct NoState {};

  // Hypotheses form paths linked towards EOS. Hypotheses use
  // intrusive reference counting and a recycled pool allocator:
  // - Each hypothesis in the agenda holds 1 ref_count.
  // - Each hypothesis pointing via `next` holds 1 ref_count on `next`.
  // - When a hypothesis is popped and yields no surviving expansions (dead-end
  //   or failed terminal check), its ref_count drops to 0 and cascades along
  //   the path, immediately recycling dead hypotheses to the pool freelist.
  template <typename StateT = NoState>
  struct Hypothesis : TextLatticeViterbiPathLink<NodeT, StateT> {
    uint32_t ref_count = 0;
    float fx = 0.0;
    float gx = 0.0;
  };

 public:
  // Scoring function used for Viterbi search.
  // It receives two adjacent nodes and returns bigram score.
  using Scorer = std::function<float(const NodeT&, const NodeT&)>;
  using ScorerRef = absl::FunctionRef<float(const NodeT&, const NodeT&)>;
  using PathConstraintRef =
      absl::FunctionRef<bool(absl::Span<const NodeT* const>)>;

  // Upper bound on the number of hypotheses `DecodeWithConstrainedSearch`
  // allocates before giving up and returning an empty path.
  static constexpr std::size_t kMaxConstrainedSearchHypotheses = 1'000'000;

  static float DefaultScorer(const NodeT& lnode, const NodeT& rnode) {
    return 1;
  }

  static float NodeScorePropertyScorer(const NodeT& lnode, const NodeT& rnode) {
    return rnode.score();
  }

  explicit TextLatticeViterbiDecoder(Scorer scorer = DefaultScorer)
      : scorer_(std::move(scorer)) {}
  ~TextLatticeViterbiDecoder() override = default;

  std::vector<NodeT*> Decode(const LatticeT& lattice) const override {
    return Decode(lattice, scorer_);
  }

  std::vector<std::vector<NodeT*>> NBest(
      const LatticeT& lattice, std::size_t nbest_size) const override {
    return NBest(lattice, nbest_size, scorer_);
  }

  static std::vector<NodeT*> Decode(const LatticeT& lattice, ScorerRef scorer) {
    // Compute partial best paths at each node, in order of their end index.
    for (NodeT& rnode : lattice.each_end_node())
      FindBestPredecessor(lattice, &rnode, scorer);
    FindBestPredecessor(lattice, lattice.eos_node(), scorer);

    // Backtrace.
    std::vector<NodeT*> results;
    for (auto* node = lattice.eos_node()->prev;
         node != nullptr && node->prev != nullptr; node = node->prev) {
      results.push_back(static_cast<NodeT*>(node));
    }

    if (results.empty() || results.back()->prev != lattice.bos_node())
      return {};

    std::reverse(results.begin(), results.end());

    return results;
  }

  static std::vector<std::vector<NodeT*>> NBest(const LatticeT& lattice,
                                                std::size_t nbest_size,
                                                ScorerRef scorer) {
    if (nbest_size <= 1) return {Decode(lattice, scorer)};

    absl::flat_hash_set<const NodeT*> unreachable_nodes =
        UnreachableNodes(lattice);
    if (unreachable_nodes.contains(lattice.eos_node())) return {};

    for (auto& rnode : lattice.each_end_node()) {
      if (unreachable_nodes.contains(&rnode)) continue;
      FindBestPredecessor(lattice, &rnode, scorer);
    }
    FindBestPredecessor(lattice, lattice.eos_node(), scorer);
    if (lattice.eos_node()->prev == nullptr) return {};

    using Hypothesis = Hypothesis<NoState>;
    using HypothesisPool = HypothesisPool<NoState>;
    using Agenda = Agenda<NoState>;

    HypothesisPool pool;
    Agenda agenda;
    std::vector<std::vector<NodeT*>> results;

    Hypothesis* eos = pool.Allocate();
    eos->node = lattice.eos_node();
    eos->next = nullptr;
    eos->fx = lattice.eos_node()->backtrace_score;
    eos->gx = lattice.eos_node()->backtrace_score;
    agenda.push(eos);

    while (!agenda.empty()) {
      Hypothesis* top = agenda.top();
      agenda.pop();
      const NodeT* node = top->node;

      // Reaches to BOS
      if (node == lattice.bos_node()) {
        results.resize(results.size() + 1);
        for (const TextLatticeViterbiPathLink<NodeT, NoState>* n = top->next;
             n->next != nullptr; n = n->next) {
          results.back().push_back(n->node);
        }
        pool.Release(top);
        if (results.size() == nbest_size) {
          break;
        }
        continue;
      }

      // Expands new node ending at node->pos
      for (NodeT* lnode : lattice.end_nodes(node->begin())) {
        if (!lattice.IsNodeAllowed(lnode) || !lattice.has_edge(lnode, node) ||
            unreachable_nodes.contains(lnode) ||
            !IsReachableFromBos(lattice, lnode))
          continue;
        Hypothesis* hyp = pool.Allocate();
        hyp->node = lnode;
        hyp->gx = scorer(*lnode, *node) + top->gx;  // just adds node score.
        hyp->fx =
            lnode->backtrace_score + hyp->gx;  // backtrace_score is h(node).
        hyp->next = top;
        ++top->ref_count;
        agenda.push(hyp);
      }

      pool.Release(top);

      // When the input is too long or contains duplicated phrases,
      // `agenda` will get extremely big. Here we avoid this case by
      // dynamically shrinking the agenda.
      constexpr int kMaxAgendaSize = 100000;
      constexpr int kMinAgendaSize = 512;
      if (agenda.size() >= kMaxAgendaSize) {
        LOG(WARNING) << "Too big agenda. shrinking";
        // Keeps the top `kMinAgendaSize` hypothesis.
        Agenda new_agenda;
        const int size = std::min<int>(kMinAgendaSize, nbest_size * 10);
        for (int i = 0; i < size && !agenda.empty(); ++i) {
          new_agenda.push(agenda.top());
          agenda.pop();
        }
        while (!agenda.empty()) {
          pool.Release(agenda.top());
          agenda.pop();
        }
        agenda = std::move(new_agenda);
      }
    }

    return results;
  }

  // A constrained A* search that prunes hypotheses incrementally.
  //
  // `StateT` represents the constraint state threaded through the search.
  // The search expands nodes right-to-left (from EOS toward BOS), so
  // `transition` is called with each new left-side node as it is added to a
  // partial hypothesis.
  //
  // `transition(lnode, path_to_end)` returns the updated constraint state if
  // `lnode` is compatible with the current search path, or `std::nullopt` to
  // prune that branch entirely. `path_to_end` is a
  // `TextLatticeViterbiPathToEnd` yielding the suffix path from the search
  // frontier toward EOS in left-to-right text order; the current constraint
  // state can be inspected via `(*path_to_end.begin()).state`.
  // `is_satisfied(state)` is called when BOS is reached to confirm the
  // constraint is fully met.
  //
  // Unlike `DecodeWithPathConstraint`, this performs a single A* pass with no
  // `max_tries` limit: invalid hypotheses are pruned at expansion time rather
  // than at path-completion time.
  template <typename StateT, typename TransitionFn, typename TerminalFn>
    requires HasClosedSetEligibility<StateT>
  static std::vector<NodeT*> DecodeWithConstrainedSearch(
      const LatticeT& lattice, ScorerRef scorer, StateT initial_state,
      TransitionFn transition, TerminalFn is_satisfied) {
    absl::flat_hash_set<const NodeT*> unreachable_nodes =
        UnreachableNodes(lattice);
    if (unreachable_nodes.contains(lattice.eos_node())) return {};

    for (NodeT& rnode : lattice.each_end_node()) {
      if (unreachable_nodes.contains(&rnode)) continue;
      FindBestPredecessor(lattice, &rnode, scorer);
    }
    FindBestPredecessor(lattice, lattice.eos_node(), scorer);
    if (lattice.eos_node()->prev == nullptr) return {};

    using Hypothesis = Hypothesis<StateT>;
    using HypothesisPool = HypothesisPool<StateT>;
    using Agenda = Agenda<StateT>;

    HypothesisPool pool;
    Agenda agenda;
    std::size_t num_allocated = 0;
    // Expand each (node, state) pair at most once. For Markovian constraint
    // states, how a hypothesis can be extended toward BOS depends only on its
    // node and state, and hypotheses on the same node share h(x), so the first
    // one popped has the best g(x) and later ones cannot lead to a better path.
    absl::flat_hash_set<std::pair<const NodeT*, StateT>> closed;

    Hypothesis* eos = pool.Allocate();
    ++num_allocated;
    eos->node = lattice.eos_node();
    eos->fx = lattice.eos_node()->backtrace_score;
    eos->gx = lattice.eos_node()->backtrace_score;
    eos->constraint_state = std::move(initial_state);
    agenda.push(eos);

    while (!agenda.empty()) {
      Hypothesis* top = agenda.top();
      agenda.pop();
      const NodeT* node = top->node;

      if (top->constraint_state.is_closed_set_eligible()) {
        if (!closed.insert({node, top->constraint_state}).second) {
          pool.Release(top);
          continue;
        }
      }

      if (node == lattice.bos_node()) {
        if (is_satisfied(top->constraint_state)) {
          std::vector<NodeT*> path;
          for (const TextLatticeViterbiPathLink<NodeT, StateT>* n = top->next;
               n->next != nullptr; n = n->next) {
            path.push_back(n->node);
          }
          return path;
        }
        pool.Release(top);
        continue;
      }

      for (NodeT* lnode : lattice.end_nodes(node->begin())) {
        if (!lattice.IsNodeAllowed(lnode) || !lattice.has_edge(lnode, node) ||
            unreachable_nodes.contains(lnode) ||
            !IsReachableFromBos(lattice, lnode))
          continue;
        // Without this cap an unsatisfiable constraint can enumerate an
        // exponential number of paths.
        if (num_allocated >= kMaxConstrainedSearchHypotheses) {
          LOG_EVERY_N_SEC(WARNING, 10)
              << "Constrained search exceeded "
              << kMaxConstrainedSearchHypotheses << " hypotheses; giving up.";
          pool.Release(top);
          return {};
        }
        std::optional<StateT> new_state =
            transition(lnode, TextLatticeViterbiPathToEnd<NodeT, StateT>(top));
        if (!new_state.has_value()) continue;
        if (new_state->is_closed_set_eligible() &&
            closed.contains({lnode, *new_state})) {
          continue;
        }
        ++num_allocated;
        Hypothesis* hyp = pool.Allocate();
        hyp->node = lnode;
        hyp->gx = scorer(*lnode, *node) + top->gx;
        hyp->fx = lnode->backtrace_score + hyp->gx;
        hyp->next = top;
        ++top->ref_count;
        hyp->constraint_state = std::move(*new_state);
        agenda.push(hyp);
      }

      pool.Release(top);

      constexpr int kMaxAgendaSize = 100000;
      constexpr int kMinAgendaSize = 512;
      if (agenda.size() >= kMaxAgendaSize) {
        // Keep the best hypotheses and release the rest.
        Agenda new_agenda;
        for (int i = 0; i < kMinAgendaSize && !agenda.empty(); ++i) {
          new_agenda.push(agenda.top());
          agenda.pop();
        }
        while (!agenda.empty()) {
          pool.Release(agenda.top());
          agenda.pop();
        }
        agenda = std::move(new_agenda);
      }
    }

    return {};
  }

  static std::vector<NodeT*> DecodeWithPathConstraint(
      const LatticeT& lattice, ScorerRef scorer,
      PathConstraintRef path_constraint, std::size_t max_tries) {
    if (max_tries == 0) return {};

    absl::flat_hash_set<const NodeT*> unreachable_nodes =
        UnreachableNodes(lattice);
    if (unreachable_nodes.contains(lattice.eos_node())) return {};

    for (NodeT& rnode : lattice.each_end_node()) {
      if (unreachable_nodes.contains(&rnode)) continue;
      FindBestPredecessor(lattice, &rnode, scorer);
    }
    FindBestPredecessor(lattice, lattice.eos_node(), scorer);
    if (lattice.eos_node()->prev == nullptr) return {};

    // Uses A* search to enumerate N-bests, and stop when the path constraint
    // is satisfied.
    //
    // Given a lattice, enumerates hypotheses (paths) from EOS.
    // At each partial path x, compute f(x) as follows
    //   f(x) = g(x) + h(x).
    // g(x): the sum of scores from  EOS to the left-most node in x.
    // h(x): a heuristic that estimates the largest score from x to BOS.
    // f(x): the priority to pop a new hypothesis from the priority queue.
    //
    // As left-to-right Viterbi search can tell the *exact* value of h(x),
    // we can obtain the exact n-best results with A*.
    using Hypothesis = Hypothesis<NoState>;
    using HypothesisPool = HypothesisPool<NoState>;
    using Agenda = Agenda<NoState>;

    HypothesisPool pool;
    Agenda agenda;

    Hypothesis* eos = pool.Allocate();
    eos->node = lattice.eos_node();
    eos->next = nullptr;
    eos->fx = lattice.eos_node()->backtrace_score;
    eos->gx = lattice.eos_node()->backtrace_score;
    agenda.push(eos);

    std::size_t tries = 0;
    while (!agenda.empty()) {
      Hypothesis* top = agenda.top();
      agenda.pop();
      const NodeT* node = top->node;

      if (node == lattice.bos_node()) {
        std::vector<NodeT*> path;
        for (const TextLatticeViterbiPathLink<NodeT, NoState>* n = top->next;
             n->next != nullptr; n = n->next) {
          path.push_back(n->node);
        }
        if (path_constraint(path)) {
          return path;
        }
        pool.Release(top);
        ++tries;
        if (tries >= max_tries) {
          break;
        }
        continue;
      }

      for (NodeT* lnode : lattice.end_nodes(node->begin())) {
        if (!lattice.IsNodeAllowed(lnode) || !lattice.has_edge(lnode, node) ||
            unreachable_nodes.contains(lnode) ||
            !IsReachableFromBos(lattice, lnode))
          continue;
        Hypothesis* hyp = pool.Allocate();
        hyp->node = lnode;
        hyp->gx = scorer(*lnode, *node) + top->gx;
        hyp->fx = lnode->backtrace_score + hyp->gx;
        hyp->next = top;
        ++top->ref_count;
        agenda.push(hyp);
      }

      pool.Release(top);

      constexpr int kMaxAgendaSize = 100000;
      constexpr int kMinAgendaSize = 512;
      if (agenda.size() >= kMaxAgendaSize) {
        Agenda new_agenda;
        const int size = kMinAgendaSize;
        for (int i = 0; i < size && !agenda.empty(); ++i) {
          new_agenda.push(agenda.top());
          agenda.pop();
        }
        while (!agenda.empty()) {
          pool.Release(agenda.top());
          agenda.pop();
        }
        agenda = std::move(new_agenda);
      }
    }

    return {};
  }

 private:
  template <typename StateT = NoState>
  struct HypothesisCompare {
    bool operator()(const Hypothesis<StateT>* h1,
                    const Hypothesis<StateT>* h2) const {
      return h1->fx < h2->fx;
    }
  };

  template <typename StateT = NoState>
  class HypothesisPool {
   public:
    HypothesisPool() = default;

    Hypothesis<StateT>* Allocate() {
      if (!freelist_.empty()) {
        Hypothesis<StateT>* h = freelist_.back();
        freelist_.pop_back();
        h->ref_count = 1;
        h->next = nullptr;
        return h;
      }
      if (current_chunk_used_ == kChunkSize) {
        chunks_.push_back(std::make_unique<Hypothesis<StateT>[]>(kChunkSize));
        current_chunk_used_ = 0;
      }
      // Bounds are OK, see above (`current_chunk_used_ < kChunkSize`).
      // NOLINTNEXTLINE(google3-security-unsafe-uniqueptr-array) //
      Hypothesis<StateT>* h = &chunks_.back()[current_chunk_used_++];
      h->ref_count = 1;
      h->next = nullptr;
      return h;
    }

    void Release(Hypothesis<StateT>* h) {
      while (h != nullptr && --h->ref_count == 0) {
        auto* next = static_cast<Hypothesis<StateT>*>(h->next);
        h->constraint_state = {};
        h->next = nullptr;
        freelist_.push_back(h);
        h = next;
      }
    }

   private:
    static constexpr size_t kChunkSize = 1024;
    std::vector<std::unique_ptr<Hypothesis<StateT>[]>> chunks_;
    size_t current_chunk_used_ = kChunkSize;
    std::vector<Hypothesis<StateT>*> freelist_;
  };

  template <typename StateT = NoState>
  using Agenda =
      std::priority_queue<Hypothesis<StateT>*, std::vector<Hypothesis<StateT>*>,
                          HypothesisCompare<StateT>>;
  static bool IsReachableFromBos(const LatticeT& lattice, const NodeT* node) {
    return node == lattice.bos_node() || node->prev != nullptr;
  }

  static void FindBestPredecessor(const LatticeT& lattice, NodeT* rnode,
                                  ScorerRef scorer) {
    rnode->prev = nullptr;
    if (!lattice.IsNodeAllowed(rnode)) return;

    // Find the best predecessor for this node.
    float best_score = 0.0;
    NodeT* best_node = nullptr;
    for (NodeT* lnode : lattice.prev_nodes(rnode)) {
      if (!lattice.IsNodeAllowed(lnode) || !IsReachableFromBos(lattice, lnode))
        continue;

      const float score = lnode->backtrace_score + scorer(*lnode, *rnode);
      if (best_node == nullptr || score > best_score) {
        best_score = score;
        best_node = lnode;
      }
    }

    // If no valid predecessor was found, this node is unreachable. We
    // signal this by leaving the prev pointer null.
    if (best_node != nullptr) {
      rnode->prev = best_node;
      rnode->backtrace_score = best_score;
    }
  }

  Scorer scorer_;
};

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_TEXT_LATTICE_VITERBI_DECODER_H_
