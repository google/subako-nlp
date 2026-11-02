# Text Lattice

A library for working with text lattices that represent a search space on a
Unicode string.

A text lattice is a directed acyclic graph where each node covers a subspan of
the string, identified by a `[begin, end)` pair of Unicode code point indices.
Lattice nodes can store arbitrary data.

By default, the lattice is fully connected, i.e. pairs of nodes where
`lnode.end == rnode.begin` are considered to have an edge between them. Edge
constraints can be added via the `add_constraint(lnode, rnode)` method, which
limits the edges to only the ones that have been added explicitly via
`add_constraint`.

The library provides the following features.

1.  Generic (templated) Lattice and Node types allow for storing any data in the
    lattice.
2.  Iterators and algorithms:
    1.  Bidirectional iterators over node and code point ranges.
    2.  Bidirectional mapping between code point and UTF-8 byte indices (via
        `subako_nlp/unicode/unicode_string.h`).
    3.  Viterbi search to find the "best" path(s) in the lattice, including
        N-best search, where edges or nodes are scored by a custom
        (user-provided) scoring function.
    4.  Cut point (aka articulation point) search.
3.  Generic slab allocator (`subako_nlp/mallocator`) allocates nodes and any
    other data.
