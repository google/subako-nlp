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

function cleanState<T extends object>(init: () => T): T {
  const state = {} as T;
  beforeEach(() => {
    Object.assign(state, init());
  });
  return state;
}

function safeScript(strings: TemplateStringsArray): string {
  return strings.join('');
}

function setScriptTextContent(el: HTMLScriptElement, text: string): void {
  el.textContent = text;
}

import {
  assignTracks,
  calculateColumnWidths,
  computeBoundaryGaps,
  computeCutPoints,
  computeEdgeLabelVisualWidth,
  computeUnreachableEdges,
  computeUnreachableNodes,
  FONTS,
  groupIntoGraphemeClusters,
  LatticeData,
  splitIntoLines,
  SubakoNlpTextLattice,
  TextMeasurer,
  toCodePoints,
} from './subako-nlp-text-lattice';
import {
  FOREIGN_TO_KANA_GOOGLE_LATTICE_DATA,
  MECARI_TOKYO_LATTICE_DATA,
} from './testdata/testdata';

describe('SubakoNlpTextLattice Algorithms', () => {
  describe('computeUnreachableNodes', () => {
    it('returns empty set when no nodes exist', () => {
      const unreachable = computeUnreachableNodes([], [], 0);
      expect(unreachable.size).toBe(0);
    });

    it('identifies all nodes as reachable when full path exists', () => {
      // Text "abc" (length 3), nodes: 0->1, 1->2, 2->3
      const nodes = [
        {begin: 0, end: 1, label: 'a'},
        {begin: 1, end: 2, label: 'b'},
        {begin: 2, end: 3, label: 'c'},
      ];
      const edges = [
        {from: 0, to: 1},
        {from: 1, to: 2},
      ];
      const unreachable = computeUnreachableNodes(nodes, edges, 3);
      expect(unreachable.size).toBe(0);
    });

    it('identifies nodes disconnected from BOS as unreachable', () => {
      // Node 0 starts at 1 (not BOS=0), node 1 ends at 3 (EOS)
      const nodes = [
        {begin: 1, end: 2, label: 'b'},
        {begin: 2, end: 3, label: 'c'},
      ];
      const edges = [{from: 0, to: 1}];
      const unreachable = computeUnreachableNodes(nodes, edges, 3);
      // Both nodes cannot be reached from BOS
      expect(unreachable.has(0)).toBe(true);
      expect(unreachable.has(1)).toBe(true);
    });

    it('identifies nodes that cannot reach EOS as unreachable', () => {
      // Node 0 starts at 0, node 1 ends at 2 (not EOS=3) with no outbound edge
      const nodes = [
        {begin: 0, end: 1, label: 'a'},
        {begin: 1, end: 2, label: 'b'},
      ];
      const edges = [{from: 0, to: 1}];
      const unreachable = computeUnreachableNodes(nodes, edges, 3);
      // Both nodes lead to a dead end before reaching EOS
      expect(unreachable.has(0)).toBe(true);
      expect(unreachable.has(1)).toBe(true);
    });

    it('identifies island nodes as unreachable', () => {
      // Path 0->1 spans 0 to 3. Node 2 is isolated at [1, 2).
      const nodes = [
        {begin: 0, end: 2, label: 'ab'},
        {begin: 2, end: 3, label: 'c'},
        {begin: 1, end: 2, label: 'island'},
      ];
      const edges = [{from: 0, to: 1}];
      const unreachable = computeUnreachableNodes(nodes, edges, 3);
      expect(unreachable.has(0)).toBe(false);
      expect(unreachable.has(1)).toBe(false);
      expect(unreachable.has(2)).toBe(true);
    });

    it('computes reachability correctly with fullyConnected=true', () => {
      const nodes = [
        {begin: 0, end: 2, label: 'ab'},
        {begin: 2, end: 3, label: 'c'},
      ];
      // No explicit edges, but fullyConnected=true implies edge from 0 to 1
      const unreachable = computeUnreachableNodes(nodes, [], 3, true);
      expect(unreachable.size).toBe(0);
    });
  });

  describe('computeUnreachableEdges', () => {
    it('marks edges leading into unreachable nodes', () => {
      const edges = [
        {from: 0, to: 1},
        {from: 1, to: 2},
      ];
      const unreachableNodes = new Set([2]);
      const unreachableEdges = computeUnreachableEdges(edges, unreachableNodes);
      expect(unreachableEdges.has(0)).toBe(false);
      expect(unreachableEdges.has(1)).toBe(true);
    });

    it('does not mark edge leading out of unreachable node into reachable node', () => {
      const edges = [{from: 0, to: 1}];
      const unreachableNodes = new Set([0]);
      const unreachableEdges = computeUnreachableEdges(edges, unreachableNodes);
      expect(unreachableEdges.has(0)).toBe(false);
    });
  });

  describe('computeCutPoints', () => {
    it('handles empty lattice', () => {
      const cutPoints = computeCutPoints([], [], 0);
      expect(cutPoints).toEqual([0]);
    });

    it('finds cut points with non-overlapping nodes (abc)', () => {
      const nodes = [
        {begin: 0, end: 1, label: 'a'},
        {begin: 1, end: 2, label: 'b'},
        {begin: 2, end: 3, label: 'c'},
      ];
      const edges = [
        {from: 0, to: 1},
        {from: 1, to: 2},
      ];
      const cutPoints = computeCutPoints(nodes, edges, 3, true);
      expect(cutPoints).toEqual([0, 1, 2, 3]);
    });

    it('finds cut points with multi-character nodes', () => {
      const nodes = [
        {begin: 0, end: 2, label: 'ab'},
        {begin: 2, end: 3, label: 'c'},
      ];
      const cutPoints = computeCutPoints(nodes, [], 3, true);
      expect(cutPoints).toEqual([0, 2, 3]);
    });

    it('skips positions internal to overlapping nodes', () => {
      // Overlapping: [0, 1], [1, 2], [0, 2], [2, 3]
      const nodes = [
        {begin: 0, end: 1, label: 'a'},
        {begin: 1, end: 2, label: 'b'},
        {begin: 0, end: 2, label: 'ab'},
        {begin: 2, end: 3, label: 'c'},
      ];
      const cutPoints = computeCutPoints(nodes, [], 3, true);
      expect(cutPoints).toEqual([0, 2, 3]);
    });

    it('ignores unreachable nodes when computing cut points', () => {
      // Path: [0, 2] and [2, 4]. Unreachable: [1, 3]
      const nodes = [
        {begin: 0, end: 2, label: 'ab'},
        {begin: 2, end: 4, label: 'cd'},
        {begin: 1, end: 3, label: 'unreachable'},
      ];
      const unreachableNodes = new Set([2]);
      const cutPoints = computeCutPoints(nodes, [], 4, true, unreachableNodes);
      expect(cutPoints).toEqual([0, 2, 4]);
    });

    it('computes cut points for "google" with fullyConnected: false as [0, 1, 5, 6]', () => {
      const cutPoints = computeCutPoints(
        FOREIGN_TO_KANA_GOOGLE_LATTICE_DATA.nodes,
        FOREIGN_TO_KANA_GOOGLE_LATTICE_DATA.edges ?? [],
        toCodePoints(FOREIGN_TO_KANA_GOOGLE_LATTICE_DATA.lattice.text).length,
        false,
      );
      expect(cutPoints).toEqual([0, 1, 5, 6]);
    });
  });

  describe('assignTracks', () => {
    it('places non-overlapping nodes on track 0', () => {
      const nodes = [
        {begin: 0, end: 2},
        {begin: 2, end: 4},
      ];
      const tracks = assignTracks(nodes);
      expect(tracks.length).toBe(1);
      expect(tracks[0].length).toBe(2);
    });

    it('places overlapping nodes on separate tracks', () => {
      const nodes = [
        {begin: 0, end: 2},
        {begin: 1, end: 3},
      ];
      const tracks = assignTracks(nodes);
      expect(tracks.length).toBe(2);
      expect(tracks[0].length).toBe(1);
      expect(tracks[1].length).toBe(1);
    });
  });

  describe('splitIntoLines', () => {
    it('splits text by newlines and assigns nodes', () => {
      const data: LatticeData = {
        lattice: {text: 'hello\nworld'},
        nodes: [
          {begin: 0, end: 5, label: 'hello'},
          {begin: 6, end: 11, label: 'world'},
        ],
      };
      const lines = splitIntoLines(data);
      expect(lines.length).toBe(2);
      expect(lines[0].text).toBe('hello');
      expect(lines[0].nodes.length).toBe(1);
      expect(lines[0].nodes[0].localBegin).toBe(0);
      expect(lines[0].nodes[0].localEnd).toBe(5);

      expect(lines[1].text).toBe('world');
      expect(lines[1].nodes.length).toBe(1);
      expect(lines[1].nodes[0].localBegin).toBe(0);
      expect(lines[1].nodes[0].localEnd).toBe(5);
    });

    it('correctly handles CRLF (\\r\\n) line endings without code point offset skew', () => {
      const data: LatticeData = {
        lattice: {text: 'hello\r\nworld'},
        nodes: [
          {begin: 0, end: 5, label: 'hello'},
          {begin: 7, end: 12, label: 'world'},
        ],
      };
      const lines = splitIntoLines(data);
      expect(lines.length).toBe(2);
      expect(lines[0].text).toBe('hello');
      expect(lines[0].globalStart).toBe(0);
      expect(lines[0].globalEnd).toBe(5);
      expect(lines[0].nodes[0].localBegin).toBe(0);
      expect(lines[0].nodes[0].localEnd).toBe(5);

      expect(lines[1].text).toBe('world');
      expect(lines[1].globalStart).toBe(7);
      expect(lines[1].globalEnd).toBe(12);
      expect(lines[1].nodes.length).toBe(1);
      expect(lines[1].nodes[0].localBegin).toBe(0);
      expect(lines[1].nodes[0].localEnd).toBe(5);
    });

    it('clamps nodes that exceed line boundary without causing out of bounds', () => {
      const data: LatticeData = {
        lattice: {text: 'hello\nworld'},
        nodes: [{begin: 0, end: 99, label: 'overflow'}],
      };
      const lines = splitIntoLines(data);
      expect(lines[0].nodes[0].localBegin).toBe(0);
      expect(lines[0].nodes[0].localEnd).toBe(5);
    });

    it('handles empty lines correctly', () => {
      const data: LatticeData = {
        lattice: {text: 'line1\n\nline3'},
        nodes: [],
      };
      const lines = splitIntoLines(data);
      expect(lines.length).toBe(3);
      expect(lines[0].text).toBe('line1');
      expect(lines[1].text).toBe('');
      expect(lines[2].text).toBe('line3');
    });

    it('correctly partitions nodes and edges on multiline Mecari lattice for "今日\\n明日"', () => {
      // In Mecari:
      // text is "今日\n明日" (length 5 code points: 今=0, 日=1, \n=2, 明=3, 日=4)
      // Node 0: "今日" [0, 2)
      // Node 1: "明日" [2, 5) (Mecari includes \n as leading whitespace so begin=2)
      // Node 2: "日" [4, 5)
      // Best path edge: 0 -> 1 (今日 -> 明日)
      const data: LatticeData = {
        lattice: {text: '今日\n明日', fullyConnected: true},
        nodes: [
          {begin: 0, end: 2, label: '今日', cssClasses: ['selected']},
          {begin: 2, end: 5, label: '明日', cssClasses: ['selected']},
          {begin: 4, end: 5, label: '日'},
        ],
        edges: [{from: 0, to: 1, cssClasses: ['selected']}],
      };
      const lines = splitIntoLines(data);
      expect(lines.length).toBe(2);
      expect(lines[0].text).toBe('今日');
      expect(lines[0].globalStart).toBe(0);
      expect(lines[0].globalEnd).toBe(2);

      expect(lines[1].text).toBe('明日');
      expect(lines[1].globalStart).toBe(3);
      expect(lines[1].globalEnd).toBe(5);

      // Line 0 contains "今日" [0, 2) and does NOT contain "明日"
      expect(lines[0].nodes.length).toBe(1);
      expect(lines[0].nodes[0].node.label).toBe('今日');
      expect(lines[0].nodes[0].localBegin).toBe(0);
      expect(lines[0].nodes[0].localEnd).toBe(2);

      // Line 1 contains "明日" [0, 2) and "日" [1, 2)
      expect(lines[1].nodes.length).toBe(2);
      expect(lines[1].nodes[0].node.label).toBe('明日');
      expect(lines[1].nodes[0].localBegin).toBe(0);
      expect(lines[1].nodes[0].localEnd).toBe(2);
      expect(lines[1].nodes[1].node.label).toBe('日');
      expect(lines[1].nodes[1].localBegin).toBe(1);
      expect(lines[1].nodes[1].localEnd).toBe(2);

      // Cross-line edges are not placed in either line
      expect(lines[0].edges.length).toBe(0);
      expect(lines[1].edges.length).toBe(0);
    });
  });

  describe('computeBoundaryGaps', () => {
    it('returns base gap for all boundaries when no edges have labels', () => {
      const nodes = [
        {begin: 0, end: 1, label: 'A'},
        {begin: 1, end: 2, label: 'B'},
      ];
      const gaps = computeBoundaryGaps(2, nodes, [{from: 0, to: 1}], 36);
      expect(gaps).toEqual([36, 36, 36]);
    });

    it('allocates expanded gap for boundary with labeled edge and propagates to endpoint boundaries', () => {
      const nodes = [
        {begin: 0, end: 1, label: 'A'},
        {begin: 1, end: 2, label: 'B'},
      ];
      const gaps = computeBoundaryGaps(
        2,
        nodes,
        [{from: 0, to: 1, label: 'long-label'}],
        36,
      );
      expect(gaps[1]).toBeGreaterThan(36);
      expect(gaps[0]).toBe(gaps[1]);
      expect(gaps[2]).toBe(gaps[1]);
    });

    it('propagates boundary gaps to endpoints for centering without affecting independent inner boundaries', () => {
      const nodes = [
        {begin: 1, end: 2, label: 'B'},
        {begin: 2, end: 3, label: 'C'},
      ];
      const gaps = computeBoundaryGaps(
        3,
        nodes,
        [{from: 0, to: 1, label: 'long-label'}],
        36,
      );
      expect(gaps[2]).toBeGreaterThan(36);
      expect(gaps[0]).toBe(36);
      expect(gaps[1]).toBe(36);
      expect(gaps[3]).toBe(gaps[2]);
    });

    it('scales gap by crossing edge density', () => {
      const nodes = [
        {begin: 0, end: 1, label: 'A'},
        {begin: 1, end: 2, label: 'B'},
      ];
      const edges = Array.from({length: 10}, () => ({from: 0, to: 1}));
      const gaps = computeBoundaryGaps(2, nodes, edges);
      expect(gaps[1]).toBe(47);
    });
  });

  describe('calculateColumnWidths', () => {
    it('allocates extra width for long node labels', () => {
      const codePoints = ['a', 'b'];
      const nodes = [{begin: 0, end: 1, label: 'VeryLongLabel'}];
      const widths = calculateColumnWidths(codePoints, nodes, 30);
      expect(widths[0]).toBeGreaterThan(30);
      expect(widths[1]).toBe(30);
    });

    it('allocates extra width for boundaries with labeled edges', () => {
      const codePoints = ['a', 'b'];
      const nodes = [
        {begin: 0, end: 1, label: 'A'},
        {begin: 1, end: 2, label: 'B'},
      ];
      const widthsWithoutLabel = calculateColumnWidths(codePoints, nodes, 30);
      const widthsWithLabel = calculateColumnWidths(codePoints, nodes, 30, 32, [
        {from: 0, to: 1, label: 'transition-path-label'},
      ]);
      expect(widthsWithLabel[0] + widthsWithLabel[1]).toBeGreaterThan(
        widthsWithoutLabel[0] + widthsWithoutLabel[1],
      );
    });

    it('calculates grapheme cluster width for complex emoji (👨‍👩‍👧‍👦, 👍🏽) without ballooning', () => {
      // Complex emoji with 7 code points: 👨‍👩‍👧‍👦
      const emojiFamily = toCodePoints('👨‍👩‍👧‍👦');
      expect(emojiFamily.length).toBe(7);
      const widthsFamily = calculateColumnWidths(emojiFamily, [], 40);
      expect(widthsFamily.length).toBe(7);
      const totalFamilyWidth = widthsFamily.reduce((sum, w) => sum + w, 0);

      // Verify it does NOT allocate 7 * 40 = 280px, but a reasonable width (~40-44px)
      expect(totalFamilyWidth).not.toBe(280);
      expect(totalFamilyWidth).toBeLessThanOrEqual(44);
      expect(totalFamilyWidth).toBeGreaterThanOrEqual(40);

      // Emoji with skin tone modifier: 👍🏽 (2 code points)
      const emojiThumb = toCodePoints('👍🏽');
      expect(emojiThumb.length).toBe(2);
      const widthsThumb = calculateColumnWidths(emojiThumb, [], 40);
      expect(widthsThumb.length).toBe(2);
      const totalThumbWidth = widthsThumb.reduce((sum, w) => sum + w, 0);
      expect(totalThumbWidth).not.toBe(80);
      expect(totalThumbWidth).toBeLessThanOrEqual(44);
      expect(totalThumbWidth).toBeGreaterThanOrEqual(40);
    });

    it('calculates compact column widths for Thai combining clusters (ที่, ผู้)', () => {
      // ที่ = ท + ี + ่ (3 code points)
      const thaiThi = toCodePoints('ที่');
      expect(thaiThi.length).toBe(3);
      const widthsThi = calculateColumnWidths(thaiThi, [], 40);
      expect(widthsThi.length).toBe(3);
      const totalThiWidth = widthsThi.reduce((sum, w) => sum + w, 0);
      expect(totalThiWidth).toBeLessThanOrEqual(44);
      expect(totalThiWidth).toBeGreaterThanOrEqual(40);

      // ผู้ = ผ + ู + ้ (or ผ + ู, 2 code points)
      const thaiPhu = toCodePoints('ผู้');
      expect(thaiPhu.length).toBeGreaterThanOrEqual(2);
      const widthsPhu = calculateColumnWidths(thaiPhu, [], 40);
      expect(widthsPhu.length).toBe(thaiPhu.length);
      const totalPhuWidth = widthsPhu.reduce((sum, w) => sum + w, 0);
      expect(totalPhuWidth).toBeLessThanOrEqual(44);
      expect(totalPhuWidth).toBeGreaterThanOrEqual(40);
    });

    it('calculates grapheme-aware widths for Devanagari conjuncts (नमस्ते)', () => {
      // नमस्ते = न + म + स + ् + त + े (6 code points)
      const devanagariNamaste = toCodePoints('नमस्ते');
      expect(devanagariNamaste.length).toBe(6);
      const widths = calculateColumnWidths(devanagariNamaste, [], 40);
      expect(widths.length).toBe(6);
      const totalWidth = widths.reduce((sum, w) => sum + w, 0);
      expect(totalWidth).toBeLessThan(240);
      expect(totalWidth).toBeGreaterThanOrEqual(40 * 3);
    });

    it('measures bold font for selected node labels during column expansion', () => {
      const codePoints = ['a', 'b', 'c'];
      const unselectedNodes = [{begin: 0, end: 1, label: 'LabelTest'}];
      const selectedNodes = [
        {begin: 0, end: 1, label: 'LabelTest', cssClasses: ['selected']},
      ];
      const widthsUnselected = calculateColumnWidths(
        codePoints,
        unselectedNodes,
        30,
      );
      const widthsSelected = calculateColumnWidths(
        codePoints,
        selectedNodes,
        30,
      );
      expect(widthsSelected[0]).toBeGreaterThanOrEqual(widthsUnselected[0]);
    });
  });

  describe('TextMeasurer', () => {
    it('returns a singleton instance', () => {
      const instance1 = TextMeasurer.getInstance();
      const instance2 = TextMeasurer.getInstance();
      expect(instance1).toBe(instance2);
    });

    it('measures text width and caches results in LRU map', () => {
      const w1 = TextMeasurer.measure('Hello World', FONTS.nodeLabel);
      expect(w1).toBeGreaterThan(0);
      const w2 = TextMeasurer.measure('Hello World', FONTS.nodeLabel);
      expect(w2).toBe(w1);
    });

    it('handles empty text', () => {
      expect(TextMeasurer.measure('', FONTS.nodeLabel)).toBe(0);
    });
  });

  describe('groupIntoGraphemeClusters', () => {
    it('segments single characters into individual clusters', () => {
      const clusters = groupIntoGraphemeClusters(['a', 'b', 'c']);
      expect(clusters.length).toBe(3);
      expect(clusters[0]).toEqual({
        text: 'a',
        startIndex: 0,
        codePointCount: 1,
      });
      expect(clusters[1]).toEqual({
        text: 'b',
        startIndex: 1,
        codePointCount: 1,
      });
      expect(clusters[2]).toEqual({
        text: 'c',
        startIndex: 2,
        codePointCount: 1,
      });
    });

    it('groups multi-codepoint emoji into a single cluster', () => {
      const codePoints = toCodePoints('👨‍👩‍👧‍👦');
      expect(codePoints.length).toBe(7);
      const clusters = groupIntoGraphemeClusters(codePoints);
      expect(clusters.length).toBe(1);
      expect(clusters[0].codePointCount).toBe(7);
      expect(clusters[0].text).toBe('👨‍👩‍👧‍👦');
    });

    it('groups emoji with skin tone modifier into a single cluster', () => {
      const codePoints = toCodePoints('👍🏽');
      expect(codePoints.length).toBe(2);
      const clusters = groupIntoGraphemeClusters(codePoints);
      expect(clusters.length).toBe(1);
      expect(clusters[0].codePointCount).toBe(2);
      expect(clusters[0].text).toBe('👍🏽');
    });

    it('groups Thai base consonant with combining vowels and tone marks', () => {
      const codePoints = toCodePoints('ที่');
      expect(codePoints.length).toBe(3);
      const clusters = groupIntoGraphemeClusters(codePoints);
      expect(clusters.length).toBe(1);
      expect(clusters[0].codePointCount).toBe(3);
      expect(clusters[0].text).toBe('ที่');
    });
  });

  describe('toCodePoints', () => {
    it('returns empty array for empty or nullish strings', () => {
      expect(toCodePoints('')).toEqual([]);
      expect(toCodePoints(null as unknown as string)).toEqual([]);
      expect(toCodePoints(undefined as unknown as string)).toEqual([]);
    });

    it('splits ASCII characters into single code points', () => {
      expect(toCodePoints('abc')).toEqual(['a', 'b', 'c']);
      expect(toCodePoints('hello').length).toBe(5);
    });

    it('splits supplementary plane characters and surrogate pairs into 21-bit code points', () => {
      // '𠮷' is U+20BB7 (CJK Ideograph Extension B, surrogate pair: \uD842\uDFB7)
      // '😀' is U+1F600 (Grinning Face emoji, surrogate pair: \uD83D\uDE00)
      // '🚀' is U+1F680 (Rocket emoji, surrogate pair: \uD83D\uDE80)
      const text = '𠮷😀🚀';

      // UTF-16 code unit length is 6 (each supplementary character takes 2 code units)
      expect(text.length).toBe(6);
      // Demonstrates that text.split('') erroneously splits UTF-16 code units
      expect(text.split('').length).toBe(6);
      expect(text.split('')).toEqual([
        '\uD842',
        '\uDFB7',
        '\uD83D',
        '\uDE00',
        '\uD83D',
        '\uDE80',
      ]);

      // toCodePoints correctly returns 3 21-bit Unicode code points
      const cps = toCodePoints(text);
      expect(cps.length).toBe(3);
      expect(cps).toEqual(['𠮷', '😀', '🚀']);
      expect(cps[0].codePointAt(0)).toBe(0x20bb7);
      expect(cps[1].codePointAt(0)).toBe(0x1f600);
      expect(cps[2].codePointAt(0)).toBe(0x1f680);
    });

    it('handles mixed ASCII, BMP, supplementary ideographs, and emojis', () => {
      const mixed = 'A𠮷B😀C🚀';
      expect(mixed.length).toBe(9); // 3 ASCII + 3 * 2 surrogate units
      const cps = toCodePoints(mixed);
      expect(cps.length).toBe(6);
      expect(cps).toEqual(['A', '𠮷', 'B', '😀', 'C', '🚀']);
    });
  });
});

describe('SubakoNlpTextLattice Component', () => {
  const state = cleanState(() => {
    const embed = new SubakoNlpTextLattice();
    return {embed};
  });

  beforeAll(() => {
    jasmine.DEFAULT_TIMEOUT_INTERVAL = 30_000;
  });

  beforeEach(() => {
    document.body.appendChild(state.embed);
  });

  afterEach(() => {
    state.embed.remove();
  });

  it('instantiates custom element properly', () => {
    expect(state.embed instanceof HTMLElement).toBe(true);
    expect(state.embed.tagName.toLowerCase()).toBe('subako-nlp-text-lattice');
    expect(state.embed.shadowRoot).not.toBeNull();
  });

  it('renders SVG visualization when lattice property is set', () => {
    const sampleData: LatticeData = {
      lattice: {text: 'abc', fullyConnected: true},
      nodes: [
        {begin: 0, end: 1, label: 'a'},
        {begin: 1, end: 2, label: 'b'},
        {begin: 2, end: 3, label: 'c'},
      ],
    };
    state.embed.lattice = sampleData;

    const svgs = state.embed.shadowRoot!.querySelectorAll('svg.lattice-svg');
    expect(svgs.length).toBe(1);

    const nodes = state.embed.shadowRoot!.querySelectorAll('.node');
    expect(nodes.length).toBe(3);

    const charCells = state.embed.shadowRoot!.querySelectorAll('.char-cell');
    expect(charCells.length).toBe(3);
  });

  it('renders via data-lattice attribute change callback', () => {
    const sampleData: LatticeData = {
      lattice: {text: 'hi', fullyConnected: true},
      nodes: [
        {begin: 0, end: 1, label: 'h'},
        {begin: 1, end: 2, label: 'i'},
      ],
    };
    state.embed.setAttribute('data-lattice', JSON.stringify(sampleData));

    expect(state.embed.lattice).toEqual(sampleData);
    const nodes = state.embed.shadowRoot!.querySelectorAll('.node');
    expect(nodes.length).toBe(2);
  });

  it('renders via data-lattice attribute on connect', () => {
    const el = document.createElement(
      'subako-nlp-text-lattice',
    ) as SubakoNlpTextLattice;
    const sampleData: LatticeData = {
      lattice: {text: 'hi', fullyConnected: true},
      nodes: [
        {begin: 0, end: 1, label: 'h'},
        {begin: 1, end: 2, label: 'i'},
      ],
    };
    el.setAttribute('data-lattice', JSON.stringify(sampleData));
    document.body.appendChild(el);
    try {
      expect(el.lattice).toEqual(sampleData);
      const nodes = el.shadowRoot!.querySelectorAll('.node');
      expect(nodes.length).toBe(2);
    } finally {
      el.remove();
    }
  });

  it('renders from child script tag with application/json', () => {
    const el = new SubakoNlpTextLattice();
    const script = document.createElement('script');
    script.type = 'application/json';
    setScriptTextContent(
      script,
      safeScript`{"lattice":{"text":"hi","fullyConnected":true},"nodes":[{"begin":0,"end":1,"label":"h"},{"begin":1,"end":2,"label":"i"}]}`,
    );
    el.appendChild(script);

    document.body.appendChild(el);
    try {
      expect(el.lattice).toEqual({
        lattice: {text: 'hi', fullyConnected: true},
        nodes: [
          {begin: 0, end: 1, label: 'h'},
          {begin: 1, end: 2, label: 'i'},
        ],
      });
      const nodes = el.shadowRoot!.querySelectorAll('.node');
      expect(nodes.length).toBe(2);
    } finally {
      el.remove();
    }
  });

  it('renders from child script tag appended after custom element is connected', async () => {
    const el = new SubakoNlpTextLattice();
    document.body.appendChild(el);
    try {
      const script = document.createElement('script');
      script.type = 'application/json';
      setScriptTextContent(
        script,
        safeScript`{"lattice":{"text":"hi","fullyConnected":true},"nodes":[{"begin":0,"end":1,"label":"h"},{"begin":1,"end":2,"label":"i"}]}`,
      );
      el.appendChild(script);

      await new Promise<void>((resolve) => {
        queueMicrotask(resolve);
      });

      expect(el.lattice).toEqual({
        lattice: {text: 'hi', fullyConnected: true},
        nodes: [
          {begin: 0, end: 1, label: 'h'},
          {begin: 1, end: 2, label: 'i'},
        ],
      });
      const nodes = el.shadowRoot!.querySelectorAll('.node');
      expect(nodes.length).toBe(2);
    } finally {
      el.remove();
    }
  });

  it('applies default CSS classes: selected, disallowed, and unreachable', () => {
    const sampleData: LatticeData = {
      lattice: {text: 'abc', fullyConnected: false},
      nodes: [
        {begin: 0, end: 1, label: 'a', cssClasses: ['selected']},
        {begin: 1, end: 2, label: 'b', cssClasses: ['disallowed']},
        {begin: 1, end: 2, label: 'unreach'}, // Unreachable because not connected to BOS/EOS
        {begin: 2, end: 3, label: 'c'},
      ],
      edges: [
        {from: 0, to: 1, cssClasses: ['selected']},
        {from: 1, to: 3},
      ],
    };
    state.embed.lattice = sampleData;

    const nodeEls = state.embed.shadowRoot!.querySelectorAll('.node');
    expect(nodeEls[0].classList.contains('selected')).toBe(true);
    expect(nodeEls[1].classList.contains('disallowed')).toBe(true);
    expect(nodeEls[2].classList.contains('unreachable')).toBe(true);

    const edgeEls = state.embed.shadowRoot!.querySelectorAll('.edge');
    const selectedEdge = Array.from(edgeEls).find((el) =>
      el.classList.contains('selected'),
    );
    expect(selectedEdge).toBeDefined();
  });

  it('does not mark adjacent nodes as unreachable when fullyConnected is true even if edges only contain selected path', () => {
    const sampleData: LatticeData = {
      lattice: {text: 'abc', fullyConnected: true},
      nodes: [
        {begin: 0, end: 1, label: 'a', cssClasses: ['selected']},
        {begin: 0, end: 2, label: 'ab'},
        {begin: 1, end: 2, label: 'b'},
        {begin: 2, end: 3, label: 'c', cssClasses: ['selected']},
      ],
      edges: [
        // Only the selected path edge is explicitly provided!
        {from: 0, to: 3, cssClasses: ['selected']},
      ],
    };
    state.embed.lattice = sampleData;

    const nodeEls = state.embed.shadowRoot!.querySelectorAll('.node');
    expect(nodeEls.length).toBe(4);
    const unreachableNodes =
      state.embed.shadowRoot!.querySelectorAll('.node.unreachable');
    expect(unreachableNodes.length).toBe(0);
  });

  it('correctly renders multiline lattice for Mecari "今日\\n明日"', () => {
    // Exact structure produced by Mecari for "今日\n明日":
    const sampleData: LatticeData = {
      lattice: {text: '今日\n明日', fullyConnected: true},
      nodes: [
        {begin: 0, end: 2, label: '今日', cssClasses: ['selected']},
        {begin: 2, end: 5, label: '明日', cssClasses: ['selected']},
        {begin: 4, end: 5, label: '日'},
      ],
      edges: [{from: 0, to: 1, cssClasses: ['selected']}],
    };
    state.embed.lattice = sampleData;

    // 1. Two separate line visualization containers are created
    const lineWrappers = state.embed.shadowRoot!.querySelectorAll(
      '.line-visualization',
    );
    expect(lineWrappers.length).toBe(2);

    const svgs = state.embed.shadowRoot!.querySelectorAll('svg.lattice-svg');
    expect(svgs.length).toBe(2);

    // 2. Line 0 contains only "今日"
    const line0Nodes = svgs[0].querySelectorAll('.node');
    expect(line0Nodes.length).toBe(1);
    expect(line0Nodes[0].textContent?.trim()).toContain('今日');

    // 3. Line 1 contains "明日" and "日"
    const line1Nodes = svgs[1].querySelectorAll('.node');
    expect(line1Nodes.length).toBe(2);
    expect(line1Nodes[0].textContent?.trim()).toContain('明日');
    expect(line1Nodes[1].textContent?.trim()).toContain('日');

    // 4. "明日" is reached via edge 0->1 and reaches EOS, so it is reachable.
    // "日" has no incoming edge from BOS, so it is unreachable.
    expect(line1Nodes[0].classList.contains('unreachable')).toBe(false);
    expect(line1Nodes[1].classList.contains('unreachable')).toBe(true);

    // 5. Cross-line edges are not drawn intra-line
    const line0Edges = svgs[0].querySelectorAll('.edge');
    expect(line0Edges.length).toBe(0);
    const line1Edges = svgs[1].querySelectorAll('.edge');
    expect(line1Edges.length).toBe(0);
  });

  it('spaces node boxes with horizontal clearance while aligning with text column spans', () => {
    const sampleData: LatticeData = {
      lattice: {text: 'ABC', fullyConnected: true},
      nodes: [
        {begin: 0, end: 2, label: 'AB'},
        {begin: 2, end: 3, label: 'C'},
      ],
    };
    state.embed.lattice = sampleData;

    const nodeRects = state.embed.shadowRoot!.querySelectorAll(
      '.node rect.node-box',
    );
    const node1X = Number(nodeRects[0].getAttribute('x'));
    const node1W = Number(nodeRects[0].getAttribute('width'));
    const node2X = Number(nodeRects[1].getAttribute('x'));

    // Node 1 right edge and Node 2 left edge have positive clearance for edges
    const gap = node2X - (node1X + node1W);
    expect(gap).toBeGreaterThan(10);

    // Separators exist strictly at node boundaries (0, 2, 3), so ticks.length === 3
    const boundary = (node1X + node1W + node2X) / 2;
    const ticks = state.embed.shadowRoot!.querySelectorAll('.grid-tick');
    expect(ticks.length).toBe(3);
    const tickAtBoundary2X = Number(ticks[1].getAttribute('x1'));
    expect(boundary).toBeCloseTo(tickAtBoundary2X, 1);
  });

  it('provides clean straight horizontal edges for adjacent same-track nodes', () => {
    const sampleData: LatticeData = {
      lattice: {text: 'ABC', fullyConnected: true},
      nodes: [
        {begin: 0, end: 1, label: 'A'},
        {begin: 1, end: 2, label: 'B'},
      ],
      edges: [{from: 0, to: 1}],
    };
    state.embed.lattice = sampleData;

    const edgePath = state.embed.shadowRoot!.querySelector(
      '.edge path.edge-path',
    )!;
    const d = edgePath.getAttribute('d')!;
    // Must be straight horizontal arrow from srcRight to dstLeft
    expect(d).toMatch(/^M\s+[\d.]+\s+[\d.]+\s+L\s+[\d.]+\s+[\d.]+$/);
  });

  it('positions edge labels cleanly above horizontal edges without intersecting the edge line or overlapping node boxes', () => {
    const sampleData: LatticeData = {
      lattice: {text: 'ABC', fullyConnected: false, showEdgeLabels: 'always'},
      nodes: [
        {begin: 0, end: 1, label: 'A'},
        {begin: 1, end: 2, label: 'B'},
      ],
      edges: [{from: 0, to: 1, label: 'label'}],
    };
    state.embed.lattice = sampleData;

    const nodeRects = state.embed.shadowRoot!.querySelectorAll(
      '.node rect.node-box',
    );
    const node0X = Number(nodeRects[0].getAttribute('x'));
    const node0W = Number(nodeRects[0].getAttribute('width'));
    const node0Right = node0X + node0W;
    const node1Left = Number(nodeRects[1].getAttribute('x'));

    const badge = state.embed.shadowRoot!.querySelector(
      '.edge-label-group rect.edge-label-badge',
    )!;
    const badgeX = Number(badge.getAttribute('x'));
    const badgeY = Number(badge.getAttribute('y'));
    const badgeW = Number(badge.getAttribute('width'));
    const badgeH = Number(badge.getAttribute('height'));

    // Badge fits between the two nodes without overlapping their boxes
    expect(badgeX).toBeGreaterThanOrEqual(node0Right);
    expect(badgeX + badgeW).toBeLessThanOrEqual(node1Left);

    // Badge floats cleanly above the horizontal edge line without intersection
    const edgePath = state.embed.shadowRoot!.querySelector(
      '.edge path.edge-path',
    )!;
    const d = edgePath.getAttribute('d')!;
    const match = d.match(/^M\s+[\d.]+\s+([\d.]+)\s+L/);
    expect(match).not.toBeNull();
    const edgeY = Number(match![1]);
    expect(badgeY + badgeH).toBeLessThan(edgeY);
  });

  it('offsets cross-track edge labels away from the curve to avoid intersection', () => {
    const sampleData: LatticeData = {
      lattice: {text: 'ABCD', fullyConnected: false, showEdgeLabels: 'always'},
      nodes: [
        {begin: 0, end: 4, label: 'ABCD'}, // Track 0
        {begin: 0, end: 2, label: 'AB'}, // Track 1
        {begin: 2, end: 4, label: 'CD'}, // Track 1
      ],
      edges: [{from: 1, to: 0, label: 'cross'}], // Track 1 to Track 0
    };
    state.embed.lattice = sampleData;

    const badge = state.embed.shadowRoot!.querySelector(
      '.edge-label-group rect.edge-label-badge',
    )!;
    const badgeX = Number(badge.getAttribute('x'));
    const badgeW = Number(badge.getAttribute('width'));
    const labelMidX = badgeX + badgeW / 2;

    const edgePath = state.embed.shadowRoot!.querySelector(
      '.edge path.edge-path',
    )!;
    const d = edgePath.getAttribute('d')!;
    const match = d.match(
      /^M\s+([\d.-]+)\s+([\d.-]+)\s+C\s+[\d.-]+\s+[\d.-]+,\s+[\d.-]+\s+[\d.-]+,\s+([\d.-]+)\s+([\d.-]+)$/,
    );
    expect(match).not.toBeNull();
    const srcX = Number(match![1]);
    const dstX = Number(match![3]);
    const curveMidX = (srcX + dstX) / 2;

    // Label midpoint is offset from the curve midpoint to avoid intersection
    expect(Math.abs(labelMidX - curveMidX)).toBeGreaterThan(5);
  });

  it('synchronizes highlighting between hovered node and text header characters', () => {
    const sampleData: LatticeData = {
      lattice: {text: 'ABC', fullyConnected: false},
      nodes: [
        {begin: 0, end: 2, label: 'AB'},
        {begin: 2, end: 3, label: 'C'},
      ],
    };
    state.embed.lattice = sampleData;

    const nodeEls = state.embed.shadowRoot!.querySelectorAll('.node');
    const textSegments = state.embed.shadowRoot!.querySelectorAll('.char-cell');
    expect(textSegments.length).toBe(2);

    // Hover node 0 (span [0, 2))
    nodeEls[0].dispatchEvent(new Event('pointerenter'));
    expect(nodeEls[0].classList.contains('highlighted')).toBe(true);
    expect(textSegments[0].classList.contains('highlighted')).toBe(true);
    expect(textSegments[1].classList.contains('highlighted')).toBe(false);

    // Leave node 0
    nodeEls[0].dispatchEvent(new Event('pointerleave'));
    expect(nodeEls[0].classList.contains('highlighted')).toBe(false);
    expect(textSegments[0].classList.contains('highlighted')).toBe(false);
    expect(textSegments[1].classList.contains('highlighted')).toBe(false);
  });

  it('synchronizes highlighting when hovering text segment in text header', () => {
    const sampleData: LatticeData = {
      lattice: {text: 'ABC', fullyConnected: false},
      nodes: [
        {begin: 0, end: 2, label: 'AB'},
        {begin: 2, end: 3, label: 'C'},
      ],
    };
    state.embed.lattice = sampleData;

    const nodeEls = state.embed.shadowRoot!.querySelectorAll('.node');
    const textSegments = state.embed.shadowRoot!.querySelectorAll('.char-cell');

    // Hover text segment 0 ('AB')
    textSegments[0].dispatchEvent(new Event('pointerenter'));
    expect(textSegments[0].classList.contains('highlighted')).toBe(true);
    expect(nodeEls[0].classList.contains('highlighted')).toBe(true);
    expect(nodeEls[1].classList.contains('highlighted')).toBe(false);

    // Leave text segment 0
    textSegments[0].dispatchEvent(new Event('pointerleave'));
    expect(textSegments[0].classList.contains('highlighted')).toBe(false);
    expect(nodeEls[0].classList.contains('highlighted')).toBe(false);
  });

  it('highlights edge and connected nodes on hover', () => {
    const sampleData: LatticeData = {
      lattice: {text: 'AB', fullyConnected: false},
      nodes: [
        {begin: 0, end: 1, label: 'A'},
        {begin: 1, end: 2, label: 'B'},
      ],
      edges: [{from: 0, to: 1, label: 'transition'}],
    };
    state.embed.lattice = sampleData;

    const edgeEl = state.embed.shadowRoot!.querySelector(
      '.edge',
    ) as SVGGElement;
    const nodeEls = state.embed.shadowRoot!.querySelectorAll('.node');

    // Trigger pointerenter on edge
    edgeEl.dispatchEvent(new Event('pointerenter'));

    expect(edgeEl.classList.contains('highlighted')).toBe(true);
    expect(nodeEls[0].classList.contains('highlighted')).toBe(true);
    expect(nodeEls[1].classList.contains('highlighted')).toBe(true);

    // Trigger pointerleave on edge
    edgeEl.dispatchEvent(new Event('pointerleave'));

    expect(edgeEl.classList.contains('highlighted')).toBe(false);
    expect(nodeEls[0].classList.contains('highlighted')).toBe(false);
    expect(nodeEls[1].classList.contains('highlighted')).toBe(false);
  });

  it('opens modal dialog when node with modal attribute is clicked', () => {
    const sampleData: LatticeData = {
      lattice: {text: 'Test', fullyConnected: true},
      nodes: [{begin: 0, end: 4, label: 'Test', modal: 'Detailed node info'}],
    };
    state.embed.lattice = sampleData;

    const nodeEl = state.embed.shadowRoot!.querySelector(
      '.node',
    ) as SVGGElement;
    const dialogEl = state.embed.shadowRoot!.querySelector(
      'dialog',
    ) as HTMLDialogElement;

    expect(dialogEl.open).toBe(false);
    nodeEl.dispatchEvent(new MouseEvent('click', {bubbles: true}));
    expect(dialogEl.open).toBe(true);

    const bodyEl = state.embed.shadowRoot!.querySelector('.modal-body')!;
    expect(bodyEl.textContent).toBe('Detailed node info');
  });

  it('renders multi-line lattice with separate visualization per line', () => {
    const sampleData: LatticeData = {
      lattice: {text: 'Line One\nLine Two', fullyConnected: true},
      nodes: [
        {begin: 0, end: 4, label: 'Line'},
        {begin: 5, end: 8, label: 'One'},
        {begin: 9, end: 13, label: 'Line'},
        {begin: 14, end: 17, label: 'Two'},
      ],
    };
    state.embed.lattice = sampleData;

    const lineVisualizations = state.embed.shadowRoot!.querySelectorAll(
      '.line-visualization',
    );
    expect(lineVisualizations.length).toBe(2);

    const svgs = state.embed.shadowRoot!.querySelectorAll('svg.lattice-svg');
    expect(svgs.length).toBe(2);
    const line1Chars = Array.from(
      svgs[0].querySelectorAll('.char-cell text'),
      (t) => t.textContent,
    ).join('');
    expect(line1Chars).toBe('Line One');
    const line2Chars = Array.from(
      svgs[1].querySelectorAll('.char-cell text'),
      (t) => t.textContent,
    ).join('');
    expect(line2Chars).toBe('Line Two');
  });

  it('allows opening modal multiple times without throwing InvalidStateError', () => {
    const sampleData: LatticeData = {
      lattice: {text: 'Test', fullyConnected: true},
      nodes: [
        {begin: 0, end: 2, label: 'A', modal: 'Info A'},
        {begin: 2, end: 4, label: 'B', modal: 'Info B'},
      ],
    };
    state.embed.lattice = sampleData;

    const nodeEls = state.embed.shadowRoot!.querySelectorAll('.node');
    const dialogEl = state.embed.shadowRoot!.querySelector(
      'dialog',
    ) as HTMLDialogElement;

    // Open first modal
    nodeEls[0].dispatchEvent(new MouseEvent('click', {bubbles: true}));
    expect(dialogEl.open).toBe(true);
    expect(
      state.embed.shadowRoot!.querySelector('.modal-body')!.textContent,
    ).toBe('Info A');

    // Click second node directly while modal is still open
    expect(() => {
      nodeEls[1].dispatchEvent(new MouseEvent('click', {bubbles: true}));
    }).not.toThrow();
    expect(dialogEl.open).toBe(true);
    expect(
      state.embed.shadowRoot!.querySelector('.modal-body')!.textContent,
    ).toBe('Info B');
  });

  it('does not overwrite property lattice with stale attribute on connection', () => {
    const el = document.createElement(
      'subako-nlp-text-lattice',
    ) as SubakoNlpTextLattice;
    const initialData: LatticeData = {
      lattice: {text: 'initial', fullyConnected: true},
      nodes: [{begin: 0, end: 7, label: 'initial'}],
    };
    const updatedData: LatticeData = {
      lattice: {text: 'updated', fullyConnected: true},
      nodes: [{begin: 0, end: 7, label: 'updated'}],
    };

    el.setAttribute('data-lattice', JSON.stringify(initialData));
    el.lattice = updatedData;
    document.body.appendChild(el);

    expect(el.lattice).toEqual(updatedData);
    const chars = Array.from(
      el.shadowRoot!.querySelectorAll('.char-cell text'),
      (t) => t.textContent,
    ).join('');
    expect(chars).toBe('updated');
    el.remove();
  });

  it('handles Unicode surrogate pairs and astral planes properly with edge clearance', () => {
    const sampleData: LatticeData = {
      lattice: {text: '😀🎉🌟', fullyConnected: true},
      nodes: [
        {begin: 0, end: 1, label: 'face'},
        {begin: 1, end: 3, label: 'party-star'},
      ],
    };
    state.embed.lattice = sampleData;

    const nodeRects = state.embed.shadowRoot!.querySelectorAll(
      '.node rect.node-box',
    );
    expect(nodeRects.length).toBe(2);
    const n1X = Number(nodeRects[0].getAttribute('x'));
    const n1W = Number(nodeRects[0].getAttribute('width'));
    const n2X = Number(nodeRects[1].getAttribute('x'));
    const gap = n2X - (n1X + n1W);
    expect(gap).toBeGreaterThan(10);
  });

  it('focuses edge on pointerdown', () => {
    const sampleData: LatticeData = {
      lattice: {text: 'AB', fullyConnected: false},
      nodes: [
        {begin: 0, end: 1, label: 'A'},
        {begin: 1, end: 2, label: 'B'},
      ],
      edges: [{from: 0, to: 1}],
    };
    state.embed.lattice = sampleData;

    const edgeEl = state.embed.shadowRoot!.querySelector(
      '.edge',
    ) as SVGGElement;
    spyOn(edgeEl, 'focus').and.callThrough();

    edgeEl.dispatchEvent(new Event('pointerdown'));
    expect(edgeEl.focus).toHaveBeenCalled();
  });

  it('renders realistic foreign_to_kana lattice for "google" with edge weights and romaji/scores', async () => {
    state.embed.lattice = {
      ...FOREIGN_TO_KANA_GOOGLE_LATTICE_DATA,
      lattice: {
        ...FOREIGN_TO_KANA_GOOGLE_LATTICE_DATA.lattice,
        showEdgeLabels: 'always',
      },
    };

    const nodes = state.embed.shadowRoot!.querySelectorAll('.node');
    expect(nodes.length).toBe(80);

    const selectedNodes =
      state.embed.shadowRoot!.querySelectorAll('.node.selected');
    expect(selectedNodes.length).toBe(5);

    const selectedEdges =
      state.embed.shadowRoot!.querySelectorAll('.edge.selected');
    expect(selectedEdges.length).toBe(4);

    // Edge weight labels are visible because showEdgeLabels is 'always'
    const edgeLabels =
      state.embed.shadowRoot!.querySelectorAll('.edge-label-text');
    expect(edgeLabels.length).toBeGreaterThan(0);

    // Verify node labels contain romaji and score separated by newline
    const selectedLabels = Array.from(selectedNodes, (el) => {
      const tspans = el.querySelectorAll('text tspan');
      if (tspans.length > 0) {
        return Array.from(tspans, (t) => t.textContent?.trim() ?? '').join(
          '\n',
        );
      }
      return el.querySelector('text')?.textContent?.trim() ?? '';
    });
    expect(selectedLabels).toEqual([
      'g\n0.23',
      'u-\n0.52',
      'gu\n0.36',
      'r\n0.25',
      'u\n0.27',
    ]);
  });

  it('renders realistic Mecari pronunciation lattice for "東京都に住む" with pronunciation and scores', async () => {
    state.embed.lattice = MECARI_TOKYO_LATTICE_DATA;

    const nodes = state.embed.shadowRoot!.querySelectorAll('.node');
    expect(nodes.length).toBe(21);

    const selectedNodes =
      state.embed.shadowRoot!.querySelectorAll('.node.selected');
    expect(selectedNodes.length).toBe(4);

    const selectedEdges =
      state.embed.shadowRoot!.querySelectorAll('.edge.selected');
    expect(selectedEdges.length).toBe(3);

    const unreachableNodes =
      state.embed.shadowRoot!.querySelectorAll('.node.unreachable');
    expect(unreachableNodes.length).toBe(0);

    // Verify node labels contain pronunciation and score separated by newline
    const selectedLabels = Array.from(selectedNodes, (el) => {
      const tspans = el.querySelectorAll('text tspan');
      if (tspans.length > 0) {
        return Array.from(tspans, (t) => t.textContent?.trim() ?? '').join(
          '\n',
        );
      }
      return el.querySelector('text')?.textContent?.trim() ?? '';
    });
    expect(selectedLabels).toEqual([
      'とーきょー\n-5.69',
      'と\n-2.80',
      'に\n0.00',
      'すむ\n-6.65',
    ]);
  });

  it('renders multi-line node labels with tspans and node-label class', () => {
    const sampleData: LatticeData = {
      lattice: {text: 'test', fullyConnected: true},
      nodes: [{begin: 0, end: 4, label: 'word\n-1.23'}],
    };
    state.embed.lattice = sampleData;

    const nodeLabel =
      state.embed.shadowRoot!.querySelector('.node .node-label');
    expect(nodeLabel).not.toBeNull();
    const tspans = nodeLabel!.querySelectorAll('tspan');
    expect(tspans.length).toBe(2);
    expect(tspans[0].textContent).toBe('word');
    expect(tspans[1].textContent).toBe('-1.23');
    expect(nodeLabel!.textContent?.trim()).toBe('word-1.23');
  });

  it('applies custom nodeBoxStyles to matching node rect.node-box elements', () => {
    const sampleData: LatticeData = {
      lattice: {
        text: 'abc',
        fullyConnected: true,
        nodeBoxStyles: {
          'semiotic': 'fill: #e8f5e9; stroke: #34a853;',
          'annotation-inserted': 'fill: #ffebee; stroke: #ea4335;',
          'unk': 'fill: #fffde7; stroke: #fbbc04;',
        },
      },
      nodes: [
        {begin: 0, end: 1, label: 'a', cssClasses: ['semiotic']},
        {begin: 1, end: 2, label: 'b', cssClasses: ['annotation-inserted']},
        {begin: 2, end: 3, label: 'c', cssClasses: ['unk']},
      ],
    };
    state.embed.lattice = sampleData;

    const semioticNode =
      state.embed.shadowRoot!.querySelector('.node.semiotic');
    expect(semioticNode).not.toBeNull();
    const annotationNode = state.embed.shadowRoot!.querySelector(
      '.node.annotation-inserted',
    );
    expect(annotationNode).not.toBeNull();
    const unkNode = state.embed.shadowRoot!.querySelector('.node.unk');
    expect(unkNode).not.toBeNull();

    const customStyleEl = state.embed.shadowRoot!.querySelector(
      'style.custom-node-box-styles',
    );
    expect(customStyleEl).not.toBeNull();
    expect(customStyleEl!.textContent).toContain(
      '.node.semiotic rect.node-box { fill: #e8f5e9; stroke: #34a853; }',
    );
    expect(customStyleEl!.textContent).toContain(
      '.node.annotation-inserted rect.node-box { fill: #ffebee; stroke: #ea4335; }',
    );
    expect(customStyleEl!.textContent).toContain(
      '.node.unk rect.node-box { fill: #fffde7; stroke: #fbbc04; }',
    );

    const semioticRect = state.embed.shadowRoot!.querySelector(
      '.node.semiotic rect.node-box',
    );
    expect(semioticRect).not.toBeNull();
    const semioticComputed = window.getComputedStyle(semioticRect!);
    expect(semioticComputed.fill).toBe('rgb(232, 245, 233)');
    expect(semioticComputed.stroke).toBe('rgb(52, 168, 83)');

    const annotationRect = state.embed.shadowRoot!.querySelector(
      '.node.annotation-inserted rect.node-box',
    );
    expect(annotationRect).not.toBeNull();
    const annotationComputed = window.getComputedStyle(annotationRect!);
    expect(annotationComputed.fill).toBe('rgb(255, 235, 238)');
    expect(annotationComputed.stroke).toBe('rgb(234, 67, 53)');

    const unkRect = state.embed.shadowRoot!.querySelector(
      '.node.unk rect.node-box',
    );
    expect(unkRect).not.toBeNull();
    const unkComputed = window.getComputedStyle(unkRect!);
    expect(unkComputed.fill).toBe('rgb(255, 253, 231)');
    expect(unkComputed.stroke).toBe('rgb(251, 188, 4)');
  });

  it('preserves disallowed and unreachable styling when node also has a custom nodeBoxStyles class, while allowing custom overrides for disallowed and unreachable', () => {
    const sampleData: LatticeData = {
      lattice: {
        text: 'abc',
        fullyConnected: false,
        nodeBoxStyles: {
          'grammar': 'fill: #ceead6; stroke: #34a853;',
        },
      },
      nodes: [
        {begin: 0, end: 3, label: 'abc', cssClasses: ['disallowed', 'grammar']},
        {begin: 1, end: 2, label: 'b', cssClasses: ['grammar']}, // Unreachable (not connected to BOS/EOS)
      ],
    };
    state.embed.lattice = sampleData;

    const disallowedRect = state.embed.shadowRoot!.querySelector(
      '.node.disallowed.grammar rect.node-box',
    );
    expect(disallowedRect).not.toBeNull();
    const disallowedComputed = window.getComputedStyle(disallowedRect!);
    expect(disallowedComputed.fill).toBe('rgb(252, 232, 230)');
    expect(disallowedComputed.stroke).toBe('rgb(217, 48, 37)');

    const unreachableRect = state.embed.shadowRoot!.querySelector(
      '.node.unreachable.grammar rect.node-box',
    );
    expect(unreachableRect).not.toBeNull();
    const unreachableComputed = window.getComputedStyle(unreachableRect!);
    expect(unreachableComputed.fill).toBe('rgb(248, 249, 250)');
    expect(unreachableComputed.stroke).toBe('rgb(128, 134, 139)');

    // Custom disallowed/unreachable styles override default structural styles
    state.embed.lattice = {
      ...sampleData,
      lattice: {
        ...sampleData.lattice,
        nodeBoxStyles: {
          'grammar': 'fill: #ceead6; stroke: #34a853;',
          'disallowed': 'fill: #ff0000; stroke: #990000;',
          'unreachable': 'fill: #cccccc; stroke: #666666;',
        },
      },
    };
    const customDisallowedRect = state.embed.shadowRoot!.querySelector(
      '.node.disallowed.grammar rect.node-box',
    );
    const customDisallowedComputed = window.getComputedStyle(
      customDisallowedRect!,
    );
    expect(customDisallowedComputed.fill).toBe('rgb(255, 0, 0)');
    expect(customDisallowedComputed.stroke).toBe('rgb(153, 0, 0)');

    const customUnreachableRect = state.embed.shadowRoot!.querySelector(
      '.node.unreachable.grammar rect.node-box',
    );
    const customUnreachableComputed = window.getComputedStyle(
      customUnreachableRect!,
    );
    expect(customUnreachableComputed.fill).toBe('rgb(204, 204, 204)');
    expect(customUnreachableComputed.stroke).toBe('rgb(102, 102, 102)');
  });

  it('dynamically sizes node height for multi-line labels', () => {
    const sampleData: LatticeData = {
      lattice: {text: 'test', fullyConnected: true},
      nodes: [
        {
          begin: 0,
          end: 4,
          label: 'pron\nspelling\nTAG\n-1.23',
        },
      ],
    };
    state.embed.lattice = sampleData;

    const rect = state.embed.shadowRoot!.querySelector(
      '.node rect.node-box',
    ) as SVGRectElement;
    expect(rect).not.toBeNull();
    // 4 lines: Math.max(54, 4 * 16 + 14) = 78
    expect(rect.getAttribute('height')).toBe('78');
  });

  it('renders text header separators strictly at node boundaries preserving cursive segments', () => {
    // In an Arabic text like "سلام عليكم" (10 code points), nodes partition at word boundaries:
    // [0, 4) "سلام", [4, 5) " ", [5, 10) "عليكم"
    const sampleData: LatticeData = {
      lattice: {text: 'سلام عليكم', fullyConnected: false},
      nodes: [
        {begin: 0, end: 4, label: 'salam'},
        {begin: 4, end: 5, label: 'space'},
        {begin: 5, end: 10, label: 'alaykum'},
      ],
    };
    state.embed.lattice = sampleData;

    // Ticks exist ONLY at boundaries 0, 4, 5, 10
    const ticks = state.embed.shadowRoot!.querySelectorAll('.grid-tick');
    expect(ticks.length).toBe(4);

    // Text segments are rendered as cohesive blocks preserving cursive shaping
    const segments = state.embed.shadowRoot!.querySelectorAll('.char-cell');
    expect(segments.length).toBe(3);
    expect(segments[0].querySelector('text')?.textContent).toBe('سلام');
    expect(segments[1].querySelector('text')?.textContent).toBe(' ');
    expect(segments[2].querySelector('text')?.textContent).toBe('عليكم');
  });

  it('computes compact visual text width for edge labels', () => {
    const w123 = computeEdgeLabelVisualWidth('123');
    const wTokyo = computeEdgeLabelVisualWidth('東京');
    expect(w123).toBeGreaterThan(15);
    expect(wTokyo).toBeGreaterThan(w123);
    expect(computeEdgeLabelVisualWidth('')).toBe(0);
  });

  it('renders node boxes with height 54px and 14px font size', () => {
    const sampleData: LatticeData = {
      lattice: {text: 'A', fullyConnected: true},
      nodes: [{begin: 0, end: 1, label: 'A'}],
    };
    state.embed.lattice = sampleData;

    const nodeRect = state.embed.shadowRoot!.querySelector(
      '.node rect.node-box',
    )!;
    expect(nodeRect.getAttribute('height')).toBe('54');
  });

  it('generates cross-track edges with lead-in and lead-out horizontal stubs and no marker-end', () => {
    const sampleData: LatticeData = {
      lattice: {text: 'ABCD', fullyConnected: false},
      nodes: [
        {begin: 0, end: 2, label: 'T0'}, // Track 0
        {begin: 0, end: 2, label: 'T1'}, // Track 1
        {begin: 2, end: 4, label: 'Dst0'}, // Track 0
        {begin: 2, end: 4, label: 'Dst1'}, // Track 1
      ],
      edges: [{from: 0, to: 3}], // T0 (Track 0) -> Dst1 (Track 1)
    };
    state.embed.lattice = sampleData;

    const edgePath = state.embed.shadowRoot!.querySelector(
      '.edge path.edge-path',
    )!;
    const d = edgePath.getAttribute('d')!;
    // M srcRight srcY L stubX_src srcY C c1x srcY, c2x dstY, stubX_dst dstY L dstLeft dstY
    const match = d.match(
      /^M\s+([\d.]+)\s+([\d.]+)\s+L\s+([\d.]+)\s+([\d.]+)\s+C\s+([\d.]+)\s+([\d.]+),\s+([\d.]+)\s+([\d.]+),\s+([\d.]+)\s+([\d.]+)\s+L\s+([\d.]+)\s+([\d.]+)$/,
    );
    expect(match).not.toBeNull();
    // No marker-end attribute
    expect(edgePath.getAttribute('marker-end')).toBeNull();

    // Lead-in stub is horizontal at srcY
    expect(Number(match![2])).toBeCloseTo(Number(match![4]), 2);
    // Lead-out stub is horizontal at dstY
    expect(Number(match![10])).toBeCloseTo(Number(match![12]), 2);
  });

  it('does not render marker arrowheads in svg defs or edge paths', () => {
    const sampleData: LatticeData = {
      lattice: {text: 'AB', fullyConnected: false},
      nodes: [
        {begin: 0, end: 1, label: 'A'},
        {begin: 1, end: 2, label: 'B'},
      ],
      edges: [{from: 0, to: 1}],
    };
    state.embed.lattice = sampleData;

    const markers = state.embed.shadowRoot!.querySelectorAll('marker');
    expect(markers.length).toBe(0);

    const paths = state.embed.shadowRoot!.querySelectorAll('path.edge-path');
    for (const p of paths) {
      expect(p.getAttribute('marker-end')).toBeNull();
    }
  });

  it('highlights incident edges with incident class on node hover and focus', () => {
    const sampleData: LatticeData = {
      lattice: {text: 'ABC', fullyConnected: false},
      nodes: [
        {begin: 0, end: 1, label: 'A'},
        {begin: 1, end: 2, label: 'B'},
        {begin: 2, end: 3, label: 'C'},
      ],
      edges: [
        {from: 0, to: 1}, // Incoming to B
        {from: 1, to: 2}, // Outgoing from B
      ],
    };
    state.embed.lattice = sampleData;

    const nodeEls = state.embed.shadowRoot!.querySelectorAll('.node');
    const edgeEls = state.embed.shadowRoot!.querySelectorAll('.edge');
    expect(edgeEls.length).toBe(2);

    // Hover node B (index 1)
    nodeEls[1].dispatchEvent(new Event('pointerenter'));
    expect(edgeEls[0].classList.contains('incident')).toBe(true);
    expect(edgeEls[1].classList.contains('incident')).toBe(true);

    // Leave node B
    nodeEls[1].dispatchEvent(new Event('pointerleave'));
    expect(edgeEls[0].classList.contains('incident')).toBe(false);
    expect(edgeEls[1].classList.contains('incident')).toBe(false);
  });

  it('distributes outgoing and incoming edge ports vertically along node boundaries', () => {
    const sampleData: LatticeData = {
      lattice: {text: 'ABCD', fullyConnected: false},
      nodes: [
        {begin: 0, end: 2, label: 'T0'}, // Track 0
        {begin: 0, end: 2, label: 'T1'}, // Track 1
        {begin: 0, end: 2, label: 'T2'}, // Track 2
        {begin: 2, end: 4, label: 'Dst0'}, // Track 0
        {begin: 2, end: 4, label: 'Dst1'}, // Track 1
        {begin: 2, end: 4, label: 'Dst2'}, // Track 2
      ],
      edges: [
        {from: 0, to: 3}, // T0 -> Dst0: Track 0 -> Track 0
        {from: 0, to: 4}, // T0 -> Dst1: Track 0 -> Track 1
        {from: 0, to: 5}, // T0 -> Dst2: Track 0 -> Track 2
      ],
    };
    state.embed.lattice = sampleData;

    const edgePaths = state.embed.shadowRoot!.querySelectorAll(
      '.edge path.edge-path',
    );
    expect(edgePaths.length).toBe(3);

    // Extract starting Y coordinates for all 3 outgoing edges
    const startYs: number[] = [];
    for (const p of edgePaths) {
      const match = p.getAttribute('d')!.match(/^M\s+[\d.]+\s+([\d.]+)/);
      expect(match).not.toBeNull();
      startYs.push(Number(match![1]));
    }

    // Outgoing edges to targets on tracks 0, 1, 2 should be sorted top-to-bottom
    expect(startYs[0]).toBeLessThan(startYs[1]);
    expect(startYs[1]).toBeLessThan(startYs[2]);

    // Adjacent same-track edge (0 -> 3) must be strictly horizontal
    const d0 = edgePaths[0].getAttribute('d')!;
    const match0 = d0.match(/^M\s+[\d.]+\s+([\d.]+)\s+L\s+[\d.]+\s+([\d.]+)$/);
    expect(match0).not.toBeNull();
    expect(Number(match0![1])).toBeCloseTo(Number(match0![2]), 2);
  });

  it('applies highway lane separation for cross-track edges based on trackDiff', () => {
    const sampleData: LatticeData = {
      lattice: {text: 'ABCD', fullyConnected: false},
      nodes: [
        {begin: 0, end: 2, label: 'T0'}, // Track 0
        {begin: 0, end: 2, label: 'T1'}, // Track 1
        {begin: 0, end: 2, label: 'T2'}, // Track 2
        {begin: 2, end: 4, label: 'Dst0'}, // Track 0
        {begin: 2, end: 4, label: 'Dst1'}, // Track 1
        {begin: 2, end: 4, label: 'Dst2'}, // Track 2
      ],
      edges: [
        {from: 0, to: 4}, // Track 0 to Track 1 (trackDiff = 1)
        {from: 0, to: 5}, // Track 0 to Track 2 (trackDiff = 2)
      ],
    };
    state.embed.lattice = sampleData;

    const edgePaths = state.embed.shadowRoot!.querySelectorAll(
      '.edge path.edge-path',
    );
    const d1 = edgePaths[0].getAttribute('d')!;
    const d2 = edgePaths[1].getAttribute('d')!;

    // Both should be C curves
    const match1 = d1.match(/C\s+([\d.]+)\s+[\d.]+/);
    const match2 = d2.match(/C\s+([\d.]+)\s+[\d.]+/);
    expect(match1).not.toBeNull();
    expect(match2).not.toBeNull();

    // Larger trackDiff has larger laneBias, pushing c1x further right
    expect(Number(match2![1])).toBeGreaterThan(Number(match1![1]));
  });

  it('scales arch height proportionally with leapSpan for concentric nesting', () => {
    const sampleData: LatticeData = {
      lattice: {text: 'ABCDE', fullyConnected: false},
      nodes: [
        {begin: 0, end: 1, label: 'N0'}, // Track 0
        {begin: 1, end: 2, label: 'N1'}, // Track 0
        {begin: 2, end: 3, label: 'N2'}, // Track 0 (leapSpan = 1 from N0)
        {begin: 3, end: 4, label: 'N3'}, // Track 0 (leapSpan = 2 from N0)
      ],
      edges: [
        {from: 0, to: 2}, // leapSpan 1 -> archHeight = 24
        {from: 0, to: 3}, // leapSpan 2 -> archHeight = 32
      ],
    };
    state.embed.lattice = sampleData;

    const edgePaths = state.embed.shadowRoot!.querySelectorAll(
      '.edge path.edge-path',
    );
    const d1 = edgePaths[0].getAttribute('d')!;
    const d2 = edgePaths[1].getAttribute('d')!;

    const match1 = d1.match(/Q\s+[\d.]+\s+([\d.-]+)/);
    const match2 = d2.match(/Q\s+[\d.]+\s+([\d.-]+)/);
    expect(match1).not.toBeNull();
    expect(match2).not.toBeNull();

    // Arch for leapSpan 2 reaches higher (smaller/more negative Y) than leapSpan 1
    expect(Number(match2![1])).toBeLessThan(Number(match1![1]));
  });

  it('renders compact edge label badge with 18px height', () => {
    const sampleData: LatticeData = {
      lattice: {text: 'AB', fullyConnected: false, showEdgeLabels: 'always'},
      nodes: [
        {begin: 0, end: 1, label: 'A'},
        {begin: 1, end: 2, label: 'B'},
      ],
      edges: [{from: 0, to: 1, label: '1.23'}],
    };
    state.embed.lattice = sampleData;

    const badge = state.embed.shadowRoot!.querySelector(
      '.edge-label-group rect.edge-label-badge',
    )!;
    expect(badge.getAttribute('height')).toBe('18');
    expect(Number(badge.getAttribute('width'))).toBeCloseTo(
      computeEdgeLabelVisualWidth('1.23') + 8,
      1,
    );
  });

  it('renders unselected edges first and selected edges on top, and displays hovered edge in overlay', () => {
    const sampleData: LatticeData = {
      lattice: {text: 'ABC', fullyConnected: false},
      nodes: [
        {begin: 0, end: 1, label: 'A'},
        {begin: 1, end: 2, label: 'B'},
        {begin: 2, end: 3, label: 'C'},
      ],
      edges: [
        {from: 0, to: 1, cssClasses: ['selected']},
        {from: 1, to: 2},
      ],
    };
    state.embed.lattice = sampleData;

    const edgesGroup = state.embed.shadowRoot!.querySelector('.edges-group')!;
    const childEdges = Array.from(edgesGroup.querySelectorAll('.edge'));
    expect(childEdges.length).toBe(2);

    // Unselected edge should be first child, selected edge should be second child
    expect(childEdges[0].classList.contains('selected')).toBe(false);
    expect(childEdges[1].classList.contains('selected')).toBe(true);

    // Each edge includes a transparent hit-area path
    const hitArea = childEdges[0].querySelector('path.edge-hit-area');
    expect(hitArea).not.toBeNull();
    expect(hitArea!.getAttribute('stroke-width')).toBe('14');

    // Hover unselected edge -> edge is NOT re-parented (avoids Chromium LayoutObject destruction)
    childEdges[0].dispatchEvent(new Event('pointerenter'));
    const edgesAfterHover = Array.from(edgesGroup.querySelectorAll('.edge'));
    expect(edgesAfterHover[0]).toBe(childEdges[0]);
    expect(childEdges[0].classList.contains('highlighted')).toBe(true);

    // Overlay path is pre-created in edge-hover-overlay and receives d attribute
    const overlay = state.embed.shadowRoot!.querySelector(
      '.edge-hover-overlay',
    )!;
    expect(overlay).not.toBeNull();
    const overlayPath = overlay.querySelector('path.edge-hover-overlay-path')!;
    expect(overlayPath).not.toBeNull();
    expect(overlayPath.getAttribute('d')).not.toBe('');

    // Hovering second edge unhighlights first edge
    childEdges[1].dispatchEvent(new Event('pointerenter'));
    expect(childEdges[0].classList.contains('highlighted')).toBe(false);
    expect(childEdges[1].classList.contains('highlighted')).toBe(true);
    expect(overlayPath.getAttribute('d')).not.toBe('');

    // Leave unhighlights and clears overlay path d
    childEdges[1].dispatchEvent(new Event('pointerleave'));
    expect(childEdges[1].classList.contains('highlighted')).toBe(false);
    expect(overlayPath.getAttribute('d')).toBe('');
  });

  it('clears active edge highlighting when pointer leaves the svg canvas', () => {
    const sampleData: LatticeData = {
      lattice: {text: 'AB', fullyConnected: false},
      nodes: [
        {begin: 0, end: 1, label: 'A'},
        {begin: 1, end: 2, label: 'B'},
      ],
      edges: [{from: 0, to: 1}],
    };
    state.embed.lattice = sampleData;

    const edgeEl = state.embed.shadowRoot!.querySelector(
      '.edge',
    ) as SVGGElement;
    const svgEl = state.embed.shadowRoot!.querySelector('svg')!;
    const overlay = state.embed.shadowRoot!.querySelector(
      '.edge-hover-overlay',
    )!;
    const overlayPath = overlay.querySelector('path.edge-hover-overlay-path')!;

    edgeEl.dispatchEvent(new Event('pointerenter'));
    expect(edgeEl.classList.contains('highlighted')).toBe(true);
    expect(overlayPath.getAttribute('d')).not.toBe('');

    // Pointer leaves SVG canvas
    svgEl.dispatchEvent(new Event('pointerleave'));
    expect(edgeEl.classList.contains('highlighted')).toBe(false);
    expect(overlayPath.getAttribute('d')).toBe('');
  });

  it('preserves static overlayPath element without DOM allocations on hover', () => {
    const sampleData: LatticeData = {
      lattice: {text: 'AB', fullyConnected: false},
      nodes: [
        {begin: 0, end: 1, label: 'A'},
        {begin: 1, end: 2, label: 'B'},
      ],
      edges: [{from: 0, to: 1}],
    };
    state.embed.lattice = sampleData;

    const edgeEl = state.embed.shadowRoot!.querySelector(
      '.edge',
    ) as SVGGElement;
    const overlay = state.embed.shadowRoot!.querySelector(
      '.edge-hover-overlay',
    )!;
    const initialOverlayPath = overlay.querySelector(
      'path.edge-hover-overlay-path',
    );
    expect(initialOverlayPath).not.toBeNull();
    expect(initialOverlayPath!.getAttribute('d')).toBe('');

    edgeEl.dispatchEvent(new Event('pointerenter'));
    const hoveredOverlayPath = overlay.querySelector(
      'path.edge-hover-overlay-path',
    );
    expect(hoveredOverlayPath).toBe(initialOverlayPath);
    expect(hoveredOverlayPath!.getAttribute('d')).not.toBe('');

    edgeEl.dispatchEvent(new Event('pointerleave'));
    const unhoveredOverlayPath = overlay.querySelector(
      'path.edge-hover-overlay-path',
    );
    expect(unhoveredOverlayPath).toBe(initialOverlayPath);
    expect(unhoveredOverlayPath!.getAttribute('d')).toBe('');
  });

  it('allows text selection and ensures pointer events on text elements', () => {
    const sampleData: LatticeData = {
      lattice: {text: 'AB', fullyConnected: false, showEdgeLabels: 'always'},
      nodes: [
        {begin: 0, end: 1, label: 'A'},
        {begin: 1, end: 2, label: 'B'},
      ],
      edges: [{from: 0, to: 1, label: 'e1'}],
    };
    state.embed.lattice = sampleData;

    const charText = state.embed.shadowRoot!.querySelector('.char-cell text')!;
    const nodeText = state.embed.shadowRoot!.querySelector('.node text')!;
    const edgeLabelText =
      state.embed.shadowRoot!.querySelector('.edge-label-text')!;
    const edgeLabelGroup =
      state.embed.shadowRoot!.querySelector('.edge-label-group')!;

    expect(charText).not.toBeNull();
    expect(nodeText).not.toBeNull();
    expect(edgeLabelText).not.toBeNull();
    expect(edgeLabelGroup).not.toBeNull();

    const computedChar = window.getComputedStyle(charText);
    const computedNode = window.getComputedStyle(nodeText);
    const computedEdgeText = window.getComputedStyle(edgeLabelText);

    expect(computedChar.pointerEvents).not.toBe('none');
    expect(computedNode.pointerEvents).not.toBe('none');
    expect(computedEdgeText.pointerEvents).not.toBe('none');
  });

  it('renders line-visualization elements directly in shadowRoot without lattice-container', () => {
    const sampleData: LatticeData = {
      lattice: {text: 'Line1\nLine2', fullyConnected: true},
      nodes: [
        {begin: 0, end: 5, label: 'L1'},
        {begin: 6, end: 11, label: 'L2'},
      ],
    };
    state.embed.lattice = sampleData;

    expect(
      state.embed.shadowRoot!.querySelector('.lattice-container'),
    ).toBeNull();
    const lineBoxes = state.embed.shadowRoot!.querySelectorAll(
      '.line-visualization',
    );
    expect(lineBoxes.length).toBe(2);
    expect(lineBoxes[0].parentElement).toBeNull();
    expect(lineBoxes[0].parentNode === state.embed.shadowRoot).toBe(true);
    expect(lineBoxes[1].parentElement).toBeNull();
    expect(lineBoxes[1].parentNode === state.embed.shadowRoot).toBe(true);
  });

  it('renders char-bg filling header row with height 54 and y 2', () => {
    const sampleData: LatticeData = {
      lattice: {text: 'A', fullyConnected: false},
      nodes: [{begin: 0, end: 1, label: 'A'}],
    };
    state.embed.lattice = sampleData;

    const bgRect = state.embed.shadowRoot!.querySelector(
      '.char-cell .char-bg',
    )!;
    expect(bgRect).not.toBeNull();
    expect(bgRect.getAttribute('y')).toBe('2');
    expect(bgRect.getAttribute('height')).toBe('54');
    expect(bgRect.getAttribute('rx')).toBe('4');
    expect(bgRect.getAttribute('ry')).toBe('4');
  });

  it('renders multi-line node labels with 18px line-height spacing', () => {
    const sampleData: LatticeData = {
      lattice: {text: 'A', fullyConnected: false},
      nodes: [{begin: 0, end: 1, label: 'Line1\nLine2'}],
    };
    state.embed.lattice = sampleData;

    const tspans = state.embed.shadowRoot!.querySelectorAll('.node text tspan');
    expect(tspans.length).toBe(2);
    const y0 = Number(tspans[0].getAttribute('y')!);
    const y1 = Number(tspans[1].getAttribute('y')!);
    expect(y1 - y0).toBe(18);
  });

  it('toggles labels-always class on host element', () => {
    state.embed.lattice = {
      lattice: {text: 'A', showEdgeLabels: 'always'},
      nodes: [{begin: 0, end: 1, label: 'A'}],
    };
    expect(state.embed.classList.contains('labels-always')).toBe(true);

    state.embed.lattice = {
      lattice: {text: 'A', showEdgeLabels: 'hover'},
      nodes: [{begin: 0, end: 1, label: 'A'}],
    };
    expect(state.embed.classList.contains('labels-always')).toBe(false);
  });

  it('renders edgeLabelsGroup on top of edgesGroup and nodesGroup', () => {
    const sampleData: LatticeData = {
      lattice: {text: 'ABC', fullyConnected: false, showEdgeLabels: 'always'},
      nodes: [
        {begin: 0, end: 1, label: 'A'},
        {begin: 1, end: 2, label: 'B'},
      ],
      edges: [{from: 0, to: 1, label: '0.42'}],
    };
    state.embed.lattice = sampleData;

    const svg = state.embed.shadowRoot!.querySelector('svg')!;
    const edgesGroup = svg.querySelector('.edges-group')!;
    const nodesGroup = svg.querySelector('.nodes-group')!;
    const edgeLabelsGroup = svg.querySelector('.edge-labels-group')!;
    const edgeHoverOverlay = svg.querySelector('.edge-hover-overlay')!;

    expect(edgeLabelsGroup).not.toBeNull();
    expect(edgeHoverOverlay).not.toBeNull();

    // Verify DOM order: edgesGroup < nodesGroup < edgeLabelsGroup < edgeHoverOverlay
    const children = Array.from(svg.children);
    const edgesIdx = children.indexOf(edgesGroup);
    const nodesIdx = children.indexOf(nodesGroup);
    const labelsIdx = children.indexOf(edgeLabelsGroup);
    const overlayIdx = children.indexOf(edgeHoverOverlay);

    expect(edgesIdx).toBeLessThan(nodesIdx);
    expect(nodesIdx).toBeLessThan(labelsIdx);
    expect(labelsIdx).toBeLessThan(overlayIdx);
  });

  it('updates edge-hover-overlay-label on edge hover and opens modal on click', () => {
    const sampleData: LatticeData = {
      lattice: {text: 'ABC', fullyConnected: false},
      nodes: [
        {begin: 0, end: 1, label: 'A'},
        {begin: 1, end: 2, label: 'B'},
      ],
      edges: [
        {from: 0, to: 1, label: '0.42', modal: 'Detailed transition weights'},
      ],
    };
    state.embed.lattice = sampleData;

    const edge = state.embed.shadowRoot!.querySelector('.edge') as SVGGElement;
    const overlay = state.embed.shadowRoot!.querySelector(
      '.edge-hover-overlay',
    )!;
    const overlayLabel = overlay.querySelector(
      '.edge-hover-overlay-label',
    ) as SVGGElement;
    const overlayBadge = overlayLabel.querySelector('rect.edge-label-badge')!;
    const overlayText = overlayLabel.querySelector('text.edge-label-text')!;

    expect(overlayLabel.style.display).toBe('none');

    // Hover edge with label
    edge.dispatchEvent(new Event('pointerenter'));
    expect(overlayLabel.style.display).not.toBe('none');
    expect(overlayText.textContent).toBe('0.42');
    expect(Number(overlayBadge.getAttribute('width'))).toBeGreaterThan(0);
    expect(Number(overlayBadge.getAttribute('height'))).toBe(18);

    // Clicking overlay label opens modal
    overlayLabel.dispatchEvent(new MouseEvent('click', {bubbles: true}));
    const dialog = state.embed.shadowRoot!.querySelector('dialog')!;
    expect(dialog.open).toBe(true);
    const modalBody = dialog.querySelector('.modal-body')!;
    expect(modalBody.textContent).toContain('Detailed transition weights');

    // Close modal
    const closeBtn = dialog.querySelector(
      '.modal-close-btn',
    ) as HTMLButtonElement;
    closeBtn.click();
    expect(dialog.open).toBe(false);

    // Unhover hides overlay label
    edge.dispatchEvent(new Event('pointerleave'));
    expect(overlayLabel.style.display).toBe('none');
  });

  it('starts canvas at x=0 with zero left padding margin', () => {
    const sampleData: LatticeData = {
      lattice: {text: 'A', fullyConnected: false},
      nodes: [{begin: 0, end: 1, label: 'A'}],
    };
    state.embed.lattice = sampleData;

    const charCell = state.embed.shadowRoot!.querySelector('.char-cell')!;
    const charBg = charCell.querySelector('.char-bg')!;
    expect(Number(charBg.getAttribute('x'))).toBe(1);

    const firstTick = state.embed.shadowRoot!.querySelector('line.grid-tick')!;
    expect(Number(firstTick.getAttribute('x1'))).toBe(0);
  });

  it('centers nodes in first and last columns symmetrically relative to column spans', () => {
    const sampleData: LatticeData = {
      lattice: {text: 'ABC', fullyConnected: false},
      nodes: [
        {begin: 0, end: 1, label: 'A'},
        {begin: 2, end: 3, label: 'C'},
      ],
      edges: [{from: 0, to: 1, label: '0.99'}],
    };
    state.embed.lattice = sampleData;

    const nodeRects = state.embed.shadowRoot!.querySelectorAll(
      '.node rect.node-box',
    );
    expect(nodeRects.length).toBe(2);

    const charBgs = state.embed.shadowRoot!.querySelectorAll(
      '.char-cell .char-bg',
    );
    expect(charBgs.length).toBe(3);

    // Node 0 in column 0 [0, 1): center of node 0 matches center of column 0
    const col0X = Number(charBgs[0].getAttribute('x'));
    const col0W = Number(charBgs[0].getAttribute('width'));
    const col0Center = col0X + col0W / 2;

    const node0X = Number(nodeRects[0].getAttribute('x'));
    const node0W = Number(nodeRects[0].getAttribute('width'));
    const node0Center = node0X + node0W / 2;
    expect(node0Center).toBeCloseTo(col0Center, 1);

    // Node 1 in column 2 [2, 3): center of node 1 matches center of column 2
    const col2X = Number(charBgs[2].getAttribute('x'));
    const col2W = Number(charBgs[2].getAttribute('width'));
    const col2Center = col2X + col2W / 2;

    const node1X = Number(nodeRects[1].getAttribute('x'));
    const node1W = Number(nodeRects[1].getAttribute('width'));
    const node1Center = node1X + node1W / 2;
    expect(node1Center).toBeCloseTo(col2Center, 1);
  });

  it('aligns all start nodes at boundary 0 at the exact same x and all end nodes at m at the exact same right edge', () => {
    const sampleData: LatticeData = {
      lattice: {text: 'ABCDE', fullyConnected: false},
      nodes: [
        {begin: 0, end: 1, label: 'A1'},
        {begin: 0, end: 2, label: 'AB_long'},
        {begin: 0, end: 3, label: 'ABC_longer'},
        {begin: 2, end: 5, label: 'CDE_longer'},
        {begin: 3, end: 5, label: 'DE_long'},
        {begin: 4, end: 5, label: 'E1'},
      ],
      edges: [{from: 0, to: 1, label: 'edge-label'}],
    };
    state.embed.lattice = sampleData;

    const nodeRects = state.embed.shadowRoot!.querySelectorAll<SVGRectElement>(
      '.node rect.node-box',
    );
    expect(nodeRects.length).toBe(6);

    const x0 = Number(nodeRects[0].getAttribute('x'));
    const x1 = Number(nodeRects[1].getAttribute('x'));
    const x2 = Number(nodeRects[2].getAttribute('x'));

    // 1. All nodes starting at index 0 (both 1-char and multi-char) have the exact same x attribute
    expect(x0).toBe(x1);
    expect(x0).toBe(x2);

    const right3 =
      Number(nodeRects[3].getAttribute('x')) +
      Number(nodeRects[3].getAttribute('width'));
    const right4 =
      Number(nodeRects[4].getAttribute('x')) +
      Number(nodeRects[4].getAttribute('width'));
    const right5 =
      Number(nodeRects[5].getAttribute('x')) +
      Number(nodeRects[5].getAttribute('width'));

    // 2. All nodes ending at index m (both 1-char and multi-char) have the exact same right coordinate
    expect(right3).toBeCloseTo(right4, 1);
    expect(right3).toBeCloseTo(right5, 1);

    // 3. 1-character nodes in column 0 and column m-1 are centered relative to their column spans
    const charBgs = state.embed.shadowRoot!.querySelectorAll<SVGRectElement>(
      '.char-cell .char-bg',
    );
    expect(charBgs.length).toBe(5);

    const col0Center =
      Number(charBgs[0].getAttribute('x')) +
      Number(charBgs[0].getAttribute('width')) / 2;
    const node0Center =
      Number(nodeRects[0].getAttribute('x')) +
      Number(nodeRects[0].getAttribute('width')) / 2;
    expect(node0Center).toBeCloseTo(col0Center, 1);

    const col4Center =
      Number(charBgs[4].getAttribute('x')) +
      Number(charBgs[4].getAttribute('width')) / 2;
    const node5Center =
      Number(nodeRects[5].getAttribute('x')) +
      Number(nodeRects[5].getAttribute('width')) / 2;
    expect(node5Center).toBeCloseTo(col4Center, 1);
  });

  it('correctly aligns node boundaries and text columns for supplementary plane characters (surrogate pairs)', () => {
    // Text contains 3 supplementary characters (6 UTF-16 code units, but 3 21-bit Unicode code points)
    // 𠮷 (U+20BB7, CJK Ext B), 😀 (U+1F600, Emoji), 🚀 (U+1F680, Emoji)
    const sampleData: LatticeData = {
      lattice: {text: '𠮷😀🚀', fullyConnected: true},
      nodes: [
        {begin: 0, end: 1, label: 'Node-Yoshi'},
        {begin: 1, end: 2, label: 'Node-Grin'},
        {begin: 2, end: 3, label: 'Node-Rocket'},
        {begin: 0, end: 2, label: 'Node-Span2'},
      ],
      edges: [
        {from: 0, to: 1},
        {from: 1, to: 2},
      ],
    };
    state.embed.lattice = sampleData;

    // 1. Exactly 3 text segment columns rendered for the 3 Unicode code points
    const charCells =
      state.embed.shadowRoot!.querySelectorAll<SVGGElement>('.char-cell');
    expect(charCells.length).toBe(3);

    expect(charCells[0].getAttribute('data-begin')).toBe('0');
    expect(charCells[0].getAttribute('data-end')).toBe('1');
    expect(charCells[0].querySelector('text')!.textContent).toBe('𠮷');

    expect(charCells[1].getAttribute('data-begin')).toBe('1');
    expect(charCells[1].getAttribute('data-end')).toBe('2');
    expect(charCells[1].querySelector('text')!.textContent).toBe('😀');

    expect(charCells[2].getAttribute('data-begin')).toBe('2');
    expect(charCells[2].getAttribute('data-end')).toBe('3');
    expect(charCells[2].querySelector('text')!.textContent).toBe('🚀');

    // 2. Grid ticks at boundaries 0, 1, 2, 3
    const ticks =
      state.embed.shadowRoot!.querySelectorAll<SVGLineElement>('.grid-tick');
    expect(ticks.length).toBe(4);
    const tickX0 = Number(ticks[0].getAttribute('x1'));
    const tickX1 = Number(ticks[1].getAttribute('x1'));
    const tickX2 = Number(ticks[2].getAttribute('x1'));
    const tickX3 = Number(ticks[3].getAttribute('x1'));

    expect(tickX0).toBeLessThan(tickX1);
    expect(tickX1).toBeLessThan(tickX2);
    expect(tickX2).toBeLessThan(tickX3);

    // 3. Node elements rendered and align with column indices
    const nodeEls =
      state.embed.shadowRoot!.querySelectorAll<SVGGElement>('.node');
    expect(nodeEls.length).toBe(4);

    const nodeRects = state.embed.shadowRoot!.querySelectorAll<SVGRectElement>(
      '.node rect.node-box',
    );
    expect(nodeRects.length).toBe(4);

    // Node 0 spans [0, 1) -> rect is bounded by [tickX0, tickX1]
    const node0X = Number(nodeRects[0].getAttribute('x'));
    const node0W = Number(nodeRects[0].getAttribute('width'));
    expect(node0X).toBeGreaterThanOrEqual(tickX0);
    expect(node0X + node0W).toBeLessThanOrEqual(tickX1);

    // Node 1 spans [1, 2) -> rect is bounded by [tickX1, tickX2]
    const node1X = Number(nodeRects[1].getAttribute('x'));
    const node1W = Number(nodeRects[1].getAttribute('width'));
    expect(node1X).toBeGreaterThanOrEqual(tickX1);
    expect(node1X + node1W).toBeLessThanOrEqual(tickX2);

    // Node 2 spans [2, 3) -> rect is bounded by [tickX2, tickX3]
    const node2X = Number(nodeRects[2].getAttribute('x'));
    const node2W = Number(nodeRects[2].getAttribute('width'));
    expect(node2X).toBeGreaterThanOrEqual(tickX2);
    expect(node2X + node2W).toBeLessThanOrEqual(tickX3);

    // Node 3 spans [0, 2) -> rect is bounded by [tickX0, tickX2]
    const node3X = Number(nodeRects[3].getAttribute('x'));
    const node3W = Number(nodeRects[3].getAttribute('width'));
    expect(node3X).toBeGreaterThanOrEqual(tickX0);
    expect(node3X + node3W).toBeLessThanOrEqual(tickX2);
  });
});
