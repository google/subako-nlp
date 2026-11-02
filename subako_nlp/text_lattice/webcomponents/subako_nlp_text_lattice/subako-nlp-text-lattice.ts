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

/**
 * @fileoverview <subako-nlp-text-lattice> Web Component
 * Standalone TypeScript web component with zero external dependencies to
 * visualize TextLattice data structures.
 */

/** Attributes configuring lattice visualization behavior. */
export declare interface LatticeMeta {
  text: string;
  fullyConnected?: boolean;
  showEdgeLabels?: 'hover' | 'always' | 'never';
  nodeBoxStyles?: Record<string, string>;
}

/**
 * Alias for LatticeMeta attributes configuring lattice visualization behavior.
 */
export type LatticeAttributes = LatticeMeta;

/** Node in the text lattice. */
export declare interface NodeAttributes {
  begin: number;
  end: number;
  label: string;
  modal?: string;
  tooltip?: string;
  cssClasses?: string[];
}

/** Edge connecting two nodes in the text lattice. */
export declare interface EdgeAttributes {
  from: number;
  to: number;
  label?: string;
  modal?: string;
  tooltip?: string;
  cssClasses?: string[];
}

/** Complete input data structure for <subako-nlp-text-lattice>. */
export declare interface LatticeData {
  lattice: LatticeAttributes;
  nodes: NodeAttributes[];
  edges?: EdgeAttributes[];
}

/** Helper interface for a line of text in multi-line lattices. */
export interface LineData {
  lineIndex: number;
  text: string;
  codePoints: string[];
  globalStart: number;
  globalEnd: number;
  nodes: Array<{
    node: NodeAttributes;
    globalIndex: number;
    localBegin: number;
    localEnd: number;
  }>;
  edges: Array<{
    edge: EdgeAttributes;
    fromLocalIndex: number;
    toLocalIndex: number;
    globalIndex: number;
  }>;
}

/** Internal representation of a node within a single line. */
interface LineNodeItem {
  begin: number;
  end: number;
  label: string;
  modal?: string;
  tooltip?: string;
  cssClasses?: string[];
  globalIndex: number;
  node: NodeAttributes;
}

/** Internal representation of an edge within a single line. */
interface LineEdgeItem {
  from: number;
  to: number;
  label?: string;
  modal?: string;
  tooltip?: string;
  cssClasses?: string[];
  globalIndex: number;
  edge: EdgeAttributes;
}

/** Visual layout coordinates for a node box. */
interface NodeCoordinate {
  x: number;
  y: number;
  w: number;
  h: number;
  track: number;
}

/** Information about a text header segment element. */
interface TextSegmentInfo {
  begin: number;
  end: number;
  element: SVGGElement;
}

/** Metadata for an edge label pill badge. */
interface EdgeLabelInfo {
  x: number;
  y: number;
  w: number;
  h: number;
  text: string;
  modal?: string;
  tooltip?: string;
  labelG: SVGGElement;
}

/** Grouped edge elements and metadata returned from edge rendering. */
interface EdgeRenderingResult {
  edgesGroup: SVGGElement;
  edgeLabelsGroup: SVGGElement;
  edgeHoverOverlay: SVGGElement;
  overlayPath: SVGPathElement;
  overlayLabel: SVGGElement;
  overlayBadge: SVGRectElement;
  overlayText: SVGTextElement;
  edgeElements: SVGGElement[];
  edgeLabelMap: Map<SVGGElement, EdgeLabelInfo>;
  outgoingEdgesByNode: Map<number, number[]>;
  incomingEdgesByNode: Map<number, number[]>;
}

/**
 * Splits a string into Unicode code points.
 *
 * Uses Array.from(text) which iterates over Unicode code points by invoking
 * the string's Symbol.iterator, correctly decoding 21-bit code points from
 * UTF-16 surrogate pairs (e.g., emojis or supplementary CJK characters),
 * unlike text.split('') which erroneously splits UTF-16 code units.
 */
export function toCodePoints(text: string): string[] {
  return Array.from(text ?? '');
}

/**
 * Splits lattice text and partitions nodes/edges by line.
 */
export function splitIntoLines(data: LatticeData): LineData[] {
  const fullText = data.lattice?.text ?? '';
  const allCodePoints = toCodePoints(fullText);
  const lines: LineData[] = [];

  let lineStart = 0;
  let i = 0;
  const totalCp = allCodePoints.length;

  while (i <= totalCp) {
    if (
      i === totalCp ||
      allCodePoints[i] === '\n' ||
      allCodePoints[i] === '\r'
    ) {
      const lineCodePoints = allCodePoints.slice(lineStart, i);
      const lineText = lineCodePoints.join('');
      lines.push({
        lineIndex: lines.length,
        text: lineText,
        codePoints: lineCodePoints,
        globalStart: lineStart,
        globalEnd: i,
        nodes: [],
        edges: [],
      });

      if (i < totalCp) {
        if (
          allCodePoints[i] === '\r' &&
          i + 1 < totalCp &&
          allCodePoints[i + 1] === '\n'
        ) {
          i += 2;
        } else {
          i += 1;
        }
        lineStart = i;
      } else {
        break;
      }
    } else {
      i++;
    }
  }

  // If text was empty
  if (lines.length === 0) {
    lines.push({
      lineIndex: 0,
      text: '',
      codePoints: [],
      globalStart: 0,
      globalEnd: 0,
      nodes: [],
      edges: [],
    });
  }

  // Partition nodes by line
  const nodeToLineMap = new Map<
    number,
    {lineIndex: number; localIndex: number}
  >();
  const allNodes = data.nodes ?? [];

  for (let nodeIdx = 0; nodeIdx < allNodes.length; nodeIdx++) {
    const node = allNodes[nodeIdx];
    let assigned = false;
    for (let lIdx = 0; lIdx < lines.length; lIdx++) {
      const line = lines[lIdx];
      const isLastLine = lIdx === lines.length - 1;
      const lineLength = line.codePoints.length;
      const prevEnd = lIdx > 0 ? lines[lIdx - 1].globalEnd : 0;

      // 1. Starts within this line's visible character range
      const startsInLine =
        lineLength > 0
          ? node.begin >= line.globalStart && node.begin < line.globalEnd
          : node.begin === line.globalStart;

      // 2. Starts in newline whitespace immediately before this line and extends into it
      const startsInPrecedingNewline =
        lIdx > 0 &&
        node.begin >= prevEnd &&
        node.begin < line.globalStart &&
        node.end > line.globalStart;

      // 3. Standalone whitespace node located entirely between previous line and this line
      const isWhitespaceBeforeLine =
        lIdx > 0 &&
        node.begin >= prevEnd &&
        node.end <= line.globalStart &&
        node.begin < line.globalStart;

      // 4. Visible content overlaps with this line (and doesn't start in earlier lines)
      const hasVisibleOverlap =
        lineLength > 0 &&
        node.end > line.globalStart &&
        node.begin < line.globalEnd &&
        (lIdx === 0 || node.begin >= prevEnd);

      // 5. Overflow on last line
      const isLastLineOverflow = isLastLine && node.begin >= line.globalStart;

      const belongsToLine =
        startsInLine ||
        startsInPrecedingNewline ||
        isWhitespaceBeforeLine ||
        hasVisibleOverlap ||
        isLastLineOverflow;

      if (belongsToLine) {
        let localBegin = Math.max(
          0,
          Math.min(lineLength, node.begin - line.globalStart),
        );
        let localEnd = Math.max(
          localBegin,
          Math.min(lineLength, node.end - line.globalStart),
        );
        if (
          node.end > node.begin &&
          localEnd === localBegin &&
          lineLength > 0
        ) {
          if (localBegin < lineLength) {
            localEnd = localBegin + 1;
          } else if (localBegin > 0) {
            localBegin = lineLength - 1;
          }
        }
        const localIndex = line.nodes.length;
        line.nodes.push({
          node,
          globalIndex: nodeIdx,
          localBegin,
          localEnd,
        });
        nodeToLineMap.set(nodeIdx, {lineIndex: line.lineIndex, localIndex});
        assigned = true;
        break;
      }
    }
    // Fallback: assign to first or last line if out of range
    if (!assigned && lines.length > 0) {
      const line =
        node.begin < lines[0].globalStart ? lines[0] : lines[lines.length - 1];
      const lineLength = line.codePoints.length;
      let localBegin = Math.max(
        0,
        Math.min(lineLength, node.begin - line.globalStart),
      );
      let localEnd = Math.max(
        localBegin,
        Math.min(lineLength, node.end - line.globalStart),
      );
      if (node.end > node.begin && localEnd === localBegin && lineLength > 0) {
        if (localBegin < lineLength) {
          localEnd = localBegin + 1;
        } else if (localBegin > 0) {
          localBegin = lineLength - 1;
        }
      }
      const localIndex = line.nodes.length;
      line.nodes.push({
        node,
        globalIndex: nodeIdx,
        localBegin,
        localEnd,
      });
      nodeToLineMap.set(nodeIdx, {lineIndex: line.lineIndex, localIndex});
    }
  }

  // Explicit edges
  const allEdges = data.edges ?? [];
  for (let edgeIdx = 0; edgeIdx < allEdges.length; edgeIdx++) {
    const edge = allEdges[edgeIdx];
    const fromLoc = nodeToLineMap.get(edge.from);
    const toLoc = nodeToLineMap.get(edge.to);

    if (fromLoc && toLoc && fromLoc.lineIndex === toLoc.lineIndex) {
      const line = lines[fromLoc.lineIndex];
      line.edges.push({
        edge,
        fromLocalIndex: fromLoc.localIndex,
        toLocalIndex: toLoc.localIndex,
        globalIndex: edgeIdx,
      });
    }
  }

  return lines;
}

/**
 * Computes the set of unreachable nodes that do not lie on any complete path
 * from BOS to EOS.
 *
 * Equivalent to `UnreachableNodes` from
 * subako_nlp/text_lattice/text_lattice.h
 */
export function computeUnreachableNodes(
  nodes: NodeAttributes[],
  edges: EdgeAttributes[],
  textLength: number,
  fullyConnected = false,
): Set<number> {
  const n = nodes.length;
  if (n === 0) return new Set();

  // Build adjacency graph
  const forwardAdj: number[][] = Array.from({length: n}, () => []);
  const backwardAdj: number[][] = Array.from({length: n}, () => []);
  const edgeSet = new Set<string>();

  for (const edge of edges) {
    if (edge.from >= 0 && edge.from < n && edge.to >= 0 && edge.to < n) {
      forwardAdj[edge.from].push(edge.to);
      backwardAdj[edge.to].push(edge.from);
      edgeSet.add(`${edge.from}->${edge.to}`);
    }
  }

  // If fullyConnected, add implicit edges between all adjacent nodes (u.end == v.begin)
  if (fullyConnected) {
    for (let u = 0; u < n; u++) {
      for (let v = 0; v < n; v++) {
        if (u !== v && nodes[u].end === nodes[v].begin) {
          const key = `${u}->${v}`;
          if (!edgeSet.has(key)) {
            forwardAdj[u].push(v);
            backwardAdj[v].push(u);
            edgeSet.add(key);
          }
        }
      }
    }
  }

  // Forward Reachability: nodes reachable from BOS (virtual node at begin = 0)
  const reachableFromBos = new Set<number>();
  const forwardQueue: number[] = [];

  for (let i = 0; i < n; i++) {
    if (nodes[i].begin === 0) {
      reachableFromBos.add(i);
      forwardQueue.push(i);
    }
  }

  while (forwardQueue.length > 0) {
    const u = forwardQueue.shift()!;
    for (const v of forwardAdj[u]) {
      if (!reachableFromBos.has(v)) {
        reachableFromBos.add(v);
        forwardQueue.push(v);
      }
    }
  }

  // Backward Reachability: nodes that can reach EOS (virtual node at end = textLength)
  const canReachEos = new Set<number>();
  const backwardQueue: number[] = [];

  for (let i = 0; i < n; i++) {
    if (nodes[i].end === textLength) {
      canReachEos.add(i);
      backwardQueue.push(i);
    }
  }

  while (backwardQueue.length > 0) {
    const v = backwardQueue.shift()!;
    for (const u of backwardAdj[v]) {
      if (!canReachEos.has(u)) {
        canReachEos.add(u);
        backwardQueue.push(u);
      }
    }
  }

  // A node is unreachable if it cannot be reached from BOS or cannot reach EOS
  const unreachable = new Set<number>();
  for (let i = 0; i < n; i++) {
    if (!reachableFromBos.has(i) || !canReachEos.has(i)) {
      unreachable.add(i);
    }
  }

  return unreachable;
}

/**
 * Computes unreachable edge indices (edges that lead into an unreachable node).
 */
export function computeUnreachableEdges(
  edges: EdgeAttributes[],
  unreachableNodes: Set<number>,
): Set<number> {
  const unreachableEdges = new Set<number>();
  for (let i = 0; i < edges.length; i++) {
    const e = edges[i];
    if (unreachableNodes.has(e.to)) {
      unreachableEdges.add(i);
    }
  }
  return unreachableEdges;
}

/**
 * Computes cut points (articulation points) in the lattice.
 * A cut point is a boundary position p that is not internal to any reachable
 * node (∄ node: node.begin < p && node.end > p).
 *
 * Equivalent to `FindCutPoints` from
 * subako_nlp/text_lattice/cut_points.h
 */
export function computeCutPoints(
  nodes: NodeAttributes[],
  _edges: EdgeAttributes[] = [],
  textLength: number,
  _fullyConnected = false,
  unreachableNodes: Set<number> = new Set(),
): number[] {
  if (textLength === 0) return [0];

  // Filter out unreachable nodes
  const reachableNodeIndices: number[] = [];
  for (let i = 0; i < nodes.length; i++) {
    if (!unreachableNodes.has(i)) {
      reachableNodeIndices.push(i);
    }
  }

  const cutPoints: number[] = [0];

  for (let pos = 1; pos < textLength; pos++) {
    // Position must not be strictly internal to any reachable node
    let isInternal = false;
    for (const idx of reachableNodeIndices) {
      const node = nodes[idx];
      if (node.begin < pos && node.end > pos) {
        isInternal = true;
        break;
      }
    }
    if (isInternal) continue;

    cutPoints.push(pos);
  }

  if (cutPoints[cutPoints.length - 1] !== textLength) {
    cutPoints.push(textLength);
  }

  return cutPoints;
}

/**
 * Assigns nodes to vertical tracks using greedy interval scheduling.
 */
export function assignTracks<T extends {begin: number; end: number}>(
  items: T[],
): T[][] {
  const sorted = [...items].sort((a, b) => {
    if (a.begin !== b.begin) return a.begin - b.begin;
    return b.end - b.begin - (a.end - a.begin);
  });

  const tracks: T[][] = [];
  for (const item of sorted) {
    let placed = false;
    for (const track of tracks) {
      let overlap = false;
      for (const existing of track) {
        if (
          Math.max(item.begin, existing.begin) <
          Math.min(item.end, existing.end)
        ) {
          overlap = true;
          break;
        }
      }
      if (!overlap) {
        track.push(item);
        placed = true;
        break;
      }
    }
    if (!placed) {
      tracks.push([item]);
    }
  }

  return tracks;
}

/**
 * Dynamically computes column widths for a line of text so that:
 * 1. Text characters fit comfortably.
 * 2. Node labels fit without clipping.
 * 3. Node box boundaries remain precisely aligned with the text column boundaries.
 */
/** Standard fonts used in SVG text rendering and text measurement. */
export const FONTS = {
  header:
    '20px Roboto, -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif',
  nodeLabel:
    '14px Roboto, -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif',
  nodeLabelBold:
    'bold 14px Roboto, -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif',
  edgeLabel:
    '500 13px Roboto, -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif',
} as const;

/** Represents a grouped grapheme cluster with its text and span of code points. */
export interface GraphemeCluster {
  text: string;
  startIndex: number;
  codePointCount: number;
}

/**
 * Groups a sequence of Unicode code points into Grapheme Clusters using
 * Intl.Segmenter.
 */
export function groupIntoGraphemeClusters(
  codePoints: string[],
): GraphemeCluster[] {
  const fullText = codePoints.join('');
  const clusters: GraphemeCluster[] = [];
  const segmenter = new Intl.Segmenter(undefined, {
    granularity: 'grapheme',
  });
  let cpIndex = 0;
  for (const {segment} of segmenter.segment(fullText)) {
    const count = toCodePoints(segment).length;
    clusters.push({
      text: segment,
      startIndex: cpIndex,
      codePointCount: count,
    });
    cpIndex += count;
  }

  return clusters;
}

/**
 * Singleton service to measure text dimensions using an offscreen Canvas 2D
 * context with an LRU cache.
 */
export class TextMeasurer {
  private static instance: TextMeasurer | null = null;
  private readonly ctx: CanvasRenderingContext2D | null;
  private readonly cache = new Map<string, number>();
  private readonly maxCacheSize: number;

  constructor(maxCacheSize = 2000) {
    this.maxCacheSize = maxCacheSize;
    let canvasCtx: CanvasRenderingContext2D | null = null;
    if (
      typeof document !== 'undefined' &&
      typeof document.createElement === 'function'
    ) {
      try {
        const canvas = document.createElement('canvas');
        canvasCtx = canvas.getContext('2d');
      } catch {
        canvasCtx = null;
      }
    }
    this.ctx = canvasCtx;
  }

  static getInstance(): TextMeasurer {
    if (!TextMeasurer.instance) {
      TextMeasurer.instance = new TextMeasurer();
    }
    return TextMeasurer.instance;
  }

  static measure(text: string, font: string): number {
    return TextMeasurer.getInstance().measure(text, font);
  }

  clearCache(): void {
    this.cache.clear();
  }

  measure(text: string, font: string): number {
    if (!text) return 0;

    const cacheKey = `${font}:${text}`;
    const cached = this.cache.get(cacheKey);
    if (cached !== undefined) {
      // LRU refresh: move to end
      this.cache.delete(cacheKey);
      this.cache.set(cacheKey, cached);
      return cached;
    }

    let width = 0;
    if (this.ctx) {
      this.ctx.font = font;
      width = this.ctx.measureText(text).width;
    }

    if (this.cache.size >= this.maxCacheSize) {
      const oldestKey = this.cache.keys().next().value;
      if (oldestKey !== undefined) {
        this.cache.delete(oldestKey);
      }
    }
    this.cache.set(cacheKey, width);
    return width;
  }
}

/**
 * Computes compact visual text width for an edge label using TextMeasurer.
 */
export function computeEdgeLabelVisualWidth(label: string): number {
  return TextMeasurer.measure(label, FONTS.edgeLabel);
}

/** Default horizontal clearance gap allocated between adjacent node boxes. */
export const DEFAULT_NODE_GAP_X = 36;

/**
 * Computes boundary clearance gaps for a line based on adjacent nodes, edge labels,
 * and crossing edge density.
 */
export function computeBoundaryGaps(
  codePointCount: number,
  nodes: Array<{
    begin: number;
    end: number;
    label: string;
    cssClasses?: string[];
  }>,
  edges: Array<{from: number; to: number; label?: string}> = [],
  baseGap = DEFAULT_NODE_GAP_X,
): number[] {
  const crossingCount = new Array<number>(codePointCount + 1).fill(0);
  for (const edge of edges) {
    const srcNode = nodes[edge.from];
    const dstNode = nodes[edge.to];
    if (srcNode && dstNode) {
      const startK = Math.min(srcNode.end, dstNode.begin);
      const endK = Math.max(srcNode.end, dstNode.begin);
      for (
        let k = Math.max(0, startK);
        k <= Math.min(codePointCount, endK);
        k++
      ) {
        crossingCount[k]++;
      }
    }
  }

  const boundaryGaps = new Array<number>(codePointCount + 1);
  for (let k = 0; k <= codePointCount; k++) {
    const numCrossingEdges = crossingCount[k];
    boundaryGaps[k] = Math.max(36, Math.min(72, 32 + numCrossingEdges * 1.5));
  }

  for (const edge of edges) {
    if (!edge.label) continue;
    const srcNode = nodes[edge.from];
    const dstNode = nodes[edge.to];
    if (srcNode && dstNode && srcNode.end === dstNode.begin) {
      const k = srcNode.end;
      if (k >= 0 && k <= codePointCount) {
        const labelBadgeWidth = computeEdgeLabelVisualWidth(edge.label) + 8;
        boundaryGaps[k] = Math.max(boundaryGaps[k], labelBadgeWidth + 16);
      }
    }
  }
  if (codePointCount >= 1) {
    boundaryGaps[0] = boundaryGaps[1];
    boundaryGaps[codePointCount] = boundaryGaps[codePointCount - 1];
  }
  return boundaryGaps;
}

/**
 * Dynamically computes column widths for a line of text so that:
 * 1. Text characters and multi-codepoint grapheme clusters fit comfortably without ballooning.
 * 2. Node labels fit without clipping while preserving inter-node clearance.
 * 3. Node boxes align symmetrically with their text column spans.
 * 4. Boundaries with edge labels allocate sufficient clearance for the label.
 */
export function calculateColumnWidths(
  codePoints: string[],
  nodes: Array<{
    begin: number;
    end: number;
    label: string;
    cssClasses?: string[];
  }>,
  minColWidth = 40,
  nodeGap = DEFAULT_NODE_GAP_X,
  edges: Array<{from: number; to: number; label?: string}> = [],
): number[] {
  const m = codePoints.length;
  if (m === 0) return [minColWidth];

  const widths = new Array<number>(m).fill(0);
  const clusters = groupIntoGraphemeClusters(codePoints);

  for (const cluster of clusters) {
    const k = cluster.codePointCount;
    const wCluster = TextMeasurer.measure(cluster.text, FONTS.header);
    const wTarget = Math.max(minColWidth, Math.ceil(wCluster + 16));

    if (k === 1) {
      widths[cluster.startIndex] = Math.max(
        widths[cluster.startIndex],
        wTarget,
      );
    } else {
      const slice = Math.floor(wTarget / k);
      const remainder = wTarget - slice * k;
      widths[cluster.startIndex] = slice + remainder;
      for (let j = 1; j < k; j++) {
        widths[cluster.startIndex + j] = slice;
      }
    }
  }

  // Ensure minimum column width fallback for any column
  for (let i = 0; i < m; i++) {
    if (widths[i] === 0) {
      widths[i] = minColWidth;
    }
  }

  const boundaryGaps = computeBoundaryGaps(m, nodes, edges, nodeGap);

  // Ensure each node's columns provide enough width for its label + clearance gap
  for (const node of nodes) {
    const span = Math.max(1, node.end - node.begin);
    const labelLines = node.label ? node.label.split('\n') : [''];
    const isSelected = Boolean(node.cssClasses?.includes('selected'));
    const font = isSelected ? FONTS.nodeLabelBold : FONTS.nodeLabel;

    let maxLineWidth = 0;
    for (const line of labelLines) {
      const lineWidth = TextMeasurer.measure(line, font);
      if (lineWidth > maxLineWidth) {
        maxLineWidth = lineWidth;
      }
    }

    const neededBox = maxLineWidth + 24;
    const leftGap = boundaryGaps[node.begin] ?? nodeGap;
    const rightGap = boundaryGaps[node.end] ?? nodeGap;
    const neededSpanWidth = neededBox + leftGap / 2 + rightGap / 2;

    let currentSpanWidth = 0;
    for (let c = node.begin; c < node.end && c < m; c++) {
      currentSpanWidth += widths[c];
    }
    if (neededSpanWidth > currentSpanWidth) {
      const extraPerCol = Math.ceil(
        (neededSpanWidth - currentSpanWidth) / span,
      );
      for (let c = node.begin; c < node.end && c < m; c++) {
        widths[c] += extraPerCol;
      }
    }
  }

  return widths;
}

const STYLES = `
  :host {
    display: block;
    font-family: Roboto, -apple-system, BlinkMacSystemFont, 'Segoe UI', Arial, sans-serif;
    color: #202124;
    box-sizing: border-box;
  }
  *, *::before, *::after {
    box-sizing: inherit;
  }
  .line-visualization {
    display: block;
    width: fit-content;
  }
  .line-visualization + .line-visualization {
    margin-top: 24px;
  }
  svg.lattice-svg {
    display: block;
    user-select: text;
    -webkit-user-select: text;
    white-space: pre;
    overflow: visible;
  }
  svg.lattice-svg text,
  .char-cell text,
  .node text,
  .node-label,
  .edge-label-text {
    user-select: text;
    -webkit-user-select: text;
  }
  /* Cut point zebra stripes */
  .cutpoint-zebra {
    transition: fill 0.2s;
  }
  /* Grid lines */
  .grid-tick {
    stroke: #e0e0e0;
    stroke-width: 1;
    stroke-dasharray: 2, 2;
  }
  /* Characters row */
  .char-cell {
    cursor: pointer;
    outline: none;
  }
  .char-cell .char-bg {
    fill: transparent;
    transition: fill 0.15s ease-in-out;
  }
  .char-cell text {
    font-size: 20px;
    fill: #202124;
    text-anchor: middle;
    dominant-baseline: middle;
    transition: fill 0.15s ease-in-out;
  }
  .char-cell.highlighted .char-bg,
  .char-cell:hover .char-bg,
  .char-cell:focus-visible .char-bg {
    fill: #fef7e0;
  }
  .char-cell.highlighted text,
  .char-cell:hover text,
  .char-cell:focus-visible text {
    fill: #e37400;
  }
  /* Nodes */
  .node {
    cursor: pointer;
    outline: none;
  }
  .node rect.node-box {
    fill: #e8e8f0;
    stroke: #5f6368;
    stroke-width: 1.5px;
    rx: 4px;
    ry: 4px;
    transition: all 0.15s ease-in-out;
  }
  .node text,
  .node .node-label,
  .node text tspan {
    font-size: 14px;
    fill: #202124;
    text-anchor: middle;
    dominant-baseline: middle;
  }
  /* Selected Node */
  .node.selected rect.node-box {
    fill: #e8f0fe;
    stroke: #1a73e8;
    stroke-width: 2.5px;
  }
  .node.selected text,
  .node.selected .node-label,
  .node.selected text tspan {
    fill: #174ea6;
    font-weight: bold;
  }
  /* Highlighted Node (on edge hover/focus) */
  .node.highlighted rect.node-box,
  .node:hover rect.node-box,
  .node:focus-visible rect.node-box {
    fill: #fef7e0;
    stroke: #e37400;
    stroke-width: 2.5px;
  }
  .node.highlighted text,
  .node.highlighted .node-label,
  .node.highlighted text tspan,
  .node:hover text,
  .node:hover .node-label,
  .node:hover text tspan,
  .node:focus-visible text,
  .node:focus-visible .node-label,
  .node:focus-visible text tspan {
    fill: #8c4500;
  }
  /* Both Selected and Highlighted Node */
  .node.selected.highlighted rect.node-box,
  .node.selected:hover rect.node-box,
  .node.selected:focus-visible rect.node-box {
    fill: #e8f0fe;
    stroke: #e37400;
    stroke-width: 2.5px;
  }
  .node.selected.highlighted text,
  .node.selected.highlighted .node-label,
  .node.selected.highlighted text tspan,
  .node.selected:hover text,
  .node.selected:hover .node-label,
  .node.selected:hover text tspan,
  .node.selected:focus-visible text,
  .node.selected:focus-visible .node-label,
  .node.selected:focus-visible text tspan {
    fill: #174ea6;
  }
  /* Edges */
  .edge {
    cursor: pointer;
    outline: none;
  }
  .edge path.edge-hit-area {
    fill: none;
    stroke: transparent;
    stroke-width: 14px;
    stroke-linecap: round;
    pointer-events: stroke;
  }
  .edge path.edge-path {
    fill: none;
    stroke: #c4c7c5;
    stroke-width: 1.2px;
    opacity: 0.45;
  }
  /* Incident Edge (on connected node hover/focus) */
  .edge.incident path.edge-path {
    stroke: #3c4043;
    stroke-width: 2px;
    opacity: 0.95;
  }
  /* Non-incident edges dimming when a node is hovered */
  .edges-group.has-incident .edge:not(.incident) path.edge-path {
    opacity: 0.2;
  }
  /* Selected Edge */
  .edge.selected path.edge-path {
    stroke: #1a73e8;
    stroke-width: 2.5px;
    opacity: 1;
  }
  /* Disallowed Edge */
  .edge.disallowed path.edge-path {
    stroke: #d93025;
    stroke-width: 1.5px;
    stroke-dasharray: 2, 2;
    opacity: 0.75;
  }
  /* Unreachable Edge */
  .edge.unreachable path.edge-path {
    stroke: #80868b;
    stroke-width: 1.5px;
    stroke-dasharray: 4, 3;
    opacity: 0.65;
  }
  /* Edge Highlighted */
  .edge.highlighted path.edge-path,
  .edge:hover path.edge-path,
  .edge:focus-visible path.edge-path,
  .edge-hover-overlay-path {
    fill: none;
    stroke: #e37400;
    stroke-width: 3.5px;
    opacity: 1;
  }
  .edge-hover-overlay-label {
    user-select: text;
    -webkit-user-select: text;
    pointer-events: auto;
  }
  .edge-hover-overlay-label .edge-label-badge {
    stroke: #e37400;
    stroke-width: 1.5px;
    fill: #ffffff;
    rx: 4px;
    ry: 4px;
  }
  .edge-hover-overlay-label .edge-label-text {
    fill: #8c4500;
    font-size: 13px;
    font-weight: 500;
    user-select: text;
    -webkit-user-select: text;
  }
  /* Edge Labels */
  .edge .edge-label-group,
  .edge-label-group {
    opacity: 0;
    pointer-events: none;
    transition: opacity 0.15s ease-in-out;
  }
  :host(.labels-always) .edge .edge-label-group,
  :host-context(.labels-always) .edge .edge-label-group,
  :host(.labels-always) .edge-label-group,
  :host-context(.labels-always) .edge-label-group,
  .edge.highlighted .edge-label-group,
  .edge:hover .edge-label-group,
  .edge:focus-visible .edge-label-group,
  .edge-label-group.highlighted,
  .edge-label-group:hover,
  .edge.incident .edge-label-group,
  .edge-label-group.incident {
    opacity: 1;
    pointer-events: auto;
  }
  .edge-label-badge {
    fill: #ffffff;
    stroke: #dadce0;
    stroke-width: 1px;
    rx: 4px;
    ry: 4px;
    transition: all 0.15s ease-in-out;
  }
  .edge-label-text {
    font-size: 13px;
    fill: #3c4043;
    text-anchor: middle;
    dominant-baseline: middle;
    font-weight: 500;
    transition: fill 0.15s ease-in-out;
    pointer-events: auto;
  }
  .edge.highlighted .edge-label-badge,
  .edge:hover .edge-label-badge,
  .edge:focus-visible .edge-label-badge,
  .edge-label-group.highlighted .edge-label-badge {
    stroke: #e37400;
    stroke-width: 1.5px;
    fill: #ffffff;
  }
  .edge.highlighted .edge-label-text,
  .edge:hover .edge-label-text,
  .edge:focus-visible .edge-label-text,
  .edge-label-group.highlighted .edge-label-text {
    fill: #8c4500;
  }
  .edge.selected .edge-label-badge,
  .edge-label-group.selected .edge-label-badge {
    stroke: #1a73e8;
  }
  .edge.selected .edge-label-text,
  .edge-label-group.selected .edge-label-text {
    fill: #174ea6;
  }
  .edge.selected.highlighted .edge-label-badge,
  .edge.selected:hover .edge-label-badge,
  .edge.selected:focus-visible .edge-label-badge,
  .edge-label-group.selected.highlighted .edge-label-badge {
    stroke: #e37400;
    stroke-width: 1.5px;
    fill: #ffffff;
  }
  .edge.selected.highlighted .edge-label-text,
  .edge.selected:hover .edge-label-text,
  .edge.selected:focus-visible .edge-label-text,
  .edge-label-group.selected.highlighted .edge-label-text {
    fill: #8c4500;
  }
  /* Modal Dialog */
  .modal-dialog {
    border: none;
    border-radius: 8px;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.25);
    padding: 0;
    max-width: 480px;
    width: 90%;
  }
  .modal-dialog::backdrop {
    background: rgba(32, 33, 36, 0.5);
  }
  .modal-card {
    display: flex;
    flex-direction: column;
    background: #ffffff;
    border-radius: 8px;
    overflow: hidden;
  }
  .modal-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 12px 16px;
    background: #f8f9fa;
    border-bottom: 1px solid #dadce0;
  }
  .modal-header h3 {
    margin: 0;
    font-size: 16px;
    font-weight: 600;
    color: #202124;
  }
  .modal-close-btn {
    border: none;
    background: transparent;
    font-size: 20px;
    line-height: 1;
    color: #5f6368;
    cursor: pointer;
    padding: 4px 8px;
    border-radius: 4px;
  }
  .modal-close-btn:hover {
    background: #e8eaed;
  }
  .modal-body {
    padding: 16px;
    font-size: 14px;
    color: #3c4043;
    white-space: pre-wrap;
    word-break: break-word;
    max-height: 60vh;
    overflow-y: auto;
  }
`;

const STRUCTURAL_NODE_STYLES = `
  /* Unreachable Node */
  .node.unreachable rect.node-box {
    fill: #f8f9fa;
    stroke: #80868b;
    stroke-width: 1.5px;
    stroke-dasharray: 4, 3;
    opacity: 0.65;
  }
  .node.unreachable text,
  .node.unreachable .node-label,
  .node.unreachable text tspan {
    fill: #5f6368;
    opacity: 0.65;
  }
  /* Disallowed Node */
  .node.disallowed rect.node-box {
    fill: #fce8e6;
    stroke: #d93025;
    stroke-width: 1.5px;
    stroke-dasharray: 2, 2;
  }
  .node.disallowed text,
  .node.disallowed .node-label,
  .node.disallowed text tspan {
    fill: #c5221f;
  }
`;

// tslint:disable:enforce-name-casing
const CustomElementBase = (() => {
  function CustomElementBase(this: HTMLElement) {
    const ctor = (this && this.constructor) || CustomElementBase;
    return Reflect.construct(HTMLElement, [], ctor);
  }
  CustomElementBase.prototype = Object.create(HTMLElement.prototype, {
    constructor: {value: CustomElementBase, configurable: true, writable: true},
  });
  Object.setPrototypeOf(CustomElementBase, HTMLElement);
  return CustomElementBase as unknown as typeof HTMLElement;
})();
// tslint:enable:enforce-name-casing

/**
 * <subako-nlp-text-lattice> Web Component.
 */
export class SubakoNlpTextLattice extends CustomElementBase {
  private dataInternal: LatticeData | null = null;
  private modalEl!: HTMLDialogElement;
  private modalTitleEl!: HTMLHeadingElement;
  private modalBodyEl!: HTMLDivElement;

  constructor() {
    super();
    this.attachShadow({mode: 'open'});
  }

  static get observedAttributes(): string[] {
    return ['data-lattice'];
  }

  get lattice(): LatticeData | null {
    return this.dataInternal;
  }

  set lattice(value: LatticeData | string | null) {
    if (typeof value === 'string') {
      try {
        this.dataInternal = JSON.parse(value) as LatticeData;
      } catch (err) {
        console.error('Failed to parse lattice JSON string', err);
        this.dataInternal = null;
      }
    } else {
      this.dataInternal = value;
    }
    this.render();
  }

  attributeChangedCallback(
    name: string,
    unusedOldValue: string | null,
    newValue: string | null,
  ): void {
    if (name === 'data-lattice') {
      if (newValue !== null && newValue.trim() !== '') {
        try {
          this.dataInternal = JSON.parse(newValue) as LatticeData;
        } catch (err) {
          console.error(`Failed to parse ${name} attribute`, err);
          this.dataInternal = null;
        }
      } else {
        this.dataInternal = null;
      }
      this.render();
    }
  }

  connectedCallback(): void {
    this.initShadowDom();
    if (this.dataInternal === null && this.hasAttribute('data-lattice')) {
      const attr = this.getAttribute('data-lattice');
      this.attributeChangedCallback('data-lattice', null, attr);
    } else if (this.dataInternal === null) {
      const scriptEl = this.querySelector('script[type="application/json"]');
      if (scriptEl && scriptEl.textContent) {
        this.lattice = scriptEl.textContent;
      } else {
        queueMicrotask(() => {
          if (this.dataInternal === null && this.isConnected) {
            if (this.hasAttribute('data-lattice')) {
              this.attributeChangedCallback(
                'data-lattice',
                null,
                this.getAttribute('data-lattice'),
              );
            } else {
              const el = this.querySelector('script[type="application/json"]');
              if (el && el.textContent) {
                this.lattice = el.textContent;
              }
            }
          }
        });
      }
    } else if (this.dataInternal) {
      this.render();
    }
  }

  private initShadowDom(): void {
    if (this.modalEl) return;

    const styleEl = document.createElement('style');
    styleEl.textContent = STYLES;

    const customStylesEl = document.createElement('style');
    customStylesEl.className = 'custom-node-box-styles';

    // Modal dialog
    this.modalEl = document.createElement('dialog');
    this.modalEl.className = 'modal-dialog';

    const modalCard = document.createElement('div');
    modalCard.className = 'modal-card';

    const modalHeader = document.createElement('div');
    modalHeader.className = 'modal-header';

    this.modalTitleEl = document.createElement('h3');
    this.modalTitleEl.className = 'modal-title';
    this.modalTitleEl.textContent = 'Details';

    const closeBtn = document.createElement('button');
    closeBtn.type = 'button';
    closeBtn.className = 'modal-close-btn';
    closeBtn.setAttribute('aria-label', 'Close');
    closeBtn.textContent = '×';
    closeBtn.addEventListener('click', () => {
      this.modalEl.close();
    });

    modalHeader.appendChild(this.modalTitleEl);
    modalHeader.appendChild(closeBtn);

    this.modalBodyEl = document.createElement('div');
    this.modalBodyEl.className = 'modal-body';

    modalCard.appendChild(modalHeader);
    modalCard.appendChild(this.modalBodyEl);
    this.modalEl.appendChild(modalCard);

    this.modalEl.addEventListener('click', (e) => {
      if (e.target === this.modalEl) {
        this.modalEl.close();
      }
    });

    this.shadowRoot!.appendChild(styleEl);
    this.shadowRoot!.appendChild(customStylesEl);
    this.shadowRoot!.appendChild(this.modalEl);
  }

  private showModal(title: string, content: string): void {
    this.modalTitleEl.textContent = title;
    this.modalBodyEl.textContent = content;
    if (this.modalEl.open) {
      this.modalEl.close();
    }
    this.modalEl.showModal();
  }

  private render(): void {
    this.initShadowDom();
    let customStyleEl = this.shadowRoot!.querySelector(
      'style.custom-node-box-styles',
    ) as HTMLStyleElement | null;
    if (!customStyleEl) {
      customStyleEl = document.createElement('style');
      customStyleEl.className = 'custom-node-box-styles';
      this.shadowRoot!.insertBefore(customStyleEl, this.modalEl);
    }
    let customCss = '';
    let customStructuralCss = '';
    if (this.dataInternal?.lattice?.nodeBoxStyles) {
      for (const [cls, styleStr] of Object.entries(
        this.dataInternal.lattice.nodeBoxStyles,
      )) {
        const rule = `.node.${cls} rect.node-box { ${styleStr} }\n`;
        if (cls === 'disallowed' || cls === 'unreachable') {
          customStructuralCss += rule;
        } else {
          customCss += rule;
        }
      }
    }
    customCss += STRUCTURAL_NODE_STYLES + customStructuralCss;
    customStyleEl.replaceChildren(document.createTextNode(customCss));

    const oldLines = this.shadowRoot!.querySelectorAll('.line-visualization');
    for (let i = 0; i < oldLines.length; i++) {
      oldLines[i].remove();
    }

    if (!this.dataInternal || !this.dataInternal.lattice) {
      return;
    }

    const showEdgeLabelsAlways =
      this.dataInternal.lattice.showEdgeLabels === 'always';
    this.classList.toggle('labels-always', showEdgeLabelsAlways);

    const lines = splitIntoLines(this.dataInternal);
    const fullyConnected = Boolean(this.dataInternal.lattice.fullyConnected);

    const fullText = this.dataInternal.lattice.text ?? '';
    const allCodePoints = toCodePoints(fullText);
    const globalUnreachableNodes = computeUnreachableNodes(
      this.dataInternal.nodes ?? [],
      this.dataInternal.edges ?? [],
      allCodePoints.length,
      fullyConnected,
    );

    for (const line of lines) {
      const lineBox = this.renderLineVisualization(
        line,
        fullyConnected,
        globalUnreachableNodes,
      );
      this.shadowRoot!.insertBefore(lineBox, this.modalEl);
    }
  }

  private renderZebraStripes(
    cutPoints: number[],
    colX: number[],
    totalSvgHeight: number,
  ): SVGGElement {
    const zebraGroup = document.createElementNS(
      'http://www.w3.org/2000/svg',
      'g',
    );
    zebraGroup.setAttribute('class', 'zebra-backgrounds');
    for (let cpIdx = 0; cpIdx < cutPoints.length - 1; cpIdx++) {
      const startPos = cutPoints[cpIdx];
      const endPos = cutPoints[cpIdx + 1];
      const startX = colX[startPos];
      const endX = colX[endPos];
      const width = endX - startX;
      const rect = document.createElementNS(
        'http://www.w3.org/2000/svg',
        'rect',
      );
      rect.setAttribute('class', 'cutpoint-zebra');
      rect.setAttribute('x', `${startX}`);
      rect.setAttribute('y', '0');
      rect.setAttribute('width', `${width}`);
      rect.setAttribute('height', `${totalSvgHeight}`);
      rect.setAttribute('fill', cpIdx % 2 === 1 ? '#f8f9fa' : '#ffffff');
      zebraGroup.appendChild(rect);
    }
    return zebraGroup;
  }

  private renderTextHeader(
    line: LineData,
    lineNodes: LineNodeItem[],
    colX: number[],
    totalSvgHeight: number,
  ): {charGroup: SVGGElement; textSegments: TextSegmentInfo[]} {
    const charGroup = document.createElementNS(
      'http://www.w3.org/2000/svg',
      'g',
    );
    charGroup.setAttribute('class', 'char-row text-header-group');

    const m = line.codePoints.length;
    const boundarySet = new Set<number>([0, m]);
    for (const node of lineNodes) {
      boundarySet.add(node.begin);
      boundarySet.add(node.end);
    }
    const boundaries = Array.from(boundarySet).sort((a, b) => a - b);

    for (const b of boundaries) {
      const tick = document.createElementNS(
        'http://www.w3.org/2000/svg',
        'line',
      );
      tick.setAttribute('class', 'grid-tick');
      tick.setAttribute('x1', `${colX[b]}`);
      tick.setAttribute('y1', '0');
      tick.setAttribute('x2', `${colX[b]}`);
      tick.setAttribute('y2', `${totalSvgHeight}`);
      charGroup.appendChild(tick);
    }

    const textSegments: TextSegmentInfo[] = [];
    const charRowY = 29;

    for (let i = 0; i < boundaries.length - 1; i++) {
      const segBegin = boundaries[i];
      const segEnd = boundaries[i + 1];
      const segLeft = colX[segBegin];
      const segRight = colX[segEnd];
      const segW = segRight - segLeft;
      const segMid = (segLeft + segRight) / 2;
      const segText = line.codePoints.slice(segBegin, segEnd).join('');

      const segCell = document.createElementNS(
        'http://www.w3.org/2000/svg',
        'g',
      );
      segCell.setAttribute('class', 'char-cell text-segment');
      segCell.setAttribute('data-begin', `${segBegin}`);
      segCell.setAttribute('data-end', `${segEnd}`);
      segCell.setAttribute('data-char-index', `${segBegin}`);
      segCell.setAttribute('tabindex', '0');
      segCell.setAttribute('role', 'button');
      segCell.setAttribute(
        'aria-label',
        `Text segment [${segBegin}, ${segEnd}): ${segText}`,
      );

      const bgRect = document.createElementNS(
        'http://www.w3.org/2000/svg',
        'rect',
      );
      bgRect.setAttribute('class', 'char-bg');
      bgRect.setAttribute('x', `${segLeft + 1}`);
      bgRect.setAttribute('y', '2');
      bgRect.setAttribute('width', `${Math.max(0, segW - 2)}`);
      bgRect.setAttribute('height', '54');
      bgRect.setAttribute('rx', '4');
      bgRect.setAttribute('ry', '4');
      segCell.appendChild(bgRect);

      const textEl = document.createElementNS(
        'http://www.w3.org/2000/svg',
        'text',
      );
      textEl.setAttribute('x', `${segMid}`);
      textEl.setAttribute('y', `${charRowY}`);
      textEl.textContent = segText;
      segCell.appendChild(textEl);

      charGroup.appendChild(segCell);
      textSegments.push({begin: segBegin, end: segEnd, element: segCell});
    }

    return {charGroup, textSegments};
  }

  private computeEdgePorts(
    lineEdges: LineEdgeItem[],
    nodeCoords: Map<number, NodeCoordinate>,
    lineNodes: LineNodeItem[],
  ): {
    srcPortYMap: Map<number, number>;
    dstPortYMap: Map<number, number>;
    outgoingEdgesByNode: Map<number, number[]>;
    incomingEdgesByNode: Map<number, number[]>;
  } {
    const outgoingEdgesByNode = new Map<number, number[]>();
    const incomingEdgesByNode = new Map<number, number[]>();
    for (let eIdx = 0; eIdx < lineEdges.length; eIdx++) {
      const e = lineEdges[eIdx];
      if (!outgoingEdgesByNode.has(e.from)) {
        outgoingEdgesByNode.set(e.from, []);
      }
      outgoingEdgesByNode.get(e.from)!.push(eIdx);

      if (!incomingEdgesByNode.has(e.to)) {
        incomingEdgesByNode.set(e.to, []);
      }
      incomingEdgesByNode.get(e.to)!.push(eIdx);
    }

    const srcPortYMap = new Map<number, number>();
    const dstPortYMap = new Map<number, number>();

    // For each source node, distribute outgoing edge ports along right edge
    for (const [srcNodeIdx, outEdges] of outgoingEdgesByNode.entries()) {
      const srcCoords = nodeCoords.get(srcNodeIdx);
      if (!srcCoords) continue;
      outEdges.sort((a, b) => {
        const dstA = nodeCoords.get(lineEdges[a].to);
        const dstB = nodeCoords.get(lineEdges[b].to);
        const dstYA = dstA ? dstA.y + dstA.h / 2 : 0;
        const dstYB = dstB ? dstB.y + dstB.h / 2 : 0;
        if (dstYA !== dstYB) return dstYA - dstYB;
        const dstXA = dstA ? dstA.x : 0;
        const dstXB = dstB ? dstB.x : 0;
        if (dstXA !== dstXB) return dstXA - dstXB;
        return a - b;
      });

      const k = outEdges.length;
      const midY = srcCoords.y + srcCoords.h / 2;
      if (k === 1) {
        srcPortYMap.set(outEdges[0], midY);
      } else if (k > 1) {
        const spacing = Math.min(7, (srcCoords.h - 8) / (k - 1));
        const startY = midY - ((k - 1) * spacing) / 2;
        for (let i = 0; i < k; i++) {
          srcPortYMap.set(outEdges[i], startY + i * spacing);
        }
      }
    }

    // For each target node, distribute incoming edge ports along left edge
    for (const [dstNodeIdx, inEdges] of incomingEdgesByNode.entries()) {
      const dstCoords = nodeCoords.get(dstNodeIdx);
      if (!dstCoords) continue;
      inEdges.sort((a, b) => {
        const srcA = nodeCoords.get(lineEdges[a].from);
        const srcB = nodeCoords.get(lineEdges[b].from);
        const srcYA = srcA ? srcA.y + srcA.h / 2 : 0;
        const srcYB = srcB ? srcB.y + srcB.h / 2 : 0;
        if (srcYA !== srcYB) return srcYA - srcYB;
        const srcXA = srcA ? srcA.x + srcA.w : 0;
        const srcXB = srcB ? srcB.x + srcB.w : 0;
        if (srcXA !== srcXB) return srcXA - srcXB;
        return a - b;
      });

      const k = inEdges.length;
      const midY = dstCoords.y + dstCoords.h / 2;
      if (k === 1) {
        dstPortYMap.set(inEdges[0], midY);
      } else if (k > 1) {
        const spacing = Math.min(7, (dstCoords.h - 8) / (k - 1));
        const startY = midY - ((k - 1) * spacing) / 2;
        for (let j = 0; j < k; j++) {
          dstPortYMap.set(inEdges[j], startY + j * spacing);
        }
      }
    }

    // Align ports for adjacent same-track nodes to stay strictly horizontal
    for (let eIdx = 0; eIdx < lineEdges.length; eIdx++) {
      const e = lineEdges[eIdx];
      const src = nodeCoords.get(e.from);
      const dst = nodeCoords.get(e.to);
      if (!src || !dst) continue;
      if (
        src.track === dst.track &&
        lineNodes[e.from].end === lineNodes[e.to].begin
      ) {
        const sPortY = srcPortYMap.get(eIdx) ?? src.y + src.h / 2;
        const dPortY = dstPortYMap.get(eIdx) ?? dst.y + dst.h / 2;
        const alignedY = (sPortY + dPortY) / 2;
        srcPortYMap.set(eIdx, alignedY);
        dstPortYMap.set(eIdx, alignedY);
      }
    }

    return {srcPortYMap, dstPortYMap, outgoingEdgesByNode, incomingEdgesByNode};
  }

  private computeEdgePathAndLabelPosition(
    src: NodeCoordinate,
    dst: NodeCoordinate,
    srcPortY: number,
    dstPortY: number,
    srcNode: LineNodeItem,
    dstNode: LineNodeItem,
  ): {path: string; labelX: number; labelY: number} {
    const srcRight = src.x + src.w;
    const dstLeft = dst.x;

    if (src.track === dst.track && srcNode.end === dstNode.begin) {
      // Adjacent nodes on the same track: clean straight horizontal line
      return {
        path: `M ${srcRight} ${srcPortY} L ${dstLeft} ${dstPortY}`,
        labelX: (srcRight + dstLeft) / 2,
        labelY: srcPortY - 14,
      };
    }

    if (src.track === dst.track && dstLeft > srcRight) {
      // Non-adjacent on same track: arch over top of intervening nodes
      const leapSpan = Math.max(1, dstNode.begin - srcNode.end);
      const archHeight = 16 + leapSpan * 8;
      const midX = (srcRight + dstLeft) / 2;
      return {
        path: `M ${srcRight} ${src.y} Q ${midX} ${src.y - archHeight * 2} ${dstLeft} ${dst.y}`,
        labelX: midX,
        labelY: src.y - archHeight * 2 - 8,
      };
    }

    if (dstLeft >= srcRight) {
      // Cross-track forward transition: smooth cubic Bézier S-curve with horizontal stubs
      const dx = dstLeft - srcRight;
      const dy = dstPortY - srcPortY;
      const stubLen = Math.max(0, Math.min(10, dx * 0.2));
      const stubXSrc = srcRight + stubLen;
      const stubXDst = dstLeft - stubLen;
      const curveDx = stubXDst - stubXSrc;
      const trackDiff = Math.abs(src.track - dst.track);
      const laneBias = Math.min(0.18, trackDiff * 0.06);
      const t1 = 0.5 + laneBias;
      const t2 = 0.5 - laneBias;
      const c1x = stubXSrc + curveDx * t1;
      const c2x = stubXDst - curveDx * t2;
      const midX = (srcRight + dstLeft) / 2;
      const midY = (srcPortY + dstPortY) / 2;
      const len = Math.max(1, Math.hypot(dx, dy));
      const normalX = -dy / len;
      const normalY = dx / len;
      const offsetDist = 14;
      return {
        path: `M ${srcRight} ${srcPortY} L ${stubXSrc} ${srcPortY} C ${c1x} ${srcPortY}, ${c2x} ${dstPortY}, ${stubXDst} ${dstPortY} L ${dstLeft} ${dstPortY}`,
        labelX: midX + normalX * offsetDist,
        labelY: midY + normalY * offsetDist,
      };
    }

    // Overlapping or backward transition
    const bow = Math.max(20, Math.abs(dstPortY - srcPortY) * 0.4);
    return {
      path: `M ${srcRight} ${srcPortY} C ${srcRight + bow} ${srcPortY}, ${dstLeft - bow} ${dstPortY}, ${dstLeft} ${dstPortY}`,
      labelX: srcRight + bow + 14,
      labelY: (srcPortY + dstPortY) / 2,
    };
  }

  private renderEdges(
    lineNodes: LineNodeItem[],
    lineEdges: LineEdgeItem[],
    nodeCoords: Map<number, NodeCoordinate>,
    unreachableLocalEdges: Set<number>,
  ): EdgeRenderingResult {
    const {srcPortYMap, dstPortYMap, outgoingEdgesByNode, incomingEdgesByNode} =
      this.computeEdgePorts(lineEdges, nodeCoords, lineNodes);

    const edgesGroup = document.createElementNS(
      'http://www.w3.org/2000/svg',
      'g',
    );
    edgesGroup.setAttribute('class', 'edges-group');

    const edgeLabelsGroup = document.createElementNS(
      'http://www.w3.org/2000/svg',
      'g',
    );
    edgeLabelsGroup.setAttribute('class', 'edge-labels-group');

    const edgeElements: SVGGElement[] = [];
    const unselectedEdgeEls: SVGGElement[] = [];
    const selectedEdgeEls: SVGGElement[] = [];
    const edgeLabelMap = new Map<SVGGElement, EdgeLabelInfo>();

    for (let eIdx = 0; eIdx < lineEdges.length; eIdx++) {
      const e = lineEdges[eIdx];
      const src = nodeCoords.get(e.from);
      const dst = nodeCoords.get(e.to);
      if (!src || !dst) continue;

      const edgeG = document.createElementNS('http://www.w3.org/2000/svg', 'g');
      let edgeClasses = 'edge';
      if (e.cssClasses) {
        edgeClasses += ' ' + e.cssClasses.join(' ');
      }
      if (unreachableLocalEdges.has(eIdx)) {
        edgeClasses += ' unreachable';
      }
      edgeG.setAttribute('class', edgeClasses);
      edgeG.setAttribute('tabindex', '0');
      edgeG.setAttribute('role', 'button');
      edgeG.setAttribute(
        'aria-label',
        `Edge from ${lineNodes[e.from].label} to ${lineNodes[e.to].label}${
          e.label ? ': ' + e.label : ''
        }`,
      );

      const srcPortY = srcPortYMap.get(eIdx) ?? src.y + src.h / 2;
      const dstPortY = dstPortYMap.get(eIdx) ?? dst.y + dst.h / 2;

      const {
        path: d,
        labelX,
        labelY,
      } = this.computeEdgePathAndLabelPosition(
        src,
        dst,
        srcPortY,
        dstPortY,
        lineNodes[e.from],
        lineNodes[e.to],
      );

      const hitAreaEl = document.createElementNS(
        'http://www.w3.org/2000/svg',
        'path',
      );
      hitAreaEl.setAttribute('class', 'edge-hit-area');
      hitAreaEl.setAttribute('d', d);
      hitAreaEl.setAttribute('fill', 'none');
      hitAreaEl.setAttribute('stroke', 'transparent');
      hitAreaEl.setAttribute('stroke-width', '14');
      hitAreaEl.setAttribute('stroke-linecap', 'round');
      edgeG.appendChild(hitAreaEl);

      const pathEl = document.createElementNS(
        'http://www.w3.org/2000/svg',
        'path',
      );
      pathEl.setAttribute('class', 'edge-path');
      pathEl.setAttribute('d', d);
      edgeG.appendChild(pathEl);

      if (e.label) {
        const isSelected = !!e.cssClasses?.includes('selected');
        const labelG = document.createElementNS(
          'http://www.w3.org/2000/svg',
          'g',
        );
        let labelClasses = 'edge-label-group';
        if (isSelected) {
          labelClasses += ' selected';
        }
        labelG.setAttribute('class', labelClasses);

        const labelWidth = computeEdgeLabelVisualWidth(e.label) + 8;
        const labelHeight = 18;

        const badge = document.createElementNS(
          'http://www.w3.org/2000/svg',
          'rect',
        );
        badge.setAttribute('class', 'edge-label-badge');
        badge.setAttribute('x', `${labelX - labelWidth / 2}`);
        badge.setAttribute('y', `${labelY - labelHeight / 2}`);
        badge.setAttribute('width', `${labelWidth}`);
        badge.setAttribute('height', `${labelHeight}`);
        badge.setAttribute('rx', '4');
        badge.setAttribute('ry', '4');

        const text = document.createElementNS(
          'http://www.w3.org/2000/svg',
          'text',
        );
        text.setAttribute('class', 'edge-label-text');
        text.setAttribute('x', `${labelX}`);
        text.setAttribute('y', `${labelY}`);
        text.textContent = e.label;

        labelG.appendChild(badge);
        labelG.appendChild(text);

        if (e.modal || e.tooltip) {
          const modalText = e.modal ?? e.tooltip!;
          labelG.style.cursor = 'pointer';
          labelG.addEventListener('click', (evt) => {
            evt.stopPropagation();
            this.showModal(`Edge: ${e.label ?? 'Details'}`, modalText);
          });
        }

        edgeLabelsGroup.appendChild(labelG);

        edgeLabelMap.set(edgeG, {
          x: labelX,
          y: labelY,
          w: labelWidth,
          h: labelHeight,
          text: e.label,
          modal: e.modal ?? e.tooltip,
          tooltip: e.tooltip ?? e.modal,
          labelG,
        });
      }

      const edgeTip = e.tooltip ?? e.modal;
      if (edgeTip) {
        const titleEl = document.createElementNS(
          'http://www.w3.org/2000/svg',
          'title',
        );
        titleEl.textContent = edgeTip;
        edgeG.appendChild(titleEl);
      }

      if (e.modal || e.tooltip) {
        const modalText = e.modal ?? e.tooltip!;
        edgeG.addEventListener('click', (evt) => {
          evt.stopPropagation();
          this.showModal(`Edge: ${e.label ?? 'Details'}`, modalText);
        });
        edgeG.addEventListener('keydown', (evt) => {
          if (evt.key === 'Enter' || evt.key === ' ') {
            evt.preventDefault();
            this.showModal(`Edge: ${e.label ?? 'Details'}`, modalText);
          }
        });
      }

      edgeG.dataset['fromIndex'] = `${e.from}`;
      edgeG.dataset['toIndex'] = `${e.to}`;

      const isSelected = !!e.cssClasses?.includes('selected');
      if (isSelected) {
        selectedEdgeEls.push(edgeG);
      } else {
        unselectedEdgeEls.push(edgeG);
      }
      edgeElements.push(edgeG);
    }

    for (const el of unselectedEdgeEls) {
      edgesGroup.appendChild(el);
    }
    for (const el of selectedEdgeEls) {
      edgesGroup.appendChild(el);
    }

    const edgeHoverOverlay = document.createElementNS(
      'http://www.w3.org/2000/svg',
      'g',
    );
    edgeHoverOverlay.setAttribute('class', 'edge-hover-overlay');
    edgeHoverOverlay.setAttribute('pointer-events', 'none');
    const overlayPath = document.createElementNS(
      'http://www.w3.org/2000/svg',
      'path',
    );
    overlayPath.setAttribute('class', 'edge-hover-overlay-path');
    overlayPath.setAttribute('d', '');
    edgeHoverOverlay.appendChild(overlayPath);

    const overlayLabel = document.createElementNS(
      'http://www.w3.org/2000/svg',
      'g',
    );
    overlayLabel.setAttribute('class', 'edge-hover-overlay-label');
    overlayLabel.style.display = 'none';

    const overlayBadge = document.createElementNS(
      'http://www.w3.org/2000/svg',
      'rect',
    );
    overlayBadge.setAttribute('class', 'edge-label-badge');
    overlayBadge.setAttribute('rx', '4');
    overlayBadge.setAttribute('ry', '4');
    overlayLabel.appendChild(overlayBadge);

    const overlayText = document.createElementNS(
      'http://www.w3.org/2000/svg',
      'text',
    );
    overlayText.setAttribute('class', 'edge-label-text');
    overlayLabel.appendChild(overlayText);

    edgeHoverOverlay.appendChild(overlayLabel);

    return {
      edgesGroup,
      edgeLabelsGroup,
      edgeHoverOverlay,
      overlayPath,
      overlayLabel,
      overlayBadge,
      overlayText,
      edgeElements,
      edgeLabelMap,
      outgoingEdgesByNode,
      incomingEdgesByNode,
    };
  }

  private renderNodes(
    lineNodes: LineNodeItem[],
    nodeCoords: Map<number, NodeCoordinate>,
    unreachableLocalNodes: Set<number>,
  ): {nodesGroup: SVGGElement; nodeElements: Map<number, SVGGElement>} {
    const nodesGroup = document.createElementNS(
      'http://www.w3.org/2000/svg',
      'g',
    );
    nodesGroup.setAttribute('class', 'nodes-group');
    const nodeElements = new Map<number, SVGGElement>();

    for (let nIdx = 0; nIdx < lineNodes.length; nIdx++) {
      const node = lineNodes[nIdx];
      const coords = nodeCoords.get(nIdx);
      if (!coords) continue;

      const nodeG = document.createElementNS('http://www.w3.org/2000/svg', 'g');
      let nodeClasses = 'node';
      if (node.cssClasses) {
        nodeClasses += ' ' + node.cssClasses.join(' ');
      }
      if (unreachableLocalNodes.has(nIdx)) {
        nodeClasses += ' unreachable';
      }
      nodeG.setAttribute('class', nodeClasses);
      nodeG.setAttribute('tabindex', '0');
      nodeG.setAttribute('role', 'button');
      nodeG.setAttribute(
        'aria-label',
        `Node: ${node.label}, span [${node.begin}, ${node.end})`,
      );

      const rect = document.createElementNS(
        'http://www.w3.org/2000/svg',
        'rect',
      );
      rect.setAttribute('class', 'node-box');
      rect.setAttribute('x', `${coords.x}`);
      rect.setAttribute('y', `${coords.y}`);
      rect.setAttribute('width', `${coords.w}`);
      rect.setAttribute('height', `${coords.h}`);
      rect.setAttribute('rx', '4');
      rect.setAttribute('ry', '4');
      nodeG.appendChild(rect);

      const text = document.createElementNS(
        'http://www.w3.org/2000/svg',
        'text',
      );
      text.setAttribute('class', 'node-label');
      text.setAttribute('x', `${coords.x + coords.w / 2}`);
      text.setAttribute('y', `${coords.y + coords.h / 2}`);

      const labelLines = node.label ? node.label.split('\n') : [''];
      if (labelLines.length <= 1) {
        text.textContent = node.label;
      } else {
        const numLines = labelLines.length;
        const lineHeight = coords.h > 54 ? 16 : 18;
        const startY =
          coords.y + coords.h / 2 - ((numLines - 1) * lineHeight) / 2;
        for (let i = 0; i < numLines; i++) {
          const tspan = document.createElementNS(
            'http://www.w3.org/2000/svg',
            'tspan',
          );
          tspan.setAttribute('x', `${coords.x + coords.w / 2}`);
          tspan.setAttribute('y', `${startY + i * lineHeight}`);
          tspan.textContent = labelLines[i];
          text.appendChild(tspan);
        }
      }
      nodeG.appendChild(text);

      const nodeTip = node.tooltip ?? node.modal;
      if (nodeTip) {
        const titleEl = document.createElementNS(
          'http://www.w3.org/2000/svg',
          'title',
        );
        titleEl.textContent = nodeTip;
        nodeG.appendChild(titleEl);
      }

      if (node.modal || node.tooltip) {
        const modalText = node.modal ?? node.tooltip!;
        nodeG.addEventListener('click', (evt) => {
          evt.stopPropagation();
          this.showModal(`Node: ${node.label}`, modalText);
        });
        nodeG.addEventListener('keydown', (evt) => {
          if (evt.key === 'Enter' || evt.key === ' ') {
            evt.preventDefault();
            this.showModal(`Node: ${node.label}`, modalText);
          }
        });
      }

      nodesGroup.appendChild(nodeG);
      nodeElements.set(nIdx, nodeG);
    }

    return {nodesGroup, nodeElements};
  }

  private setupInteractiveHover(
    svg: SVGSVGElement,
    lineNodes: LineNodeItem[],
    textSegments: TextSegmentInfo[],
    nodeElements: Map<number, SVGGElement>,
    edges: EdgeRenderingResult,
  ): void {
    const {
      edgesGroup,
      edgeElements,
      edgeLabelMap,
      overlayPath,
      overlayLabel,
      overlayBadge,
      overlayText,
      outgoingEdgesByNode,
      incomingEdgesByNode,
    } = edges;

    const highlightSpan = (begin: number, end: number) => {
      for (const seg of textSegments) {
        if (seg.begin < end && seg.end > begin) {
          seg.element.classList.add('highlighted');
        }
      }
    };
    const unhighlightSpan = (begin: number, end: number) => {
      for (const seg of textSegments) {
        if (seg.begin < end && seg.end > begin) {
          seg.element.classList.remove('highlighted');
        }
      }
    };

    // Node Hover/Focus highlighting
    for (let nIdx = 0; nIdx < lineNodes.length; nIdx++) {
      const node = lineNodes[nIdx];
      const nodeEl = nodeElements.get(nIdx);
      if (!nodeEl) continue;

      const highlightNode = () => {
        nodeEl.classList.add('highlighted');
        highlightSpan(node.begin, node.end);
        let hasIncident = false;
        for (const eIdx of outgoingEdgesByNode.get(nIdx) ?? []) {
          const edgeEl = edgeElements[eIdx];
          edgeEl?.classList.add('incident');
          if (edgeEl && edgeLabelMap.has(edgeEl)) {
            edgeLabelMap.get(edgeEl)!.labelG.classList.add('incident');
          }
          hasIncident = true;
        }
        for (const eIdx of incomingEdgesByNode.get(nIdx) ?? []) {
          const edgeEl = edgeElements[eIdx];
          edgeEl?.classList.add('incident');
          if (edgeEl && edgeLabelMap.has(edgeEl)) {
            edgeLabelMap.get(edgeEl)!.labelG.classList.add('incident');
          }
          hasIncident = true;
        }
        if (hasIncident) {
          edgesGroup.classList.add('has-incident');
        }
      };
      const unhighlightNode = () => {
        nodeEl.classList.remove('highlighted');
        unhighlightSpan(node.begin, node.end);
        for (const eIdx of outgoingEdgesByNode.get(nIdx) ?? []) {
          const edgeEl = edgeElements[eIdx];
          edgeEl?.classList.remove('incident');
          if (edgeEl && edgeLabelMap.has(edgeEl)) {
            edgeLabelMap.get(edgeEl)!.labelG.classList.remove('incident');
          }
        }
        for (const eIdx of incomingEdgesByNode.get(nIdx) ?? []) {
          const edgeEl = edgeElements[eIdx];
          edgeEl?.classList.remove('incident');
          if (edgeEl && edgeLabelMap.has(edgeEl)) {
            edgeLabelMap.get(edgeEl)!.labelG.classList.remove('incident');
          }
        }
        edgesGroup.classList.remove('has-incident');
      };

      nodeEl.addEventListener('pointerenter', highlightNode);
      nodeEl.addEventListener('pointerleave', unhighlightNode);
      nodeEl.addEventListener('focus', highlightNode);
      nodeEl.addEventListener('blur', unhighlightNode);
    }

    // Text Segment Cell Hover/Focus highlighting
    for (const seg of textSegments) {
      const highlightSeg = () => {
        seg.element.classList.add('highlighted');
        for (let nIdx = 0; nIdx < lineNodes.length; nIdx++) {
          if (
            lineNodes[nIdx].begin < seg.end &&
            lineNodes[nIdx].end > seg.begin
          ) {
            nodeElements.get(nIdx)?.classList.add('highlighted');
          }
        }
      };
      const unhighlightSeg = () => {
        seg.element.classList.remove('highlighted');
        for (let nIdx = 0; nIdx < lineNodes.length; nIdx++) {
          if (
            lineNodes[nIdx].begin < seg.end &&
            lineNodes[nIdx].end > seg.begin
          ) {
            nodeElements.get(nIdx)?.classList.remove('highlighted');
          }
        }
      };
      seg.element.addEventListener('pointerenter', highlightSeg);
      seg.element.addEventListener('pointerleave', unhighlightSeg);
      seg.element.addEventListener('focus', highlightSeg);
      seg.element.addEventListener('blur', unhighlightSeg);
    }

    // Edge Hover/Focus highlighting
    let currentHoveredEdge: SVGGElement | null = null;
    let currentOverlayClickHandler: ((evt: MouseEvent) => void) | null = null;

    const unhighlightEdge = (edgeG: SVGGElement) => {
      edgeG.classList.remove('highlighted');
      const fromIdx = Number(edgeG.dataset['fromIndex']);
      const toIdx = Number(edgeG.dataset['toIndex']);
      nodeElements.get(fromIdx)?.classList.remove('highlighted');
      nodeElements.get(toIdx)?.classList.remove('highlighted');
      if (lineNodes[fromIdx]) {
        unhighlightSpan(lineNodes[fromIdx].begin, lineNodes[fromIdx].end);
      }
      if (lineNodes[toIdx]) {
        unhighlightSpan(lineNodes[toIdx].begin, lineNodes[toIdx].end);
      }
      overlayPath.setAttribute('d', '');
      const labelData = edgeLabelMap.get(edgeG);
      if (labelData) {
        labelData.labelG.classList.remove('highlighted');
      }
      overlayLabel.style.display = 'none';
      if (currentOverlayClickHandler) {
        overlayLabel.removeEventListener('click', currentOverlayClickHandler);
        currentOverlayClickHandler = null;
      }
      if (currentHoveredEdge === edgeG) {
        currentHoveredEdge = null;
      }
    };

    const highlightEdge = (edgeG: SVGGElement) => {
      if (currentHoveredEdge === edgeG) return;
      if (currentHoveredEdge) {
        unhighlightEdge(currentHoveredEdge);
      }
      currentHoveredEdge = edgeG;
      edgeG.classList.add('highlighted');
      const fromIdx = Number(edgeG.dataset['fromIndex']);
      const toIdx = Number(edgeG.dataset['toIndex']);
      nodeElements.get(fromIdx)?.classList.add('highlighted');
      nodeElements.get(toIdx)?.classList.add('highlighted');
      if (lineNodes[fromIdx]) {
        highlightSpan(lineNodes[fromIdx].begin, lineNodes[fromIdx].end);
      }
      if (lineNodes[toIdx]) {
        highlightSpan(lineNodes[toIdx].begin, lineNodes[toIdx].end);
      }

      const visiblePath = edgeG.querySelector<SVGPathElement>('path.edge-path');
      const dAttr = visiblePath?.getAttribute('d');
      overlayPath.setAttribute('d', dAttr ?? '');

      const labelData = edgeLabelMap.get(edgeG);
      if (labelData) {
        labelData.labelG.classList.add('highlighted');
        overlayBadge.setAttribute('x', `${labelData.x - labelData.w / 2}`);
        overlayBadge.setAttribute('y', `${labelData.y - labelData.h / 2}`);
        overlayBadge.setAttribute('width', `${labelData.w}`);
        overlayBadge.setAttribute('height', `${labelData.h}`);
        overlayText.setAttribute('x', `${labelData.x}`);
        overlayText.setAttribute('y', `${labelData.y}`);
        overlayText.textContent = labelData.text;
        overlayLabel.style.display = '';

        if (currentOverlayClickHandler) {
          overlayLabel.removeEventListener('click', currentOverlayClickHandler);
          currentOverlayClickHandler = null;
        }
        if (labelData.modal) {
          overlayLabel.style.cursor = 'pointer';
          const modalText = labelData.modal;
          const labelText = labelData.text;
          currentOverlayClickHandler = (evt: MouseEvent) => {
            evt.stopPropagation();
            this.showModal(`Edge: ${labelText ?? 'Details'}`, modalText);
          };
          overlayLabel.addEventListener('click', currentOverlayClickHandler);
        } else {
          overlayLabel.style.cursor = '';
        }
      } else {
        overlayLabel.style.display = 'none';
      }
    };

    overlayLabel.addEventListener('pointerenter', () => {
      if (currentHoveredEdge) {
        highlightEdge(currentHoveredEdge);
      }
    });

    overlayLabel.addEventListener('pointerleave', (evt) => {
      const related = evt.relatedTarget as Node | null;
      if (
        currentHoveredEdge &&
        related &&
        (currentHoveredEdge === related || currentHoveredEdge.contains(related))
      ) {
        return;
      }
      if (currentHoveredEdge) {
        unhighlightEdge(currentHoveredEdge);
      }
    });

    for (const edgeG of edgeElements) {
      edgeG.addEventListener('pointerenter', () => {
        highlightEdge(edgeG);
      });
      edgeG.addEventListener('pointerleave', (evt) => {
        const related = evt.relatedTarget as Node | null;
        if (
          related &&
          (overlayLabel === related || overlayLabel.contains(related))
        ) {
          return;
        }
        if (currentHoveredEdge === edgeG) {
          unhighlightEdge(edgeG);
        }
      });
      edgeG.addEventListener('pointerdown', () => {
        edgeG.focus();
      });
      edgeG.addEventListener('focus', () => {
        highlightEdge(edgeG);
      });
      edgeG.addEventListener('blur', () => {
        if (currentHoveredEdge === edgeG) {
          unhighlightEdge(edgeG);
        }
      });
    }

    for (const [edgeG, labelData] of edgeLabelMap.entries()) {
      labelData.labelG.addEventListener('pointerenter', () => {
        highlightEdge(edgeG);
      });
      labelData.labelG.addEventListener('pointerleave', (evt) => {
        const related = evt.relatedTarget as Node | null;
        if (
          related &&
          (overlayLabel === related ||
            overlayLabel.contains(related) ||
            edgeG === related ||
            edgeG.contains(related))
        ) {
          return;
        }
        if (currentHoveredEdge === edgeG) {
          unhighlightEdge(edgeG);
        }
      });
    }

    svg.addEventListener('pointerleave', () => {
      if (currentHoveredEdge) {
        unhighlightEdge(currentHoveredEdge);
      }
      for (const nodeEl of nodeElements.values()) {
        nodeEl.classList.remove('highlighted');
      }
      for (const seg of textSegments) {
        seg.element.classList.remove('highlighted');
      }
      for (const edgeEl of edgeElements) {
        edgeEl.classList.remove('incident');
      }
      for (const labelData of edgeLabelMap.values()) {
        labelData.labelG.classList.remove('highlighted');
        labelData.labelG.classList.remove('incident');
      }
      edgesGroup.classList.remove('has-incident');
    });
  }

  private renderLineVisualization(
    line: LineData,
    fullyConnected: boolean,
    globalUnreachableNodes?: Set<number>,
  ): HTMLElement {
    const lineWrapper = document.createElement('div');
    lineWrapper.className = 'line-visualization';

    const m = line.codePoints.length;
    const lineNodes: LineNodeItem[] = line.nodes.map((n) => ({
      begin: n.localBegin,
      end: n.localEnd,
      label: n.node.label,
      modal: n.node.modal ?? n.node.tooltip,
      tooltip: n.node.tooltip ?? n.node.modal,
      cssClasses: n.node.cssClasses,
      globalIndex: n.globalIndex,
      node: n.node,
    }));

    // Synthesize edges if fullyConnected
    const lineEdges: LineEdgeItem[] = line.edges.map((e) => ({
      from: e.fromLocalIndex,
      to: e.toLocalIndex,
      label: e.edge.label,
      modal: e.edge.modal ?? e.edge.tooltip,
      tooltip: e.edge.tooltip ?? e.edge.modal,
      cssClasses: e.edge.cssClasses,
      globalIndex: e.globalIndex,
      edge: e.edge,
    }));

    if (fullyConnected) {
      const existing = new Set(lineEdges.map((e) => `${e.from}->${e.to}`));
      for (let u = 0; u < lineNodes.length; u++) {
        for (let v = 0; v < lineNodes.length; v++) {
          if (u !== v && lineNodes[u].end === lineNodes[v].begin) {
            const key = `${u}->${v}`;
            if (!existing.has(key)) {
              lineEdges.push({
                from: u,
                to: v,
                label: undefined,
                modal: undefined,
                cssClasses: [],
                globalIndex: -1,
                edge: {
                  from: lineNodes[u].globalIndex,
                  to: lineNodes[v].globalIndex,
                },
              });
              existing.add(key);
            }
          }
        }
      }
    }

    // Compute reachability
    let unreachableLocalNodes: Set<number>;
    if (globalUnreachableNodes) {
      unreachableLocalNodes = new Set<number>();
      for (let i = 0; i < lineNodes.length; i++) {
        if (globalUnreachableNodes.has(lineNodes[i].globalIndex)) {
          unreachableLocalNodes.add(i);
        }
      }
    } else {
      unreachableLocalNodes = computeUnreachableNodes(
        lineNodes,
        lineEdges,
        m,
        fullyConnected,
      );
    }
    const unreachableLocalEdges = computeUnreachableEdges(
      lineEdges,
      unreachableLocalNodes,
    );

    // Compute cut points
    const cutPoints = computeCutPoints(
      lineNodes,
      lineEdges,
      m,
      fullyConnected,
      unreachableLocalNodes,
    );

    // Track layout for nodes
    const tracks = assignTracks(lineNodes);

    // Calculate column coordinates
    const boundaryGaps = computeBoundaryGaps(
      m,
      lineNodes,
      lineEdges,
      DEFAULT_NODE_GAP_X,
    );
    const colWidths = calculateColumnWidths(
      line.codePoints,
      lineNodes,
      40,
      DEFAULT_NODE_GAP_X,
      lineEdges,
    );
    const paddingLeft = 0;
    const paddingRight = 0;
    const colX: number[] = [paddingLeft];
    for (let c = 0; c < m; c++) {
      colX.push(colX[c] + colWidths[c]);
    }
    const totalSvgWidth = colX[m] + paddingRight;

    // Vertical layout constants
    const nodeStartY = 64;
    const maxLabelLines = Math.max(
      1,
      ...lineNodes.map((n) => (n.label ? n.label.split('\n').length : 1)),
    );
    const nodeHeight = Math.max(54, maxLabelLines * 16 + 14);
    const trackGap = 10;
    const numTracks = Math.max(1, tracks.length);
    const totalSvgHeight =
      nodeStartY + numTracks * (nodeHeight + trackGap) + 16;

    // Node track lookup & coordinates map
    const nodeCoords = new Map<number, NodeCoordinate>();
    for (let t = 0; t < tracks.length; t++) {
      const y = nodeStartY + t * (nodeHeight + trackGap);
      for (const item of tracks[t]) {
        const localIdx = lineNodes.indexOf(item);
        const spanStart = colX[item.begin];
        const spanEnd = colX[item.end];
        const leftInset = (boundaryGaps[item.begin] ?? DEFAULT_NODE_GAP_X) / 2;
        const rightInset = (boundaryGaps[item.end] ?? DEFAULT_NODE_GAP_X) / 2;
        const x = spanStart + leftInset;
        const right = spanEnd - rightInset;
        const w = Math.max(20, right - x);
        nodeCoords.set(localIdx, {
          x,
          y,
          w,
          h: nodeHeight,
          track: t,
        });
      }
    }

    // Build SVG
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('class', 'lattice-svg');
    svg.setAttribute('width', `${totalSvgWidth}`);
    svg.setAttribute('height', `${totalSvgHeight}`);
    svg.setAttribute('viewBox', `0 0 ${totalSvgWidth} ${totalSvgHeight}`);

    // 1. Cut point zebra backgrounds
    const zebraGroup = this.renderZebraStripes(cutPoints, colX, totalSvgHeight);
    svg.appendChild(zebraGroup);

    // 2. Text header & grid ticks
    const {charGroup, textSegments} = this.renderTextHeader(
      line,
      lineNodes,
      colX,
      totalSvgHeight,
    );
    svg.appendChild(charGroup);

    // 3. Edge layout and SVG paths
    const edgeResult = this.renderEdges(
      lineNodes,
      lineEdges,
      nodeCoords,
      unreachableLocalEdges,
    );
    svg.appendChild(edgeResult.edgesGroup);

    // 4. Node boxes & text labels
    const {nodesGroup, nodeElements} = this.renderNodes(
      lineNodes,
      nodeCoords,
      unreachableLocalNodes,
    );
    svg.appendChild(nodesGroup);
    svg.appendChild(edgeResult.edgeLabelsGroup);
    svg.appendChild(edgeResult.edgeHoverOverlay);

    // 5. Hover overlay & event wiring
    this.setupInteractiveHover(
      svg,
      lineNodes,
      textSegments,
      nodeElements,
      edgeResult,
    );

    lineWrapper.appendChild(svg);
    return lineWrapper;
  }
}

if (!customElements.get('subako-nlp-text-lattice')) {
  customElements.define('subako-nlp-text-lattice', SubakoNlpTextLattice);
}

declare global {
  interface HTMLElementTagNameMap {
    'subako-nlp-text-lattice': SubakoNlpTextLattice;
  }
}
