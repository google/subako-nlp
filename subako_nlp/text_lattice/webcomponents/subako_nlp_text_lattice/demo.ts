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
 * @fileoverview Interactive demo for <subako-nlp-text-lattice> web component.
 */

import {SubakoNlpTextLattice} from './subako-nlp-text-lattice';
import {
  FOREIGN_TO_KANA_GOOGLE_LATTICE_DATA,
  MECARI_TOKYO_LATTICE_DATA,
} from './testdata/testdata';

function createDemo(): void {
  const style = document.createElement('style');
  style.textContent = `
    body {
      margin: 0;
      padding: 32px 24px;
      font-family: Roboto, -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
      background-color: #f8f9fa;
      color: #202124;
      line-height: 1.5;
    }

    .demo-container {
      max-width: 1280px;
      margin: 0 auto;
    }

    .demo-header {
      margin-bottom: 32px;
    }

    .demo-title {
      font-size: 28px;
      font-weight: 500;
      color: #1a73e8;
      margin: 0 0 8px 0;
    }

    .demo-subtitle {
      font-size: 15px;
      color: #5f6368;
      margin: 0;
    }

    .demo-section {
      background: #ffffff;
      border: 1px solid #dadce0;
      border-radius: 8px;
      padding: 24px;
      margin-bottom: 32px;
      box-shadow: 0 1px 3px rgba(60, 64, 67, 0.1);
    }

    .demo-section h2 {
      font-size: 20px;
      font-weight: 500;
      margin: 0 0 6px 0;
      color: #202124;
    }

    .demo-section p.section-description {
      font-size: 14px;
      color: #5f6368;
      margin: 0 0 20px 0;
    }

    subako-nlp-text-lattice {
      display: block;
      width: 100%;
      overflow-x: auto;
    }
  `;
  document.head.appendChild(style);

  const container = document.createElement('div');
  container.className = 'demo-container';

  const header = document.createElement('header');
  header.className = 'demo-header';

  const title = document.createElement('h1');
  title.className = 'demo-title';
  title.textContent = 'Subako NLP Text Lattice Demo';
  header.appendChild(title);

  const subtitle = document.createElement('p');
  subtitle.className = 'demo-subtitle';
  subtitle.textContent =
    'Visualizing natural language processing pronunciation lattices.';
  header.appendChild(subtitle);

  container.appendChild(header);

  // Section 1: Foreign-to-kana: "google"
  const section1 = document.createElement('section');
  section1.className = 'demo-section';

  const title1 = document.createElement('h2');
  title1.textContent = 'Foreign-to-kana: "google"';
  section1.appendChild(title1);

  const desc1 = document.createElement('p');
  desc1.className = 'section-description';
  desc1.textContent =
    'Foreign-to-kana lattice with edge weights and multi-line romaji/score node labels.';
  section1.appendChild(desc1);

  const lattice1: SubakoNlpTextLattice = document.createElement(
    'subako-nlp-text-lattice',
  );
  lattice1.lattice = FOREIGN_TO_KANA_GOOGLE_LATTICE_DATA;
  section1.appendChild(lattice1);

  container.appendChild(section1);

  // Section 2: Mecari Japanese Pronunciation Lattice: "東京都に住む"
  const section2 = document.createElement('section');
  section2.className = 'demo-section';

  const title2 = document.createElement('h2');
  title2.textContent = 'Mecari Japanese Pronunciation Lattice: "東京都に住む"';
  section2.appendChild(title2);

  const desc2 = document.createElement('p');
  desc2.className = 'section-description';
  desc2.textContent =
    'Mecari pronunciation lattice with multi-line pronunciation/score node labels.';
  section2.appendChild(desc2);

  const lattice2: SubakoNlpTextLattice = document.createElement(
    'subako-nlp-text-lattice',
  );
  lattice2.setAttribute(
    'data-lattice',
    JSON.stringify(MECARI_TOKYO_LATTICE_DATA),
  );
  section2.appendChild(lattice2);

  container.appendChild(section2);

  document.body.appendChild(container);
}

createDemo();
