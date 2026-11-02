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

#ifndef SUBAKO_NLP_DEBUG_TABLE_H_
#define SUBAKO_NLP_DEBUG_TABLE_H_

#include <string>
#include <vector>

#include "absl/status/statusor.h"
#include "absl/types/span.h"

namespace subako_nlp {

// Creates a text representation of the provided rows. Headers are optional.
// This is useful for rendering debug output if you have:
//   - Big enough differences in the length of cell content that tab-separation
//     doesn't work properly
//   - Unicode text whose size isn't computed correctly using printf fixed-width
// Or if you just don't want to write your own formatting.
//
// Caveats:
//   - Can't accurately calculate the width of combining characters, since it's
//     unknown how they'll be rendered.
//   - Often monospace fonts will fall back to variable width for certain
//     characters. For example, the following lines both have 16 characters:
//         Рендеринг сложно
//         xxxxxxxxxxxxxxxx
//     This can make the table look janky. Unfortunately the only way to fix
//     this is to get a different font.
//
absl::StatusOr<std::string> AsTable(
    absl::Span<const std::vector<std::string>> rows,
    absl::Span<const std::string> headers = {});

// Dynamically build a table from individual rows.
// Light wrapper for AsTable.
class TableBuilder {
 public:
  // Appends `row` to the end of the table.
  void AddRow(std::vector<std::string> row);

  // Resets the header row content.
  void SetHeaders(std::vector<std::string> headers);

  // Generates a text representation of the current rows.
  // See AsTable for details.
  absl::StatusOr<std::string> Build();

 private:
  std::vector<std::vector<std::string>> rows_;
  std::vector<std::string> headers_;
};

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_DEBUG_TABLE_H_
