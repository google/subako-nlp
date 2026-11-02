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

#include "subako_nlp/debug/table.h"

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "subako_nlp/unicode/utf8_decode.h"
#include "unicode/uchar.h"

namespace subako_nlp {

namespace {

int CodePointWidth(char32_t code_point) {
  UEastAsianWidth type = static_cast<UEastAsianWidth>(
      u_getIntPropertyValue(code_point, UCHAR_EAST_ASIAN_WIDTH));
  if (type == U_EA_FULLWIDTH || type == U_EA_WIDE) {
    return 2;
  }
  return 1;
}

absl::StatusOr<std::size_t> TextWidth(absl::string_view text) {
  std::size_t width = 0;
  while (!text.empty()) {
    ABSL_ASSIGN_OR_RETURN(char32_t c, ConsumeFirstUtf8CodePoint(&text));
    width += CodePointWidth(c);
  }
  return width;
}

absl::StatusOr<std::vector<std::size_t>> ColumnWidths(
    absl::Span<const std::vector<std::string>> rows,
    absl::Span<const std::string> headers) {
  const int row_length = rows.empty() ? headers.size() : rows.at(0).size();
  std::vector<std::size_t> widths(row_length, 0);

  if (!rows.empty()) {
    for (const std::vector<std::string>& row : rows) {
      if (row.size() != row_length) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Row lengths must match. First row had length ", row_length,
            " and at least one other row had length ", row.size()));
      }
      for (int i = 0; i < row.size(); i++) {
        widths[i] = std::max(widths[i], TextWidth(row[i]).value_or(0));
      }
    }
  }

  if (!headers.empty() && headers.size() != row_length) {
    return absl::InvalidArgumentError(
        absl::StrCat("Row lengths must match. Rows had length ", row_length,
                     " but header row had ", headers.size(), " items"));
  }

  for (int i = 0; i < headers.size(); i++) {
    const std::size_t header_width = TextWidth(headers[i]).value_or(0);
    widths[i] = std::max(widths[i], header_width);
    if ((widths[i] - header_width) % 2 != 0) {
      // Increment width by 1 so the header can be centered evenly.
      widths[i]++;
    }
  }

  return widths;
}

enum class TextAlign { LEFT, RIGHT, CENTER };

std::string RowToString(absl::Span<const std::string> row,
                        absl::Span<const std::size_t> widths, TextAlign align) {
  std::vector<std::string> rendered_cells;
  for (int i = 0; i < row.size(); i++) {
    const int column_width = widths[i];
    const int content_width = TextWidth(row[i]).value_or(column_width);

    int spaces_before = 0, spaces_after = 0;
    switch (align) {
      case TextAlign::LEFT:
        spaces_after = column_width - content_width;
        break;
      case TextAlign::RIGHT:
        spaces_before = column_width - content_width;
        break;
      case TextAlign::CENTER:
        spaces_before = (column_width - content_width) / 2;
        spaces_after = (column_width - content_width) / 2;
        break;
    }

    rendered_cells.push_back(absl::StrCat(std::string(spaces_before, ' '),
                                          row[i],
                                          std::string(spaces_after, ' ')));
  }
  return absl::StrJoin(rendered_cells, "  ");
}

}  // namespace

absl::StatusOr<std::string> AsTable(
    absl::Span<const std::vector<std::string>> rows,
    absl::Span<const std::string> headers) {
  ABSL_ASSIGN_OR_RETURN(const std::vector<std::size_t>& widths,
                        ColumnWidths(rows, headers));

  std::vector<std::string> rendered_items;
  rendered_items.reserve(rows.size() + (headers.empty() ? 0 : 1));

  if (!headers.empty()) {
    rendered_items.push_back(RowToString(headers, widths, TextAlign::CENTER));
  }

  for (const auto& row : rows) {
    rendered_items.push_back(RowToString(row, widths, TextAlign::RIGHT));
  }
  return absl::StrJoin(rendered_items, "\n");
}

void TableBuilder::AddRow(std::vector<std::string> row) {
  rows_.push_back(row);
}

void TableBuilder::SetHeaders(std::vector<std::string> headers) {
  headers_ = headers;
}

absl::StatusOr<std::string> TableBuilder::Build() {
  return AsTable(rows_, headers_);
}

}  // namespace subako_nlp
