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

#ifndef SUBAKO_NLP_TEXT_MATCHERS_TEXT_MATCHERS_EMOJI_H_
#define SUBAKO_NLP_TEXT_MATCHERS_TEXT_MATCHERS_EMOJI_H_

#include "subako_nlp/text_matchers/text_matchers.h"
#include "subako_nlp/text_matchers/text_matchers_unicode.h"
#include "unicode/uchar.h"

namespace subako_nlp::text_matchers {

// Emoji sequences:
// http://www.unicode.org/reports/tr51/tr51-10.html#Emoji_Sequences
static const auto kMultiCodePointEmoji = AnyOf(
    // Emoji flag sequence, e.g. 🇯🇵.
    Seq(HasBinaryProperty(UCHAR_REGIONAL_INDICATOR),
        HasBinaryProperty(UCHAR_REGIONAL_INDICATOR)),

    // Emoji modifiers and combinators:
    Seq(HasBinaryProperty(UCHAR_EMOJI),
        AnyOf(
            // Emoji tag sequence, e.g. 🏴󠁧󠁢󠁥󠁮󠁧󠁿:
            Seq(
                // U+1F3FB..U+1F3FF
                Opt(HasBinaryProperty(UCHAR_EMOJI_MODIFIER)),

                // tag_spec:
                Plus(AnyOf(InclusiveRange(U'\xE0020', U'\xE0040'),
                           InclusiveRange(U'\xE005B', U'\xE007E'))),
                // tag_term:
                Eq(U'\xE007F')),

            // Combining marks, e.g. 🚬⃠:
            Seq(Opt(HasBinaryProperty(UCHAR_VARIATION_SELECTOR)),
                IsInBlock(UBLOCK_COMBINING_MARKS_FOR_SYMBOLS)),

            // 1. Emoji with presentation selector and/or modifier, e.g.
            // 👱🏻:
            // 2. Emoji ZWJ sequence, e.g. 👱🏻‍♀️:
            Seq(Opt(HasBinaryProperty(UCHAR_VARIATION_SELECTOR)),
                Opt(HasBinaryProperty(UCHAR_EMOJI_MODIFIER)),
                Star(Seq(Eq(U'\x200D'),  // Zero-width joiner
                         HasBinaryProperty(UCHAR_EMOJI),
                         Opt(HasBinaryProperty(UCHAR_VARIATION_SELECTOR)),
                         Opt(HasBinaryProperty(UCHAR_EMOJI_MODIFIER))))))));

}  // namespace subako_nlp::text_matchers

#endif  // SUBAKO_NLP_TEXT_MATCHERS_TEXT_MATCHERS_EMOJI_H_
