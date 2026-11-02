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

#ifndef SUBAKO_NLP_TEXTPROTO_TEXTPROTO_PRINT_H_
#define SUBAKO_NLP_TEXTPROTO_TEXTPROTO_PRINT_H_

#include <iosfwd>
#include <ostream>
#include <string>

#include "absl/strings/string_view.h"
#include "google/protobuf/descriptor.h"
#include "google/protobuf/message.h"
#include "google/protobuf/text_format.h"

namespace subako_nlp {

// Registers a field value printer that prints that field's value(s) in
// single-line mode for the given field descriptor on the given printer.
//
// That field will be printed in single-line mode even if the printer is
// in multi-line mode.
//
// Returns true if the registration succeeded, or false, if there is
// already a printer for that FieldDescriptor.
//
// NOTE: Sharing the Printer instance between multiple threads is no longer safe
// after this method has been called.
bool RegisterSingleLineFieldValuePrinter(
    const google::protobuf::FieldDescriptor& field,
    google::protobuf::TextFormat::Printer* printer);

// Registers a printer to print the repeated field value in a compact format,
// such as:
//
//   [{ a: 1, b: 1 }, { a: 2, b: 2 }]
//
// Returns true if the registration succeeded, or false, if there is
// already a printer for that FieldDescriptor.
//
// Only repeated fields of messages are supported.
// Repeated fields of primitives (strings, numbers, etc) are NOT supported.
//
// NOTE: Sharing the Printer instance between multiple threads is no longer safe
// after this method has been called.
bool RegisterCompactRepeatedFieldValuePrinter(
    const google::protobuf::FieldDescriptor& field,
    google::protobuf::TextFormat::Printer* printer);

// Register a message printer that always prints the given string instead
// of printing the message.
//
// Returns true if the registration succeeded, or false, if there is
// already a printer for that FieldDescriptor.
bool RegisterConstMessagePrinter(const google::protobuf::Descriptor& descriptor,
                                 google::protobuf::TextFormat::Printer* printer,
                                 absl::string_view str = "(skipped)");

// Returns the given proto as a text proto printed on a single line,
// without trailing newline / whitespace. Dies on error.
std::string SingleLineUtf8TextProto(const google::protobuf::Message& message);

// Returns the given proto as a text proto in UTF-8.
// Has a trailing newline.
// Dies on error.
std::string Utf8TextProto(const google::protobuf::Message& message);

// Same as os << message.Utf8DebugString() but more efficient.
void WriteToOutputStreamUtf8(const google::protobuf::Message& message,
                             std::ostream* os);
void WriteToOutputStreamUtf8DynamicMessage(
    const google::protobuf::Message& message, std::ostream* os);

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_TEXTPROTO_TEXTPROTO_PRINT_H_
