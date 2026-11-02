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

#include "subako_nlp/textproto/textproto_print.h"

#include <ostream>
#include <string>

#include "absl/log/check.h"
#include "absl/strings/string_view.h"
#include "google/protobuf/descriptor.h"
#include "google/protobuf/io/zero_copy_stream_impl.h"
#include "google/protobuf/message.h"
#include "google/protobuf/text_format.h"

namespace subako_nlp {
namespace {

class SingleLineFieldValuePrinter
    : public google::protobuf::TextFormat::FastFieldValuePrinter {
 public:
  explicit SingleLineFieldValuePrinter(
      google::protobuf::TextFormat::Printer* printer);
  void PrintMessageStart(const google::protobuf::Message& message,
                         int field_index, int field_count,
                         bool single_line_mode,
                         google::protobuf::TextFormat::BaseTextGenerator*
                             generator) const override;
  void PrintMessageEnd(const google::protobuf::Message& message,
                       int field_index, int field_count,
                       bool /*single_line_mode*/,
                       google::protobuf::TextFormat::BaseTextGenerator*
                           generator) const override;

 private:
  google::protobuf::TextFormat::Printer& printer_;
  mutable bool original_printer_single_line_mode_;
};

SingleLineFieldValuePrinter::SingleLineFieldValuePrinter(
    google::protobuf::TextFormat::Printer* printer)
    : printer_(*printer) {}

void SingleLineFieldValuePrinter::PrintMessageStart(
    const google::protobuf::Message& message, int field_index, int field_count,
    bool single_line_mode,
    google::protobuf::TextFormat::BaseTextGenerator* generator) const {
  original_printer_single_line_mode_ = single_line_mode;
  printer_.SetSingleLineMode(true);
  if (message.GetReflection()->IsEmpty(message)) {
    generator->PrintLiteral(" {");
  } else {
    generator->PrintLiteral(" { ");
  }
}

void SingleLineFieldValuePrinter::PrintMessageEnd(
    const google::protobuf::Message& message, int field_index, int field_count,
    bool /*single_line_mode*/,
    google::protobuf::TextFormat::BaseTextGenerator* generator) const {
  // Print the correct terminator depending on the original single-line mode.
  // This will print "} " if the printer was in single-line mode, or "}\n"
  // otherwise.
  printer_.SetSingleLineMode(original_printer_single_line_mode_);
  google::protobuf::TextFormat::FastFieldValuePrinter::PrintMessageEnd(
      message, field_index, field_count, original_printer_single_line_mode_,
      generator);
}

class CompactRepeatedFieldValuePrinter
    : public google::protobuf::TextFormat::FastFieldValuePrinter {
 public:
  explicit CompactRepeatedFieldValuePrinter(
      google::protobuf::TextFormat::Printer* printer)
      : printer_(*printer) {}

  void PrintMessageStart(const google::protobuf::Message& message,
                         int field_index, int field_count,
                         bool single_line_mode,
                         google::protobuf::TextFormat::BaseTextGenerator*
                             generator) const override {
    original_printer_single_line_mode_ = single_line_mode;
    printer_.SetSingleLineMode(true);
    if (field_index == 0) {
      generator->PrintLiteral(" [{ ");
    } else {
      generator->PrintLiteral("{ ");
    }
  }

  void PrintFieldName(const google::protobuf::Message& message, int field_index,
                      int field_count,
                      const google::protobuf::Reflection* reflection,
                      const google::protobuf::FieldDescriptor* field,
                      google::protobuf::TextFormat::BaseTextGenerator*
                          generator) const override {
    if (field_index != 0) return;
    google::protobuf::TextFormat::FastFieldValuePrinter::PrintFieldName(
        message, field_index, field_count, reflection, field, generator);
    generator->PrintLiteral(":");
  }

  void PrintMessageEnd(const google::protobuf::Message& message,
                       int field_index, int field_count, bool single_line_mode,
                       google::protobuf::TextFormat::BaseTextGenerator*
                           generator) const override {
    if (field_index == field_count - 1) {
      generator->PrintLiteral("}]\n");
    } else {
      generator->PrintLiteral("}, ");
    }
    printer_.SetSingleLineMode(original_printer_single_line_mode_);
  }

 private:
  google::protobuf::TextFormat::Printer& printer_;
  mutable bool original_printer_single_line_mode_;
};

class ConstMessagePrinter
    : public google::protobuf::TextFormat::MessagePrinter {
 public:
  explicit ConstMessagePrinter(absl::string_view str)
      : MessagePrinter(), str_(str.data(), str.size()) {}
  ~ConstMessagePrinter() override = default;
  void Print(const google::protobuf::Message& message, bool single_line_mode,
             google::protobuf::TextFormat::BaseTextGenerator* generator)
      const override {
    generator->PrintString(str_);
    generator->PrintLiteral(single_line_mode ? " " : "\n");
  }

 private:
  std::string str_;
};

}  // namespace

void WriteToOutputStreamUtf8DynamicMessage(
    const google::protobuf::Message& message, std::ostream* os) {
  google::protobuf::TextFormat::Printer printer;
  printer.SetUseUtf8StringEscaping(true);
  google::protobuf::io::OstreamOutputStream out(os);
  CHECK(printer.Print(message, &out));
}

bool RegisterSingleLineFieldValuePrinter(
    const google::protobuf::FieldDescriptor& field,
    google::protobuf::TextFormat::Printer* printer) {
  const auto* field_value_printer = new SingleLineFieldValuePrinter(printer);
  // The printer takes ownership of the field_value_printer iff the registration
  // succeeds.
  if (!printer->RegisterFieldValuePrinter(&field, field_value_printer)) {
    delete field_value_printer;
    return false;
  }
  return true;
}

bool RegisterCompactRepeatedFieldValuePrinter(
    const google::protobuf::FieldDescriptor& field,
    google::protobuf::TextFormat::Printer* printer) {
  const auto* field_value_printer =
      new CompactRepeatedFieldValuePrinter(printer);
  // The printer takes ownership of the field_value_printer iff the registration
  // succeeds.
  if (!printer->RegisterFieldValuePrinter(&field, field_value_printer)) {
    delete field_value_printer;
    return false;
  }
  return true;
}

bool RegisterConstMessagePrinter(const google::protobuf::Descriptor& descriptor,
                                 google::protobuf::TextFormat::Printer* printer,
                                 absl::string_view str) {
  const auto* message_printer = new ConstMessagePrinter(str);
  // The printer takes ownership of the message_printer iff the registration
  // succeeds.
  if (!printer->RegisterMessagePrinter(&descriptor, message_printer)) {
    delete message_printer;
    return false;
  }
  return true;
}

std::string SingleLineUtf8TextProto(const google::protobuf::Message& message) {
  static const auto* const kPrinter = []() {
    auto* printer = new google::protobuf::TextFormat::Printer();
    printer->SetUseUtf8StringEscaping(true);
    printer->SetSingleLineMode(true);
    return printer;
  }();
  std::string textproto;
  CHECK(kPrinter->PrintToString(message, &textproto));
  // TextFormat::Printer in single-line mode outputs a trailing space.
  // See b/64597350.
  if (!textproto.empty() && textproto.back() == ' ') {
    textproto.resize(textproto.size() - 1);
  }
  return textproto;
}

std::string Utf8TextProto(const google::protobuf::Message& message) {
  static const auto* const kPrinter = []() {
    auto* printer = new google::protobuf::TextFormat::Printer();
    printer->SetUseUtf8StringEscaping(true);
    return printer;
  }();
  std::string textproto;
  CHECK(kPrinter->PrintToString(message, &textproto));
  return textproto;
}

void WriteToOutputStreamUtf8(const google::protobuf::Message& message,
                             std::ostream* os) {
  WriteToOutputStreamUtf8DynamicMessage(message, os);
}

}  // namespace subako_nlp
