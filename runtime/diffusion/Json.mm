#include "diffusion/Json.hpp"

#include <cerrno>
#include <cstdio>
#include <stdexcept>
#include <system_error>

namespace splash::diffusion::json {

void writeEvent(NSDictionary *event, std::span<const float> values) {
  NSMutableDictionary *counted = [event mutableCopy];
  if (!values.empty()) counted[@"bytes"] = @(values.size_bytes());
  NSMutableData *line = [[NSJSONSerialization dataWithJSONObject:counted
                                                         options:NSJSONWritingWithoutEscapingSlashes
                                                           error:nil] mutableCopy];
  [line appendBytes:"\n" length:1];
  ::flockfile(stdout);
  const bool written = std::fwrite(line.bytes, 1, line.length, stdout) == line.length &&
                       std::fwrite(values.data(), sizeof(float), values.size(), stdout) == values.size() &&
                       std::fflush(stdout) == 0;
  const int error = errno;
  ::funlockfile(stdout);
  if (!written) throw std::system_error(error, std::generic_category(), "cannot write an event");
}

void tell(NSDictionary *event) {
  try {
    writeEvent(event);
  } catch (const std::system_error &) {
  }
}

NSString *text(const std::string &value) {
  return [NSString stringWithUTF8String:value.c_str()] ?: @"(text that is not UTF-8)";
}

void refuse(NSString *name, const std::string &rule) {
  throw std::invalid_argument(std::string("the request's ") + name.UTF8String + " must be " + rule);
}

NSArray *array(NSDictionary *object, NSString *name) {
  id value = object[name];
  if (![value isKindOfClass:[NSArray class]]) refuse(name, "an array");
  return value;
}

NSDictionary *entry(id value, NSString *name) {
  if (![value isKindOfClass:[NSDictionary class]]) refuse(name, "objects");
  return value;
}

bool isBoolean(id value) { return CFGetTypeID((__bridge CFTypeRef)value) == CFBooleanGetTypeID(); }

NSNumber *number(id value, NSString *name) {
  if (![value isKindOfClass:[NSNumber class]] || isBoolean(value)) refuse(name, "a number");
  return value;
}

uint64_t whole(id value, NSString *name, uint64_t most) {
  NSNumber *given = number(value, name);
  const uint64_t result = given.unsignedLongLongValue;
  if (![given isEqualToNumber:@(result)] || result > most)
    refuse(name, "a whole number up to " + std::to_string(most));
  return result;
}

bool flag(NSDictionary *object, NSString *name) {
  id value = object[name];
  if (!value || !isBoolean(value)) refuse(name, "true or false");
  return [value boolValue];
}

std::optional<Arithmetic> arithmetic(NSDictionary *object, NSString *name) {
  id value = object[name];
  if ([value isEqual:[NSNull null]]) return std::nullopt;
  if ([value isEqual:@"int8"]) return Arithmetic::Int8;
  if ([value isEqual:@"bf16"]) return Arithmetic::Bf16;
  refuse(name, "int8, bf16 or null");
}

float level(NSDictionary *step, NSString *name) {
  const double value = number(step[name], name).doubleValue;
  if (value < 0 || value > 1) refuse(name, "from 0 to 1");
  return static_cast<float>(value);
}

std::string string(NSDictionary *object, NSString *name) {
  id value = object[name];
  if (![value isKindOfClass:[NSString class]]) refuse(name, "a string");
  return [value UTF8String];
}

std::filesystem::path path(NSDictionary *object, NSString *name) {
  id value = object[name];
  if (![value isKindOfClass:[NSString class]] || ![value hasPrefix:@"/"]) refuse(name, "an absolute path");
  return [value UTF8String];
}

} // namespace splash::diffusion::json
