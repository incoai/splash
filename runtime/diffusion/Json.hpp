#pragma once

#include "diffusion/Arithmetic.hpp"

#import <Foundation/Foundation.h>

#include <cstdint>
#include <exception>
#include <filesystem>
#include <optional>
#include <span>
#include <string>

// The JSON that the commands of generation read and write
// (diffusion/Command.hpp, diffusion/Steps.hpp). What reads a member refuses
// one of another kind, by std::invalid_argument.
namespace splash::diffusion::json {

// Ends what was asked for without a result: whoever asked for it gave it up.
class Stopped final : public std::exception {};

// Writes an event to standard output, a line, and after it `values`, which its
// member `bytes` counts if there are any: whole beside those of other threads.
// Throws std::system_error where nobody reads it.
void writeEvent(NSDictionary *event, std::span<const float> values = {});
// Writes an event, if anyone still reads them.
void tell(NSDictionary *event);
// Text of the C++ side, which is UTF-8 but for what a file might have put in.
[[nodiscard]] NSString *text(const std::string &value);

// Refuses the member `name`, which must be as `rule` says.
[[noreturn]] void refuse(NSString *name, const std::string &rule);
[[nodiscard]] NSArray *array(NSDictionary *object, NSString *name);
// An entry of the array `name`, or an object that is a member.
[[nodiscard]] NSDictionary *entry(id value, NSString *name);
[[nodiscard]] bool isBoolean(id value);
[[nodiscard]] NSNumber *number(id value, NSString *name);
[[nodiscard]] uint64_t whole(id value, NSString *name, uint64_t most);
[[nodiscard]] bool flag(NSDictionary *object, NSString *name);
// A noise level, from 0 to 1.
[[nodiscard]] float level(NSDictionary *object, NSString *name);
// None for null, the model's own.
[[nodiscard]] std::optional<Arithmetic> arithmetic(NSDictionary *object, NSString *name);
[[nodiscard]] std::string string(NSDictionary *object, NSString *name);
[[nodiscard]] std::filesystem::path path(NSDictionary *object, NSString *name);

} // namespace splash::diffusion::json
