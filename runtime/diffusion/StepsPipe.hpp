#pragma once

#include "diffusion/Rotary.hpp"
#include "model/SafetensorsCheckpoint.hpp"

#import <Foundation/Foundation.h>

#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

// What `splash steps` (diffusion/Steps.hpp) hears of the program that it computes
// for: messages, the values after them, tensors that this program has, and memory
// that both have.
namespace splash::diffusion {

// More rows than any sequence has, and values than any row.
inline constexpr uint64_t kMostRows = 1 << 24, kMostValues = 1 << 20;

// The other program is gone.
class Closed final : public std::exception {};
// It broke the protocol, so that nobody knows where its next message begins.
struct Confused final : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// What follows a message.
class Bytes final {
public:
  Bytes() = default;
  explicit Bytes(uint64_t size) : bytes_(std::make_unique_for_overwrite<uint8_t[]>(size)), size_(size) {}
  [[nodiscard]] std::span<uint8_t> all() const noexcept { return {bytes_.get(), size_}; }
  // The next `count` fp32 values of a message, which must hold them.
  [[nodiscard]] std::span<float> take(uint64_t count);
  // Those that are left, and that there are none.
  [[nodiscard]] std::span<float> rest() { return take(size_ / sizeof(float) - taken_); }
  void end() const;

private:
  std::unique_ptr<uint8_t[]> bytes_;
  uint64_t size_ = 0, taken_ = 0;
};

// The next `rows` positions of a message's values: time, height and width each.
[[nodiscard]] std::vector<Position> positionsOf(Bytes &bytes, uint64_t rows);

// Members of a message (diffusion/Json.hpp): the number that something goes by, an
// array of whole numbers up to `most`, and [rows, values of each].
[[nodiscard]] uint64_t numbered(NSDictionary *object, NSString *name);
[[nodiscard]] std::vector<uint32_t> wholes(NSDictionary *object, NSString *name, uint64_t most);
struct RowShape final {
  uint64_t rows, values;
};
[[nodiscard]] RowShape shapeOf(id value, NSString *name);

struct Message final {
  NSDictionary *object = nil;
  Bytes bytes;
};

// The messages of the other program. Any thread may ask it for something while
// the command works, one at a time.
class Input final {
public:
  [[nodiscard]] Message next();
  // The command works on what the last message asked.
  void begin();
  // Throws where the other program has given up what the command does. What it
  // asks a thread for meanwhile tells that thread.
  void look();
  // The bytes of tensors that the other program has.
  [[nodiscard]] Bytes want(uint64_t source, NSArray<NSString *> *names);

private:
  Bytes answer(NSString *expected);
  // Fills some of `to`, and says how much.
  static size_t read(std::span<uint8_t> to);

  std::mutex mutex_;
  bool stopped_ = false;
  std::vector<char> unread_;  // what came with the message before
};

// An event without more to it.
[[nodiscard]] NSDictionary *event(NSString *name);
// Tells how far what the command does is, and looks whether it was given up.
void tellProgress(Input &input, uint64_t done, uint64_t total);

// Tensors that the other program has, by the number it gave them: they come as
// they are read, and are here from then on until they are let go.
class GivenTensors final {
public:
  // `source`: a member of a message, {"id":n,"tensors":{name:[type,shape],..}};
  // `once`: whether each byte is read once, after which a tensor need not stay.
  GivenTensors(Input &input, NSDictionary *source, bool once);
  // As a file has them, in place of those of `under`.
  [[nodiscard]] static std::shared_ptr<const model::SafetensorsCheckpoint>
  checkpoint(const std::shared_ptr<GivenTensors> &given,
             std::shared_ptr<const model::SafetensorsCheckpoint> under = nullptr);

  // Gets all that are not here at once.
  void fetch();
  void letGo();
  // What is said of them calls them so.
  [[nodiscard]] std::string name() const { return std::to_string(source_) + " of the workflow"; }

private:
  // A tensor in the bytes that came with it.
  struct Held final {
    std::shared_ptr<const Bytes> bytes;
    const uint8_t *at = nullptr;
    uint64_t read = 0;
  };
  void read(size_t tensor, uint64_t offset, std::span<uint8_t> to);
  void get(const std::vector<size_t> &wanted);

  Input &input_;
  uint64_t source_;
  bool once_;
  std::vector<model::SafetensorsCheckpoint::Tensor> tensors_;
  std::vector<uint64_t> sizes_;
  std::mutex mutex_;
  std::vector<Held> held_;
};

// Memory that both programs have mapped, which the other one made and names. It goes
// with the last of them.
class SharedMemory final {
public:
  SharedMemory(const std::string &name, uint64_t size);
  ~SharedMemory();
  SharedMemory(const SharedMemory &) = delete;
  SharedMemory &operator=(const SharedMemory &) = delete;
  [[nodiscard]] std::span<uint8_t> bytes() const noexcept { return {memory_, size_}; }

private:
  uint8_t *memory_ = nullptr;
  uint64_t size_;
};

} // namespace splash::diffusion
