#include "diffusion/StepsPipe.hpp"

#include "diffusion/Json.hpp"

#include <fcntl.h>
#include <poll.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <utility>

namespace splash::diffusion {

using namespace json;

namespace {

// More bytes than a message has.
constexpr uint64_t kMostBytes = uint64_t{1} << 37;

} // namespace

std::span<float> Bytes::take(uint64_t count) {
  const std::span<float> values(reinterpret_cast<float *>(bytes_.get()), size_ / sizeof(float));
  if (count > values.size() - taken_) throw std::invalid_argument("the request has fewer values than it says");
  return values.subspan(std::exchange(taken_, taken_ + count), count);
}

void Bytes::end() const {
  if (taken_ * sizeof(float) != size_) throw std::invalid_argument("the request has more values than it says");
}

Message Input::next() {
  std::string line;
  for (;;) {
    const auto end = std::find(unread_.begin(), unread_.end(), '\n');
    line.append(unread_.begin(), end);
    if (end != unread_.end()) {
      unread_.erase(unread_.begin(), end + 1);
      break;
    }
    unread_.resize(1 << 16);
    unread_.resize(read({reinterpret_cast<uint8_t *>(unread_.data()), unread_.size()}));
  }
  id object = [NSJSONSerialization JSONObjectWithData:[NSData dataWithBytes:line.data() length:line.size()]
                                              options:0
                                                error:nil];
  if (![object isKindOfClass:[NSDictionary class]]) throw Confused("what came is no JSON object on a line of its own");
  Message message{object, {}};
  if (object[@"bytes"]) {
    message.bytes = Bytes(whole(object[@"bytes"], @"bytes", kMostBytes));
    std::span<uint8_t> to = message.bytes.all();
    const size_t have = std::min(to.size(), unread_.size());
    std::memcpy(to.data(), unread_.data(), have);
    unread_.erase(unread_.begin(), unread_.begin() + static_cast<ptrdiff_t>(have));
    for (to = to.subspan(have); !to.empty();) to = to.subspan(read(to));
  }
  return message;
}

void Input::begin() {
  const std::scoped_lock lock(mutex_);
  stopped_ = false;
}

void Input::look() {
  const std::unique_lock asking(mutex_, std::try_to_lock);
  if (!asking) return;
  pollfd input{.fd = STDIN_FILENO, .events = POLLIN, .revents = 0};
  if (unread_.empty() && ::poll(&input, 1, 0) <= 0) return;
  static_cast<void>(answer(@"cancel"));
}

Bytes Input::want(uint64_t source, NSArray<NSString *> *names) {
  const std::scoped_lock asking(mutex_);
  // It answers no more once it has given up.
  if (stopped_) throw Stopped();
  writeEvent(@{@"event" : @"want", @"id" : @(source), @"names" : names});
  return answer(@"take");
}

Bytes Input::answer(NSString *expected) {
  Message message = next();
  if ([message.object[@"do"] isEqual:@"cancel"]) {
    stopped_ = true;
    throw Stopped();
  }
  if (![message.object[@"do"] isEqual:expected])
    throw Confused(std::string("another message came than ") + expected.UTF8String);
  return std::move(message.bytes);
}

size_t Input::read(std::span<uint8_t> to) {
  for (;;) {
    const ssize_t count = ::read(STDIN_FILENO, to.data(), to.size());
    if (count > 0) return static_cast<size_t>(count);
    if (count == 0 || errno != EINTR) throw Closed();
  }
}

std::vector<Position> positionsOf(Bytes &bytes, uint64_t rows) {
  const std::span<const float> places = bytes.take(3 * rows);
  std::vector<Position> positions;
  for (size_t at = 0; at < places.size(); at += 3)
    positions.push_back({places[at], places[at + 1], places[at + 2]});
  return positions;
}

uint64_t numbered(NSDictionary *object, NSString *name) { return whole(object[name], name, UINT32_MAX); }


std::vector<uint32_t> wholes(NSDictionary *object, NSString *name, uint64_t most) {
  std::vector<uint32_t> result;
  for (id each in array(object, name)) result.push_back(static_cast<uint32_t>(whole(each, name, most)));
  return result;
}

RowShape shapeOf(id value, NSString *name) {
  if (![value isKindOfClass:[NSArray class]] || [value count] != 2) refuse(name, "rows and values");
  return {whole(value[0], name, kMostRows), whole(value[1], name, kMostValues)};
}

NSDictionary *event(NSString *name) { return @{@"event" : name}; }

void tellProgress(Input &input, uint64_t done, uint64_t total) {
  writeEvent(@{@"event" : @"progress", @"done" : @(done), @"total" : @(total)});
  input.look();
}

GivenTensors::GivenTensors(Input &input, NSDictionary *source, bool once)
    : input_(input), source_(whole(source[@"id"], @"id", UINT32_MAX)), once_(once) {
  NSDictionary *tensors = entry(source[@"tensors"], @"tensors");
  for (NSString *name in tensors) {
    const id shape = tensors[name];
    if (![shape isKindOfClass:[NSArray class]] || [shape count] != 2 || ![shape[0] isKindOfClass:[NSString class]] ||
        ![shape[1] isKindOfClass:[NSArray class]])
      refuse(@"tensors", "a type and a shape by name");
    model::SafetensorsCheckpoint::Tensor &tensor = tensors_.emplace_back();
    tensor.name = name.UTF8String;
    tensor.dtype = [shape[0] UTF8String];
    for (id side in shape[1]) tensor.shape.push_back(whole(side, @"shape", kMostRows * kMostValues));
  }
  held_.resize(tensors_.size());
}

void GivenTensors::fetch() {
  const std::scoped_lock lock(mutex_);
  std::vector<size_t> missing;
  for (size_t index = 0; index < held_.size(); ++index)
    if (!held_[index].at) missing.push_back(index);
  get(missing);
}

void GivenTensors::letGo() {
  const std::scoped_lock lock(mutex_);
  held_.assign(held_.size(), {});
}

void GivenTensors::read(size_t tensor, uint64_t offset, std::span<uint8_t> to) {
  std::shared_ptr<const Bytes> bytes;
  const uint8_t *from = nullptr;
  {
    const std::scoped_lock lock(mutex_);
    Held &held = held_[tensor];
    if (!held.at) get({tensor});
    bytes = held.bytes;
    from = held.at + offset;
    if (once_ && (held.read += to.size()) >= sizes_[tensor]) held = {};
  }
  std::memcpy(to.data(), from, to.size());
}

std::shared_ptr<const model::SafetensorsCheckpoint>
GivenTensors::checkpoint(const std::shared_ptr<GivenTensors> &given,
           std::shared_ptr<const model::SafetensorsCheckpoint> under) {
  const auto read = [given](size_t tensor, uint64_t offset, std::span<uint8_t> to) { given->read(tensor, offset, to); };
  auto checkpoint =
      std::make_shared<const model::SafetensorsCheckpoint>(given->name(), given->tensors_, read, std::move(under));
  for (const auto &tensor : given->tensors_) given->sizes_.push_back(checkpoint->require(tensor.name).bytes);
  return checkpoint;
}

void GivenTensors::get(const std::vector<size_t> &wanted) {
  if (wanted.empty()) return;
  NSMutableArray<NSString *> *names = [NSMutableArray array];
  uint64_t size = 0;
  for (const size_t index : wanted) {
    [names addObject:text(tensors_[index].name)];
    size += sizes_[index];
  }
  const auto bytes = std::make_shared<const Bytes>(input_.want(source_, names));
  if (bytes->all().size() != size) throw std::invalid_argument("tensors came in another size than they were said to have");
  const uint8_t *at = bytes->all().data();
  for (const size_t index : wanted) {
    held_[index] = {bytes, at, 0};
    at += sizes_[index];
  }
}

SharedMemory::SharedMemory(const std::string &name, uint64_t size) : size_(size) {
  const int file = ::shm_open((name.starts_with('/') ? name : "/" + name).c_str(), O_RDWR, 0);
  if (file < 0) throw std::runtime_error("cannot open the shared memory " + name + ": " + std::strerror(errno));
  void *const memory = ::mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, file, 0);
  const int error = errno;
  ::close(file);
  if (memory == MAP_FAILED)
    throw std::runtime_error("cannot map the shared memory " + name + ": " + std::strerror(error));
  memory_ = static_cast<uint8_t *>(memory);
}

SharedMemory::~SharedMemory() { ::munmap(memory_, size_); }

} // namespace splash::diffusion
