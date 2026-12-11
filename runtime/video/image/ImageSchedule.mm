#include "video/image/ImageSchedule.hpp"

#include "video/model/WeightFiles.hpp"

#import <Foundation/Foundation.h>

#include <stdexcept>

namespace splash::video::image {
namespace {

// A JSON number: NSJSONSerialization reads true and false as NSNumber too.
bool isNumber(id value) {
  return [value isKindOfClass:[NSNumber class]] && CFGetTypeID((__bridge CFTypeRef)value) != CFBooleanGetTypeID();
}

// A manifest's list of numbers, or a throw naming `what`.
std::vector<double> numbers(id value, const std::string &what) {
  if (![value isKindOfClass:[NSArray class]] || [(NSArray *)value count] == 0)
    throw std::invalid_argument(what + " is not a list of numbers");
  std::vector<double> out;
  for (id item in (NSArray *)value) {
    if (!isNumber(item)) throw std::invalid_argument(what + " holds a value that is no number");
    out.push_back([(NSNumber *)item doubleValue]);
  }
  return out;
}

// The table row whose timestep is t, or a throw.
int32_t rowOf(const std::vector<float> &table, float t) {
  for (size_t j = 0; j < table.size(); ++j)
    if (table[j] == t) return int32_t(j);
  throw std::invalid_argument("the adaLN tables hold no row of a step's timestep (" + std::to_string(t) + ")");
}

} // namespace

ImageSchedule ImageSchedule::of(const std::vector<double> &sampleSigmas, const std::vector<double> &tableTimesteps) {
#pragma clang fp contract(off)
  if (sampleSigmas.size() < 2 || sampleSigmas.back() != 0.0)
    throw std::invalid_argument("an image sigma grid holds 2 values or more and ends at 0");
  ImageSchedule s;
  const size_t steps = sampleSigmas.size() - 1;
  for (size_t i = 0; i < steps; ++i) {
    const float t = static_cast<float>(1.0 - sampleSigmas[i]);
    s.sigmas.push_back(1.0f - t);
  }
  s.sigmas.push_back(0.0f);
  for (size_t i = 0; i < steps; ++i) {
    if (!(s.sigmas[i + 1] < s.sigmas[i]))
      throw std::invalid_argument("an image sigma grid decreases strictly to 0");
    s.timesteps.push_back(1.0f - s.sigmas[i]);
  }
  for (double t : tableTimesteps) s.table.push_back(static_cast<float>(t));
  for (float t : s.timesteps) s.tableRows.push_back(rowOf(s.table, t));
  return s;
}

ImageSchedule ImageSchedule::fromManifest(const std::string &ditDir) {
  const std::string path = ditDir + "/manifest.json";
  NSDictionary *manifest = model::readManifest(path);
  NSDictionary *image = manifest[@"image"];
  if (![image isKindOfClass:[NSDictionary class]]) throw std::invalid_argument(path + ": no image entry");
  NSDictionary *adaln = image[@"adaln"];
  if (![adaln isKindOfClass:[NSDictionary class]]) throw std::invalid_argument(path + ": no image.adaln entry");
  if (![image[@"sampler"] isEqual:@"euler-velocity"])
    throw std::invalid_argument(path + ": image.sampler is not euler-velocity");
  ImageSchedule s = of(numbers(image[@"sigmas"], path + ": image.sigmas"),
                       numbers(adaln[@"timesteps"], path + ": image.adaln.timesteps"));
  const std::optional<int64_t> steps = model::integer(image[@"steps"]);
  if (!steps || *steps != s.steps())
    throw std::invalid_argument(path + ": image.steps is not the sigma grid's " + std::to_string(s.steps()));
  return s;
}

void velocityStep(float *x, const float *v, size_t n, float sigma, float sigmaNext) {
#pragma clang fp contract(off)
  const float delta = sigma - sigmaNext;
  for (size_t i = 0; i < n; ++i) {
    const float product = delta * v[i];
    x[i] = x[i] + product;
  }
}

} // namespace splash::video::image
