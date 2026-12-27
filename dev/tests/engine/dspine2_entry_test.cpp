#include "model/DSpine2Entry.hpp"
#include <iostream>
using namespace splash::model;
int main(int argc, char **argv) {
  if (argc != 2) return 2;
  DSpine2Weights weights(argv[1], SourceContents::Files);
  std::vector<float> inputs(7 * 2048);
  if (!std::cin.read(reinterpret_cast<char *>(inputs.data()), inputs.size()*sizeof(float))) return 3;
  for (bool valid : {false, true}) {
    const auto result = dspineEntry(weights, inputs, valid);
    for (const auto *v : {&result.fused, &result.context, &result.slots, &result.normalized})
      std::cout.write(reinterpret_cast<const char *>(v->data()), v->size()*sizeof(float));
  }
}
