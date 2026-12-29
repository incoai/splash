#include "TestMetalMemory.hpp"
#include "TestRegistry.hpp"

int main(int argc, char **argv) {
  return splash::test::runTests("native-engine-loop", argc, argv, [] { splash::test::metalStatistics() = {}; });
}
