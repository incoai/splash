#include "TestMetalMemory.hpp"
#include "TestRegistry.hpp"

int main(int argc, char **argv) {
  return splash::test::runTests("engine", argc, argv, [] { splash::test::metalStatistics() = {}; });
}
