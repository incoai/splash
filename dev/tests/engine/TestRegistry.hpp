#pragma once

// TEST(name) { ... } registers a test as "area/name", its file's `testArea` or the area TEST_IN names.

#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace splash::test {

struct TestCase final {
  std::string name;
  void (*run)();
};
// In the order their files define them.
inline std::vector<TestCase> &testCases() {
  static std::vector<TestCase> cases;
  return cases;
}
struct Registration final {
  Registration(std::string_view area, std::string_view name, void (*run)()) {
    testCases().push_back({std::string(area) + '/' + std::string(name), run});
  }
};

#define TEST_IN(area, name)                                                                                            \
  static void name();                                                                                                  \
  static const ::splash::test::Registration name##Registration(area, #name, name);                                     \
  static void name()
#define TEST(name) TEST_IN(testArea, name)

// Runs every test whose name contains one of --filter's comma-separated substrings (all without --filter), each in its
// own try after beforeEach (which resets process-wide test state), printing "FAIL area/name: what()" for each failure
// and "<program>: P passed, F failed" at the end. --list prints the names one per line. EXIT_SUCCESS only when at least
// one test ran and none failed.
[[nodiscard]] inline int runTests(std::string_view program, int argc, char **argv, void (*beforeEach)() = nullptr) {
  bool list = false;
  std::vector<std::string_view> filters;
  for (int index = 1; index < argc; ++index) {
    const std::string_view argument = argv[index];
    if (argument == "--list") {
      list = true;
    } else if (argument == "--filter" && index + 1 < argc) {
      for (std::string_view substrings = argv[++index];;) {
        const size_t comma = substrings.find(',');
        filters.push_back(substrings.substr(0, comma));
        if (comma == std::string_view::npos)
          break;
        substrings.remove_prefix(comma + 1);
      }
    } else {
      std::cerr << "usage: " << program << " [--list] [--filter substring[,substring...]]\n";
      return EXIT_FAILURE;
    }
  }
  uint32_t passed = 0, failed = 0;
  for (const TestCase &test : testCases()) {
    bool chosen = filters.empty();
    for (const std::string_view filter : filters)
      chosen |= test.name.find(filter) != std::string::npos;
    if (!chosen)
      continue;
    if (list) {
      std::cout << test.name << '\n';
      continue;
    }
    try {
      if (beforeEach)
        beforeEach();
      test.run();
      ++passed;
    } catch (const std::exception &error) {
      ++failed;
      std::cerr << "FAIL " << test.name << ": " << error.what() << '\n';
    }
  }
  if (list)
    return EXIT_SUCCESS;
  std::cout << program << ": " << passed << " passed, " << failed << " failed\n";
  return passed && !failed ? EXIT_SUCCESS : EXIT_FAILURE;
}

} // namespace splash::test
