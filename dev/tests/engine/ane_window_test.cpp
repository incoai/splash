// ane::Window against a stand-in for the Neural Engine's service, which counts what is loaded.
#include "TestChecks.hpp"
#include "ane/Window.hpp"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <random>

using splash::ane::Window;
using splash::test::require;

namespace {

using namespace std::chrono_literals;

// Runs `body`, which must end: a window that waits for good ends the test.
void within(const char *what, const std::function<void()> &body) {
  auto ended = std::make_shared<std::atomic<bool>>(false);
  std::exception_ptr failure;
  std::thread thread([&] {
    try {
      body();
    } catch (...) {
      failure = std::current_exception();
    }
    ended->store(true);
  });
  for (int wait = 0; wait < 20000 && !ended->load(); ++wait) std::this_thread::sleep_for(1ms);
  if (!ended->load()) {
    std::cout << "FAIL " << what << ": still waits after 20 s\n" << std::flush;
    std::_Exit(1);
  }
  thread.join();
  if (failure) std::rethrow_exception(failure);
  std::cout << what << " ok\n";
}

// What the window did, and what is loaded.
struct Service final {
  explicit Service(uint32_t programs) : loaded(programs) {}
  std::mutex mutex;
  std::condition_variable changed;
  std::vector<bool> loaded;
  std::vector<std::string> log;
  uint32_t most = 0;
  int failLoad = -1, failUnload = -1;
  std::chrono::microseconds takes{0};
  Window::Service service() {
    return {[this](uint32_t index) { step(index, true); }, [this](uint32_t index) { step(index, false); }};
  }
  void step(uint32_t index, bool load) {
    std::this_thread::sleep_for(takes);
    std::lock_guard lock(mutex);
    if (static_cast<int>(index) == (load ? failLoad : failUnload)) throw std::runtime_error("no program " + std::to_string(index));
    require(loaded[index] != load, load ? "a loaded program is loaded again" : "a program not loaded is unloaded");
    loaded[index] = load;
    most = std::max(most, static_cast<uint32_t>(std::ranges::count(loaded, true)));
    log.push_back((load ? "+" : "-") + std::to_string(index));
    changed.notify_all();
  }
  std::string text() {
    std::lock_guard lock(mutex);
    std::string all;
    for (const std::string &one : log) all += (all.empty() ? "" : " ") + one;
    return all;
  }
  void await(size_t steps) {
    std::unique_lock lock(mutex);
    changed.wait(lock, [&] { return log.size() >= steps; });
  }
};

// A pass whose programs end as soon as they are told of.
void pass(Window &window, Service &service, uint32_t programs, bool followed = true) {
  std::mutex mutex;
  std::condition_variable changed;
  uint32_t count = 0;
  std::string wrong;
  window.start({[&](uint32_t index) {
                  {
                    std::lock_guard lock(service.mutex);
                    if (!service.loaded[index]) wrong = "a program not loaded is told of";
                  }
                  std::lock_guard lock(mutex);
                  if (index != count) wrong = "programs out of turn";
                  ++count;
                  window.ended(index);
                  changed.notify_all();
                },
                [&](const std::string &reason) { wrong = reason; }, followed});
  std::unique_lock lock(mutex);
  changed.wait(lock, [&] { return count == programs || !wrong.empty(); });
  require(wrong.empty(), wrong);
}

void order() {
  Service service(4);
  {
    Window window(4, 2, service.service());
    std::this_thread::sleep_for(20ms);
    require(service.text().empty(), "a window loads before its first pass");
    pass(window, service, 4);
    // Past the last program the next pass's first two.
    service.await(10);
    require(service.text() == "+0 -0 +1 -1 +2 -2 +3 -3 +0 +1", "the order of a pass: " + service.text());
    pass(window, service, 4);
    service.await(18);
    require(service.most == 2, "two programs loaded at most: " + service.text());
    window.rest();
    require(!window.loadedPrograms(), "a program is loaded at rest");
    const size_t steps = service.log.size();
    std::this_thread::sleep_for(20ms);
    require(service.log.size() == steps, "a window at rest loads");
    window.wake();
    service.await(steps + 2);
    require(service.text().ends_with(" +0 +1"), "a woken window loads its first programs: " + service.text());
    while (window.loadedPrograms() != 2) std::this_thread::sleep_for(1ms);
    pass(window, service, 4);
  }
  require(std::ranges::count(service.loaded, true) == 0, "programs are left loaded by a window that is gone");
}

// After a pass that none follows nothing is loaded, until a wake or the next pass.
void last() {
  Service service(4);
  Window window(4, 2, service.service());
  pass(window, service, 4, false);
  service.await(8);
  std::this_thread::sleep_for(20ms);
  require(service.text() == "+0 -0 +1 -1 +2 -2 +3 -3", "a window loads past the last pass: " + service.text());
  require(!window.loadedPrograms(), "a program stays loaded past the last pass");
  pass(window, service, 4, true);
  service.await(18);
  require(service.text().ends_with("+3 -3 +0 +1"), "a pass after one that none followed: " + service.text());
  pass(window, service, 4, false);
  service.await(24);
  std::this_thread::sleep_for(20ms);
  require(service.log.size() == 24, "a window loads past a last pass that followed another: " + service.text());
  window.wake();
  service.await(26);
  require(service.text().ends_with("-3 +0 +1"), "a window woken after the last pass: " + service.text());
}

// Of a pass over some of the programs the others are told of in their turn and not loaded.
void some() {
  Service service(5);
  Window window(5, 2, service.service());
  const auto over = [&](uint32_t first, uint32_t end, bool followed) {
    std::mutex mutex;
    std::condition_variable changed;
    std::string told;
    uint32_t count = 0;
    window.start({[&](uint32_t index) {
                    std::lock_guard lock(mutex);
                    told += std::to_string(index);
                    ++count;
                    window.ended(index);
                    changed.notify_all();
                  },
                  [](const std::string &) {}, followed, [=](uint32_t index) { return index >= first && index < end; }});
    std::unique_lock lock(mutex);
    changed.wait(lock, [&] { return count == 5; });
    require(told == "01234", "programs told of: " + told);
  };
  over(0, 2, false);
  service.await(4);
  std::this_thread::sleep_for(20ms);
  require(service.text() == "+0 -0 +1 -1", "a pass over the first two: " + service.text());
  over(2, 5, true);
  service.await(12);
  std::this_thread::sleep_for(20ms);
  require(service.text() == "+0 -0 +1 -1 +2 -2 +3 -3 +4 -4 +0 +1", "and one over the rest: " + service.text());
}

// A program stays loaded until its last evaluation ended, however late, and what ends out of turn waits for those before.
void held() {
  Service service(5);
  Window window(5, 3, service.service());
  std::mutex mutex;
  std::condition_variable changed;
  std::vector<uint32_t> told;
  window.start({[&](uint32_t index) {
                  std::lock_guard lock(mutex);
                  told.push_back(index);
                  changed.notify_all();
                },
                [](const std::string &) {}});
  const auto count = [&](size_t least) {
    std::unique_lock lock(mutex);
    changed.wait(lock, [&] { return told.size() >= least; });
    return told.size();
  };
  require(count(3) == 3, "three programs told of");
  std::this_thread::sleep_for(20ms);
  require(count(0) == 3 && service.text() == "+0 +1 +2", "a program runs on while three are loaded: " + service.text());
  window.ended(1);
  std::this_thread::sleep_for(20ms);
  require(service.text() == "+0 +1 +2", "a program ended out of turn: " + service.text());
  window.ended(0);
  require(count(5) == 5, "both places are filled");
  require(service.text() == "+0 +1 +2 -0 -1 +3 +4", "the places of two ended programs: " + service.text());
  bool refused = false;
  try {
    window.start({});
  } catch (const std::logic_error &) {
    refused = true;
  }
  require(refused, "a pass begins within another");
  for (const uint32_t index : {4U, 3U, 2U}) window.ended(index);
  pass(window, service, 5);
}

// As many places as programs: loaded once.
void all() {
  Service service(3);
  {
    Window window(3, 7, service.service());
    for (int turn = 0; turn < 4; ++turn) pass(window, service, 3);
    require(service.text() == "+0 +1 +2", "a window of every program loads each once: " + service.text());
  }
  require(service.log.size() == 6, "and lets go of them at its end");
}

void failures() {
  Service service(4);
  service.failLoad = 2;
  Window window(4, 2, service.service());
  const auto failed = [&] {
    std::mutex mutex;
    std::condition_variable changed;
    std::vector<std::string> reasons;
    std::vector<uint32_t> told;
    window.start({[&](uint32_t index) {
                    std::lock_guard lock(mutex);
                    told.push_back(index);
                    window.ended(index);
                  },
                  [&](const std::string &reason) {
                    std::lock_guard lock(mutex);
                    reasons.push_back(reason);
                    changed.notify_all();
                  }});
    std::unique_lock lock(mutex);
    changed.wait(lock, [&] { return !reasons.empty(); });
    lock.unlock();
    std::this_thread::sleep_for(20ms);
    window.rest();
    require(reasons.size() == 1 && reasons.front() == "no program 2", "a load that fails is told of once");
    return told;
  };
  require(failed() == std::vector<uint32_t>{0, 1}, "no program after one that failed");
  require(window.failure() == "no program 2" && !window.loadedPrograms(), "the failure stays, nothing loaded");
  require(failed().empty(), "a pass of a window that failed fails at once");

  // One that cannot be let go of is a failure too: its memory is not known to be free.
  Service other(3);
  other.failUnload = 0;
  Window second(3, 1, other.service());
  std::atomic<bool> told = false;
  second.start({[&](uint32_t index) { second.ended(index); }, [&](const std::string &reason) { told = reason == "no program 0"; }});
  while (!told) std::this_thread::sleep_for(1ms);
}

// A pass given up half way, and the next one from its first program.
void halted() {
  // Places are free all along, so that only the halt keeps the pass from going on.
  Service service(12);
  Window window(12, 2, service.service());
  std::atomic<uint32_t> told = 0;
  window.start({[&](uint32_t index) {
                  std::this_thread::sleep_for(5ms);
                  ++told;
                  window.ended(index);
                },
                [](const std::string &) {}});
  while (told < 3) std::this_thread::sleep_for(1ms);
  window.halt();
  const uint32_t before = told;
  std::this_thread::sleep_for(30ms);
  require(before < 12, "the pass ended before it was halted");
  require(told == before, "a halted pass goes on");
  window.rest();
  require(!window.loadedPrograms(), "a halted pass leaves programs loaded");
  pass(window, service, 12);
  require(service.most <= 2, "more programs than places");
}

// Evaluations that end on other threads, in any order, over many passes.
void scattered() {
  constexpr uint32_t kPrograms = 9;
  std::mt19937 random(20261224);
  for (const uint32_t ahead : {1U, 2U, 3U, 5U}) {
    Service service(kPrograms);
    service.takes = 40us;
    Window window(kPrograms, ahead, service.service());
    std::vector<std::thread> enders;
    std::mutex mutex;
    for (int turn = 0; turn < 30; ++turn) {
      std::atomic<uint32_t> left = kPrograms;
      std::atomic<bool> wrong = false;
      window.start({[&](uint32_t index) {
                      std::lock_guard lock(mutex);
                      const auto wait = std::chrono::microseconds(random() % 300);
                      enders.emplace_back([&, index, wait] {
                        std::this_thread::sleep_for(wait);
                        {
                          std::lock_guard held(service.mutex);
                          if (!service.loaded[index]) wrong = true;
                        }
                        window.ended(index);
                        --left;
                      });
                    },
                    [&](const std::string &) { wrong = true; }});
      while (left && !wrong) std::this_thread::sleep_for(50us);
      for (std::thread &one : enders) one.join();
      enders.clear();
      require(!wrong, "a program let go of while it ran, or a failure");
      if (turn % 7 == 6) window.rest();
    }
    require(service.most <= ahead, std::to_string(service.most) + " programs loaded of " + std::to_string(ahead));
  }
}

} // namespace

int main() {
  try {
    within("the order of loads and unloads, at rest and woken", order);
    within("nothing past a last pass", last);
    within("a pass over some of the programs", some);
    within("programs held until they ended", held);
    within("a place for every program", all);
    within("loads and unloads that fail", failures);
    within("a pass given up", halted);
    within("programs that end on other threads", scattered);
  } catch (const std::exception &error) {
    std::cout << "FAIL " << error.what() << '\n';
    return 1;
  }
  std::cout << "ane-window: all checks passed\n";
}
