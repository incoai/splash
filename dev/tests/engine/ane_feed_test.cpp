// ane::Feed against a stand-in for the Neural Engine's client, which holds a lock of its own while it reports an
// evaluation and takes it to start one.
#include "TestChecks.hpp"
#include "ane/Feed.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <exception>
#include <functional>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using splash::test::require;

namespace {

struct Evaluation final {
  uint32_t index = 0;
  std::function<void(bool)> report;
};
using Feed = splash::ane::Feed<Evaluation>;

// Runs `body`, which must end: threads that wait for each other for good cannot be joined, so that ends the test.
void within(const char *what, std::function<void()> body) {
  auto ended = std::make_shared<std::atomic<bool>>(false);
  std::exception_ptr failure;
  std::thread thread([&, ended] {
    try {
      body();
    } catch (...) {
      failure = std::current_exception();
    }
    ended->store(true);
  });
  const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (!ended->load() && std::chrono::steady_clock::now() < until) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  if (!ended->load()) {
    std::cerr << "ane feed tests: FAIL: " << what << ": its threads wait for each other\n" << std::flush;
    std::_Exit(1);
  }
  thread.join();
  if (failure) std::rethrow_exception(failure);
}

// A report on the client's thread, which holds the client's lock, while another thread starts an evaluation, which
// waits for that lock: by add() with a place free, and by a report made elsewhere.
void clash(bool byAdd) {
  std::recursive_mutex client;
  std::atomic<bool> starting = false, reporting = false;
  std::atomic<uint32_t> started = 0;
  Feed feed([&](const Evaluation &) {
    starting = true;
    std::lock_guard lock(client);
    ++started;
  });
  if (byAdd) feed.ended(true);
  else
    for (uint32_t index = 0; index < 2; ++index) feed.add({index, [](bool) {}});
  std::thread reports([&] {
    std::lock_guard lock(client);
    reporting = true;
    while (!starting) std::this_thread::yield();
    feed.ended(true);
  });
  while (!reporting) std::this_thread::yield();
  if (byAdd) {
    feed.add({0, [](bool) {}});
    feed.add({1, [](bool) {}});
  } else
    feed.ended(true);
  reports.join();
  feed.drop();
  require(started == 2, "a place left while another thread started an evaluation was lost: " + std::to_string(started) + " of 2");
}

// The same with lines: a report on the client's thread leaves its line a place while another thread starts one of the
// other line, whose condition was met. Two Feeds in place of the lines wait for each other for good here.
void lines() {
  std::recursive_mutex client;
  std::atomic<bool> starting = false, reporting = false, may = false;
  std::vector<uint32_t> started;
  Feed feed(
      [&](const Evaluation &evaluation) {
        starting = true;
        std::lock_guard lock(client);
        started.push_back(evaluation.index);
      },
      std::vector<Feed::Line>{{0, {}}, {1, [&](const Evaluation &) { return may.load(); }}});
  feed.add({0, [](bool) {}}, 0);
  feed.add({1, [](bool) {}}, 1);
  std::thread reports([&] {
    std::lock_guard lock(client);
    reporting = true;
    while (!starting) std::this_thread::yield();
    feed.ended(true, 0);
  });
  while (!reporting) std::this_thread::yield();
  may = true;
  feed.look();
  reports.join();
  feed.drop();
  require(started == std::vector<uint32_t>{1, 0}, "of two lines' evaluations " + std::to_string(started.size()) + " started");
}

// Each line has its own places, order and condition: one that waits holds back none of the other's; the first line goes
// first; and a drop reports what waits in both, as a failure in either does.
void apart() {
  std::vector<uint32_t> started;
  std::vector<int> reports(8, -1);
  bool may = false;
  Feed feed([&](const Evaluation &evaluation) { started.push_back(evaluation.index); },
            std::vector<Feed::Line>{{1, {}}, {2, [&](const Evaluation &evaluation) { return may || evaluation.index != 5; }}});
  const auto add = [&](uint32_t index, uint32_t line) {
    feed.add({index, [&reports, index](bool success) { reports[index] = success; }}, line);
  };
  const auto are = [&](std::vector<uint32_t> expected, const std::string &when) {
    require(started == expected, "lines, " + when + ": " + std::to_string(started.size()) + " started, not " +
                                     std::to_string(expected.size()) + ", or in another order");
  };
  add(4, 1), add(5, 1), add(6, 1);
  are({4}, "the second waits for its condition");
  add(0, 0), add(1, 0);
  are({4, 0}, "the other line has its own place");
  feed.ended(true, 1);
  are({4, 0}, "a place of the line whose oldest may not start");
  feed.ended(true, 0);
  are({4, 0, 1}, "a place of the other line");
  add(2, 0);
  may = true;
  feed.look();
  are({4, 0, 1, 5, 6}, "the condition met, two places");
  feed.ended(true, 0);
  are({4, 0, 1, 5, 6, 2}, "its end starts the first line's");
  add(3, 0), add(7, 1);
  feed.ended(false, 1);
  feed.ended(true, 0), feed.ended(true, 1), feed.look();
  are({4, 0, 1, 5, 6, 2}, "after a failure in one line");
  require(reports[3] == 0 && reports[7] == 0, "a failure in one line left another's evaluation unreported");
  // Which of two that both may start goes first.
  started.clear();
  bool open = false;
  Feed both([&](const Evaluation &evaluation) { started.push_back(evaluation.index); },
            std::vector<Feed::Line>{{1, [&](const Evaluation &) { return open; }}, {1, [&](const Evaluation &) { return open; }}});
  both.add({1, [](bool) {}}, 1);
  both.add({0, [](bool) {}}, 0);
  open = true;
  both.look();
  are({0, 1}, "the first line goes first");
}

// Reports from several threads while more are added: each starts once, in order, and never two at a time.
void order() {
  constexpr uint32_t kCount = 20000, kThreads = 4;
  std::vector<uint32_t> started;
  std::atomic<bool> inside = false, overlapped = false;
  Feed feed([&](const Evaluation &evaluation) {
    if (inside.exchange(true)) {
      overlapped = true;
      return;
    }
    started.push_back(evaluation.index);
    inside = false;
  });
  std::vector<std::thread> threads;
  for (uint32_t thread = 0; thread < kThreads; ++thread)
    threads.emplace_back([&] {
      for (uint32_t index = 0; index < kCount / kThreads; ++index) feed.ended(true);
    });
  for (uint32_t index = 0; index < kCount; ++index) feed.add({index, [](bool) {}});
  for (std::thread &thread : threads) thread.join();
  feed.drop();
  require(!overlapped, "two evaluations were started at a time");
  require(started.size() == kCount, "started " + std::to_string(started.size()) + " of " + std::to_string(kCount));
  for (uint32_t index = 0; index < kCount; ++index) require(started[index] == index, "evaluations started out of order");
}

// Each end starts one, the oldest that waits.
void places() {
  std::vector<uint32_t> started;
  Feed feed([&](const Evaluation &evaluation) { started.push_back(evaluation.index); });
  for (uint32_t index = 0; index < 5; ++index) feed.add({index, [](bool) {}});
  require(started.empty(), "an evaluation started without a place");
  for (uint32_t ends = 1; ends <= 3; ++ends) {
    feed.ended(true);
    require(started.size() == ends && started.back() == ends - 1,
            "end " + std::to_string(ends) + " started " + std::to_string(started.size()) + ", evaluation " +
                (started.empty() ? "none" : std::to_string(started.back())) + " last");
  }
  feed.drop();
}

// Places free from the start, and a condition: the oldest that waits holds back the rest until it may start, which is
// asked again when told to look, when one ends and when one is added.
void conditions() {
  std::vector<uint32_t> started;
  uint32_t allowed = 0;
  Feed feed([&](const Evaluation &evaluation) { started.push_back(evaluation.index); }, 2,
            [&](const Evaluation &evaluation) { return evaluation.index < allowed; });
  const auto are = [&](std::vector<uint32_t> expected, const std::string &when) {
    require(started == expected, when + ": " + std::to_string(started.size()) + " started, not " + std::to_string(expected.size()));
  };
  for (uint32_t index = 0; index < 6; ++index) feed.add({index, [](bool) {}});
  are({}, "none may start");
  allowed = 1;
  are({}, "nobody looked");
  feed.look();
  are({0}, "the first may start");
  allowed = 6;
  feed.look();
  are({0, 1}, "two places and no more");
  feed.look();
  are({0, 1}, "no place left");
  allowed = 2;
  feed.ended(true);
  are({0, 1}, "a place, but the next may not start");
  allowed = 3;
  feed.add({6, [](bool) {}});
  are({0, 1, 2}, "one added later looks for the oldest");
  allowed = 7;
  feed.ended(true);
  feed.ended(true);
  are({0, 1, 2, 3, 4}, "each end starts the next");
  std::vector<bool> reports;
  feed.add({7, [&](bool success) { reports.push_back(success); }});
  allowed = 0;
  feed.drop(false);
  allowed = 8;
  feed.look();
  feed.ended(true);
  are({0, 1, 2, 3, 4}, "after a drop");
  require(reports == std::vector<bool>{false}, "one that waited for its condition was not reported dropped");
}

// Looks from several threads beside ends, while the condition moves on: none is lost, and all start in order.
void looks() {
  constexpr uint32_t kCount = 20000;
  std::vector<uint32_t> started;
  std::atomic<uint32_t> allowed = 0;
  Feed feed([&](const Evaluation &evaluation) { started.push_back(evaluation.index); }, kCount,
            [&](const Evaluation &evaluation) { return evaluation.index < allowed.load(); });
  std::vector<std::thread> threads;
  for (uint32_t thread = 0; thread < 4; ++thread)
    threads.emplace_back([&] {
      while (allowed.fetch_add(1) < kCount) feed.look();
    });
  for (uint32_t index = 0; index < kCount; ++index) feed.add({index, [](bool) {}});
  for (std::thread &thread : threads) thread.join();
  feed.drop();
  require(started.size() == kCount, "looks started " + std::to_string(started.size()) + " of " + std::to_string(kCount));
  for (uint32_t index = 0; index < kCount; ++index) require(started[index] == index, "looks started evaluations out of order");
}

// drop() waits for the one starting, and none starts after it.
void dropped() {
  std::atomic<bool> starting = false, go = false, whole = false;
  std::atomic<uint32_t> started = 0, unread = 0;
  Feed feed([&](const Evaluation &) {
    ++started;
    starting = true;
    while (!go) std::this_thread::yield();
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    whole = true;
  });
  for (uint32_t index = 0; index < 3; ++index) feed.add({index, [&](bool success) { unread += success; }});
  std::thread starts([&] { feed.ended(true); });
  while (!starting) std::this_thread::yield();
  go = true;
  feed.drop(true);
  const bool waited = whole;
  starts.join();
  require(waited, "drop() returned while an evaluation was starting");
  for (uint32_t index = 0; index < 4; ++index) feed.ended(true);
  require(started == 1 && unread == 2, "drop() left " + std::to_string(started - 1) + " to start, and reported " + std::to_string(unread) + " of 2");
}

// One that cannot start, and one that ends in failure: it and the rest are reported failed, and none starts.
void failures(bool throws) {
  std::vector<int> reports(4, -1);
  uint32_t started = 0;
  Feed *self = nullptr;
  Feed feed([&](const Evaluation &evaluation) {
    ++started;
    if (throws) throw std::runtime_error("refused");
    evaluation.report(false);
  });
  self = &feed;
  for (uint32_t index = 0; index < reports.size(); ++index)
    feed.add({index, [&, index](bool success) {
                require(reports[index] == -1, "an evaluation was reported twice");
                reports[index] = success;
                self->ended(success);
              }});
  feed.ended(true);
  feed.ended(true);
  feed.drop();
  require(started == 1, "after a failure " + std::to_string(started - 1) + " more started");
  for (const int report : reports) require(report == 0, "an evaluation after a failure was not reported failed");
}

// Nothing starts after a stop, a place free or not: what is added after a failure is reported failed, after a drop as
// the drop says, and a drop after a failure does not make it a success.
void stopped() {
  for (const bool failed : {true, false})
    for (const bool unread : {true, false}) {
      uint32_t started = 0;
      std::vector<int> reports;
      Feed feed([&](const Evaluation &) { ++started; });
      for (uint32_t place = 0; place < 3; ++place) feed.ended(true);
      if (failed) feed.ended(false);
      feed.drop(unread);
      feed.ended(true);
      for (uint32_t index = 0; index < 2; ++index) feed.add({index, [&](bool success) { reports.push_back(success); }});
      const std::string where = failed ? "after a failure" : unread ? "after an unread drop" : "after a drop";
      require(!started, std::to_string(started) + " evaluations added " + where + " started");
      const int expected = !failed && unread;
      require(reports == std::vector<int>{expected, expected}, "evaluations added " + where + " were not reported as those it stopped");
    }
}

// A drop on one thread while another adds: whatever the order, each evaluation is started or reported, never both, and
// none starts once drop() has returned.
void raced() {
  constexpr uint32_t kCount = 64;
  std::vector<std::atomic<uint32_t>> seen(kCount);
  std::atomic<bool> returned = false, late = false, go = false;
  Feed feed([&](const Evaluation &evaluation) {
    if (returned) late = true;
    ++seen[evaluation.index];
  });
  for (uint32_t place = 0; place < kCount; ++place) feed.ended(true);
  std::thread adds([&] {
    while (!go) std::this_thread::yield();
    for (uint32_t index = 0; index < kCount; ++index) feed.add({index, [&, index](bool) { ++seen[index]; }});
  });
  go = true;
  feed.drop(true);
  returned = true;
  adds.join();
  require(!late, "an evaluation started after drop() had returned");
  for (uint32_t index = 0; index < kCount; ++index)
    require(seen[index] == 1, "evaluation " + std::to_string(index) + " was started or reported " + std::to_string(seen[index]) + " times");
}

// A client that reports each inside its start: they run in a loop, not each inside the last.
void inside() {
  constexpr uint32_t kCount = 300000;
  uint32_t started = 0, depth = 0, deepest = 0;
  Feed feed([&](const Evaluation &evaluation) {
    ++started;
    deepest = std::max(deepest, ++depth);
    if (depth < 100) evaluation.report(true);
    --depth;
  });
  for (uint32_t index = 0; index < kCount; ++index) feed.add({index, [&](bool success) { feed.ended(success); }});
  feed.ended(true);
  feed.drop();
  require(deepest == 1, "an evaluation was started inside the start of another");
  require(started == kCount, "reports inside starts started " + std::to_string(started) + " of " + std::to_string(kCount));
}

} // namespace

int main() {
  try {
    for (uint32_t round = 0; round < 200; ++round) {
      within("a start by add() beside a report on the client's thread", [] { clash(true); });
      within("a start by a report beside one on the client's thread", [] { clash(false); });
      within("a start of one line beside a report of another's on the client's thread", lines);
    }
    for (uint32_t round = 0; round < 20; ++round) within("reports from four threads", order);
    within("ends one by one", places);
    within("places and a condition", conditions);
    within("lines apart", apart);
    for (uint32_t round = 0; round < 20; ++round) within("looks from four threads", looks);
    within("a drop beside a start", dropped);
    within("a start that throws", [] { failures(true); });
    within("an evaluation that fails", [] { failures(false); });
    within("reports inside starts", inside);
    within("evaluations added after a stop", stopped);
    for (uint32_t round = 0; round < 500; ++round) within("a drop beside adds", raced);
  } catch (const std::exception &error) {
    std::cerr << "ane feed tests: FAIL: " << error.what() << '\n';
    return 1;
  }
  std::cout << "ane feed tests passed\n";
}
