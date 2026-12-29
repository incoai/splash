#include "model/Model.hpp"
#include "model/LoraAdapter.hpp"

#include <algorithm>
#include <condition_variable>
#include <exception>
#include <map>
#include <mutex>
#include <thread>
#include <unordered_map>

namespace splash::model {

std::span<const uint32_t> adapterInvocationTokens(const RequestAdapter &adapter,
                                                   std::span<const uint32_t> startup) noexcept {
  if (!adapter) return startup;
  return *adapter ? (*adapter)->invocationTokens() : std::span<const uint32_t>{};
}

struct AdapterRegistry::State {
  using Handle = std::shared_ptr<const PreparedLoraAdapter>;
  struct Lease {
    // Null selects the implicit startup adapter. Explicit base is never pinned.
    Handle adapter;
    uint64_t expiry;
  };
  struct Job {
    std::string name;
    uint64_t deadline;
    uint64_t validation = 0;
    bool awaitingTokenizer = false;
    std::mutex mutex;
    std::condition_variable condition;
    std::function<void()> ownerStep;
    std::function<bool()> gpuReady;
    std::function<void()> gpuSettle;
    bool gpuStarted = false;
    bool needsIdle = false;
    bool stepDone = false;
    bool stopping = false;
    bool finished = false;
    bool expired = false;
    std::exception_ptr stepError;
    std::exception_ptr error;
    Handle prepared;
    std::unique_ptr<AdapterOwner::Commit> workspaceCommit;
    std::thread worker;
  };

  Prepare prepare;
  std::function<void()> releaseWorkspace;
  std::optional<Startup> startup;
  std::function<uint64_t()> unixMicros;
  uint64_t aliasLimit;
  std::map<std::string, Handle> aliases;
  std::unordered_map<uint64_t, Lease> leases;
  // A retired version is still reusable while pinned by a lease or request.
  std::unordered_map<std::string, std::weak_ptr<const PreparedLoraAdapter>> versions;
  std::unique_ptr<Job> job;
  bool workspaceHeld = false;

  void requireTime(uint64_t deadline) const {
    if (unixMicros() >= deadline)
      throw std::invalid_argument("adapter command deadline expired");
  }

  const Handle &lookup(const std::string &name) const {
    auto found = aliases.find(name);
    if (found == aliases.end()) throw std::invalid_argument("unknown adapter: " + name);
    return found->second;
  }

  Handle reuse(std::string_view source) const {
    for (const auto &[key, weak] : versions)
      if (auto version = weak.lock(); version && version->sourceFingerprint() == source)
        return version;
    return {};
  }

  Progress advance(bool idle, const Accept &accept);
};

AdapterRegistry::AdapterRegistry(Prepare prepare, std::function<void()> releaseWorkspace,
                                 std::optional<Startup> startup, std::function<uint64_t()> unixMicros,
                                 uint64_t aliasLimit)
    : state_(std::make_unique<State>()) {
  state_->prepare = std::move(prepare);
  state_->releaseWorkspace = std::move(releaseWorkspace);
  state_->startup = std::move(startup);
  state_->unixMicros = std::move(unixMicros);
  state_->aliasLimit = aliasLimit;
}

AdapterRegistry::~AdapterRegistry() {
  auto &job = state_->job;
  if (job) {
    {
      std::unique_lock lock(job->mutex);
      if (job->gpuStarted) {
        auto settle = job->gpuSettle;
        lock.unlock();
        std::exception_ptr error;
        try { settle(); } catch (...) { error = std::current_exception(); }
        lock.lock();
        job->stepError = error;
      }
      job->stopping = true;
    }
    job->condition.notify_all();
    if (job->worker.joinable()) job->worker.join();
  }
}

bool AdapterRegistry::preparing() const noexcept { return bool(state_->job); }

bool AdapterRegistry::gpuBusy() const noexcept {
  if (!preparing()) return false;
  std::lock_guard lock(state_->job->mutex);
  return state_->job->gpuStarted;
}

std::optional<uint64_t> AdapterRegistry::nextDeadline() const {
  std::optional<uint64_t> next;
  if (preparing() && !state_->job->expired) next = state_->job->deadline;
  for (const auto &[id, lease] : state_->leases)
    if (!next || lease.expiry < *next) next = lease.expiry;
  return next;
}

void AdapterRegistry::expire(uint64_t now) {
  auto &job = state_->job;
  if (job && job->awaitingTokenizer && job->deadline <= now) job.reset();
  std::erase_if(state_->leases, [now](const auto &entry) { return entry.second.expiry <= now; });
}

AdapterRegistry::Selection AdapterRegistry::select(const std::string &name, uint64_t lease) const {
  if (lease) {
    const auto found = state_->leases.find(lease);
    if (found == state_->leases.end()) throw std::invalid_argument("unknown adapter lease");
    if (const auto &adapter = found->second.adapter)
      return {adapter, adapter->cacheKey(), adapter->tokenizerSize()};
  } else if (name == "base") {
    return state_->startup ? Selection{State::Handle{}, {1, 0}} : Selection{};
  } else if (!name.empty()) {
    const auto &adapter = state_->lookup(name);
    return {adapter, adapter->cacheKey(), adapter->tokenizerSize()};
  }
  const auto &startup = state_->startup;
  if (!startup || startup->addedTokens.empty()) return {};
  return {{}, {}, startup->firstAddedToken + static_cast<uint32_t>(startup->addedTokens.size())};
}

std::vector<std::pair<std::string_view, std::string_view>> AdapterRegistry::list() const {
  std::vector<std::pair<std::string_view, std::string_view>> result;
  result.reserve(state_->aliases.size());
  for (const auto &[name, adapter] : state_->aliases)
    result.emplace_back(name, adapter->fingerprint());
  return result;
}

void AdapterRegistry::pin(const std::string &name, uint64_t lease, uint64_t expiry, uint64_t deadline,
                          const Accept &accept) {
  auto &s = *state_;
  s.requireTime(deadline);
  State::Handle adapter;
  if (name.empty()) {
    if (!s.startup) throw std::invalid_argument("no startup adapter");
  } else {
    adapter = s.lookup(name);
  }
  if (expiry <= s.unixMicros()) throw std::invalid_argument("adapter lease has expired");
  if (s.leases.size() >= 4096) throw std::invalid_argument("adapter lease capacity exhausted");
  if (adapter)
    accept({adapter->addedTokens(), adapter->firstAddedToken(), adapter->fingerprint()});
  else
    accept({s.startup->addedTokens, s.startup->firstAddedToken,
            s.startup->version.empty() ? std::nullopt : std::optional<std::string_view>(s.startup->version)});
  s.requireTime(deadline);
  if (expiry <= s.unixMicros()) throw std::invalid_argument("adapter lease has expired");
  if (!s.leases.emplace(lease, State::Lease{std::move(adapter), expiry}).second)
    throw std::invalid_argument("adapter lease already exists");
}

void AdapterRegistry::release(uint64_t lease, uint64_t) {
  // Cleanup is idempotent even when the command reaches the engine late.
  state_->leases.erase(lease);
}

std::string AdapterRegistry::unload(const std::string &name, uint64_t deadline) {
  auto &s = *state_;
  s.requireTime(deadline);
  if (name.empty() || name == "base") throw std::invalid_argument("adapter name is empty or reserved");
  if (s.job && s.job->name == name) throw std::invalid_argument("adapter registration is busy");
  std::string version(s.lookup(name)->fingerprint());
  s.requireTime(deadline);
  s.aliases.erase(name);
  return version;
}

void AdapterRegistry::start(const std::string &name, const std::filesystem::path &path, uint64_t deadline,
                            const std::function<void()> &notifier, uint64_t validation) {
  auto &s = *state_;
  s.requireTime(deadline);
  if (name.empty() || name == "base") throw std::invalid_argument("adapter name is empty or reserved");
  if (s.job) throw std::invalid_argument("adapter registration is busy");
  if (!s.prepare) throw std::invalid_argument("adapter registration is unavailable");
  if (!s.aliases.contains(name) && s.aliases.size() >= s.aliasLimit)
    throw std::invalid_argument("adapter alias capacity exhausted");
  if (!path.is_absolute() || path.lexically_normal() != path)
    throw std::invalid_argument("adapter path must be absolute and canonical");
  s.requireTime(deadline);
  auto pending = std::make_unique<State::Job>();
  auto *job = pending.get();
  job->name = name;
  job->deadline = deadline;
  job->validation = validation;
  job->worker = std::thread([this, job, path, notifier] {
    auto invoke = [job, notifier](const std::function<void()> &step, bool idle,
                                  const std::function<bool()> &ready,
                                  const std::function<void()> &settle) {
      std::unique_lock lock(job->mutex);
      if (job->stopping) throw std::runtime_error("adapter registration stopped");
      job->ownerStep = step;
      job->gpuReady = ready;
      job->gpuSettle = settle;
      job->gpuStarted = false;
      job->needsIdle = idle;
      job->stepDone = false;
      job->stepError = {};
      if (notifier) notifier();
      job->condition.wait(lock, [job] { return job->stepDone || job->stopping; });
      if (job->stepError) std::rethrow_exception(job->stepError);
      if (job->stopping) throw std::runtime_error("adapter registration stopped");
    };
    try {
      AdapterOwner owner;
      owner.notify = notifier;
      owner.checkCancelled = [this, job] {
        {
          std::lock_guard lock(job->mutex);
          if (job->stopping)
            throw std::runtime_error("adapter registration stopped");
        }
        if (state_->unixMicros() >= job->deadline)
          throw std::invalid_argument("adapter command deadline expired");
      };
      owner.run = [&](const std::function<void()> &step, bool idle) { invoke(step, idle, {}, {}); };
      owner.stage = [job](std::unique_ptr<AdapterOwner::Commit> commit) {
        job->workspaceCommit = std::move(commit);
      };
      owner.gpu = [&](const std::function<void()> &start, const std::function<bool()> &ready,
                      const std::function<void()> &settle) {
        invoke(start, true, ready, settle);
      };
      auto reuse = [&](std::string_view hash) {
        State::Handle result;
        invoke([&] { result = state_->reuse(hash); }, false, {}, {});
        return result;
      };
      job->prepared = state_->prepare(path, reuse, owner);
    } catch (...) {
      job->error = std::current_exception();
    }
    {
      std::lock_guard lock(job->mutex);
      job->finished = true;
    }
    if (notifier) notifier();
  });
  s.job = std::move(pending);
  s.workspaceHeld = true;
}

void AdapterRegistry::resolveTokenizer(uint64_t validation, bool commit, uint64_t deadline) {
  auto &job = state_->job;
  if (!job || !job->awaitingTokenizer || job->validation != validation)
    throw std::invalid_argument("unknown adapter tokenizer validation");
  if (!commit) {
    job.reset();
    return;
  }
  // The next idle poll publishes under the earlier of the two deadlines.
  job->deadline = std::min(job->deadline, deadline);
  job->awaitingTokenizer = false;
  job->validation = 0;
}

AdapterRegistry::Progress AdapterRegistry::State::advance(bool idle, const Accept &accept) {
  auto &current = *job;
  if (current.awaitingTokenizer) return {};
  // Report expiration once. A submitted GPU step still needs settling, and
  // the worker still owns its private buffers until it has been joined.
  if (!current.expired && unixMicros() >= current.deadline) {
    current.expired = true;
    throw std::invalid_argument("adapter command deadline expired");
  }
  bool worked = false;
  {
    std::lock_guard lock(current.mutex);
    if (current.ownerStep && (!current.needsIdle || idle)) {
      try {
        if (!current.gpuStarted) {
          requireTime(current.deadline);
          current.ownerStep();
          current.gpuStarted = bool(current.gpuReady);
        }
        if (current.gpuStarted) {
          if (!current.gpuReady()) return {};
          current.gpuSettle();
        }
      } catch (...) {
        current.stepError = std::current_exception();
      }
      current.ownerStep = {};
      current.gpuReady = {};
      current.gpuSettle = {};
      current.gpuStarted = false;
      current.stepDone = true;
      current.condition.notify_one();
      worked = true;
    }
    if (!current.finished || !idle) return {.worked = worked};
  }
  auto finished = std::move(job);
  const bool firstPass = finished->worker.joinable();
  if (firstPass) finished->worker.join();
  if (finished->expired) return {.worked = true};
  if (finished->error) std::rethrow_exception(finished->error);
  requireTime(finished->deadline);
  auto prepared = std::move(finished->prepared);
  if (!prepared) throw std::invalid_argument("adapter preparation returned no adapter");
  std::string version(prepared->fingerprint());
  if (const auto found = versions.find(version); found != versions.end())
    if (auto existing = found->second.lock()) prepared = std::move(existing);
  if (firstPass) {
    accept({prepared->addedTokens(), prepared->firstAddedToken(), version});
    // The metadata check can outlast the caller's deadline.
    requireTime(finished->deadline);
    if (finished->validation && !prepared->addedTokens().empty()) {
      finished->prepared = std::move(prepared);
      finished->awaitingTokenizer = true;
      job = std::move(finished);
      return {.worked = true, .needsValidation = true};
    }
  }
  versions[version] = prepared;
  requireTime(finished->deadline);
  aliases.insert_or_assign(finished->name, std::move(prepared));
  if (finished->workspaceCommit) finished->workspaceCommit->apply();
  std::erase_if(versions, [](const auto &entry) { return entry.second.expired(); });
  return {true, std::move(finished->name), std::move(version)};
}

AdapterRegistry::Progress AdapterRegistry::poll(bool idle, const Accept &accept) {
  return state_->advance(idle, accept);
}

void AdapterRegistry::releaseUnusedWorkspace() {
  auto &s = *state_;
  if (s.workspaceHeld && !s.job && s.aliases.empty() && s.leases.empty() &&
      std::ranges::all_of(s.versions, [](const auto &entry) { return entry.second.expired(); })) {
    if (s.releaseWorkspace) s.releaseWorkspace();
    s.versions.clear();
    s.workspaceHeld = false;
  }
}

} // namespace splash::model
