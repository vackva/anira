#include <anira/abi/enums.h>
#include <anira/abi/handler.h>
#include <anira/abi/status.h>

#include <anira/anira.hpp>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "../abi/handler_support.h"
#include "capi/handler.h"
#include "gtest/gtest.h"
#include "scheduler/SessionElement.h"
#include "scheduler/UpstreamLink.h"

// The upstream link (anira_contract_hard_set_upstream): a downstream handler whose task of every
// hop runs after the upstream's task of the same hop has ended, with that task's bound output
// copied into the downstream task's Static input. Two handlers over test engines stream frames
// whose every value is the frame's number: the upstream returns its input, the downstream returns
// its bound input and records, for every task, whether that input was its own frame's number (the
// upstream's output of the same hop), zeros (an upstream hop that ended without a result) or
// another number (another hop's output, which must never happen). The engines record when the
// upstream finished each hop and when the downstream started it, so the release order is checked
// after the run. Gates in the engines hold inferences where a test needs a task held for its
// upstream hop.

namespace {

constexpr int64_t k_hop = 64;
constexpr double k_rate = 48000.0;
constexpr double k_budget_ms = 20.0;
constexpr size_t k_max_frames = size_t{1} << 14U;
constexpr auto k_settle = std::chrono::seconds(5);  // a passing test never waits this long

int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

/// What the two engines share with the test.
struct Board {
    std::array<std::atomic<int64_t>, k_max_frames> m_up_end_ns{};      ///< 0: never finished
    std::array<std::atomic<int64_t>, k_max_frames> m_down_start_ns{};  ///< 0: never started
    std::atomic<int> m_up_calls{0}, m_down_calls{0};
    std::atomic<int> m_up_entered{0};  ///< upstream inferences that entered the engine
    std::atomic<int> m_matched{0}, m_zeros{0}, m_other{0};
    std::atomic<float> m_first_other_own{0.0F}, m_first_other_bound{0.0F};
    std::atomic<int> m_up_sleep_us{0}, m_down_sleep_us{0};
    std::atomic<bool> m_up_open{true}, m_down_open{true};
    std::atomic<int> m_down_stall_frame{-1};  ///< the downstream task of this frame stalls
    std::atomic<int> m_down_stall_ms{0};

    /// Counts of the bound inputs since a mark.
    struct Counts {
        int m_matched = 0, m_zeros = 0, m_other = 0;
    };
    Counts counts() const { return {m_matched.load(), m_zeros.load(), m_other.load()}; }
};

void nap(uint32_t& state, int max_us) {
    state ^= state << 13U;
    state ^= state >> 17U;
    state ^= state << 5U;
    if (max_us > 0) {
        std::this_thread::sleep_for(
            std::chrono::microseconds(state % static_cast<uint32_t>(max_us)));
    }
}

/// The upstream (identity) or the downstream (its bound input) of the link, by `downstream`.
class LinkEngine final : public anira::Engine {
public:
    LinkEngine(std::shared_ptr<Board> board, bool downstream)
        : anira::Engine(downstream ? "test.link.downstream" : "test.link.upstream")
        , m_board(std::move(board))
        , m_downstream(downstream) {}
    uint32_t flags() const noexcept override { return ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL; }
    std::unique_ptr<anira::Engine::Loaded> load(const anira::EngineLoadInfo& /*info*/) override {
        return std::make_unique<Loaded>(m_board, m_downstream);
    }

private:
    class Prepared final : public anira::Engine::Prepared {
    public:
        Prepared(std::shared_ptr<Board> board, bool downstream, size_t bound)
            : m_board(std::move(board)), m_downstream(downstream), m_bound(bound) {}
        anira_status process(anira::EngineContext& ctx) noexcept override {
            Board& b = *m_board;
            const auto inputs = ctx.inputs();
            const float* in = inputs[0].data_f32();
            float* out = ctx.outputs()[0].data_f32();
            if (in == nullptr || out == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
            const float own = in[0];
            const auto frame = static_cast<size_t>(own);
            const bool counted = own > 0.0F && frame < k_max_frames;  // not the warm-up's zeros
            if (!m_downstream) {
                b.m_up_entered.fetch_add(1);
                while (!b.m_up_open.load()) {
                    std::this_thread::sleep_for(std::chrono::microseconds(100));
                }
                nap(m_rng, b.m_up_sleep_us.load());
                std::memcpy(out, in, sizeof(float) * k_hop);
                if (counted) { b.m_up_end_ns[frame].store(now_ns()); }
                b.m_up_calls.fetch_add(1);
                return ANIRA_OK;
            }
            if (counted) {
                int64_t never = 0;
                b.m_down_start_ns[frame].compare_exchange_strong(never, now_ns());
            }
            b.m_down_calls.fetch_add(1);
            while (!b.m_down_open.load()) {
                std::this_thread::sleep_for(std::chrono::microseconds(100));
            }
            if (counted && static_cast<int>(frame) == b.m_down_stall_frame.load()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(b.m_down_stall_ms.load()));
            }
            nap(m_rng, b.m_down_sleep_us.load());
            const float* bound = m_bound < inputs.size() ? inputs[m_bound].data_f32() : nullptr;
            const float value = bound != nullptr ? bound[0] : 0.0F;
            if (counted) {
                if (value == own) {
                    b.m_matched.fetch_add(1);
                } else if (value == 0.0F) {
                    b.m_zeros.fetch_add(1);
                } else if (b.m_other.fetch_add(1) == 0) {
                    b.m_first_other_own.store(own);
                    b.m_first_other_bound.store(value);
                }
            }
            for (int64_t i = 0; i < k_hop; ++i) { out[i] = value; }
            return ANIRA_OK;
        }

    private:
        std::shared_ptr<Board> m_board;
        bool m_downstream;
        size_t m_bound;
        uint32_t m_rng = 0x9E3779B9U;
    };
    class Loaded final : public anira::Engine::Loaded {
    public:
        Loaded(std::shared_ptr<Board> board, bool downstream)
            : m_board(std::move(board)), m_downstream(downstream) {}
        std::unique_ptr<anira::Engine::Prepared> prepare(const anira::PrepareInfo& info) override {
            const auto names = info.input_names();
            size_t bound = names.size();
            for (size_t i = 0; i < names.size(); ++i) {
                if (std::string(names[i]) == "bound") { bound = i; }
            }
            return std::make_unique<Prepared>(m_board, m_downstream, bound);
        }

    private:
        std::shared_ptr<Board> m_board;
        bool m_downstream;
    };

    std::shared_ptr<Board> m_board;
    bool m_downstream;
};

/// One handler over a LinkEngine, with its own context; the downstream one linked after `up`.
struct Session {
    std::shared_ptr<LinkEngine> m_engine;
    std::unique_ptr<anira::Context> m_context;
    std::unique_ptr<anira::InferenceHandler> m_handler;

    /// `host_block`: the host's fixed block, in samples (k_hop: one hop per push).
    Session(const std::shared_ptr<Board>& board, const Session* up, int64_t host_block = k_hop) {
        m_engine = std::make_shared<LinkEngine>(board, up != nullptr);
        anira::ModelConfig model;
        model.add_model(m_engine->id());
        model.input(anira_test::stream_tensor("in", 1, k_hop, k_hop));
        if (up != nullptr) {
            model.input(anira::TensorSpec("bound", ANIRA_DTYPE_F32, ANIRA_ROLE_STATIC)
                            .axis(0, ANIRA_AXIS_FEATURE, k_hop));
        }
        model.output(anira_test::stream_tensor("out", 1, k_hop, k_hop));
        model.state(ANIRA_MODEL_STATEFUL);
        model.max_instances(1);
        anira::ContextConfig config;
        config.threads(2, ANIRA_WAIT_SPIN_BACKOFF);
        m_context = std::make_unique<anira::Context>(config);
        anira::Pipeline pipeline;
        pipeline.add_engine(m_engine);
        pipeline.add_inference(model);
        m_handler = std::make_unique<anira::InferenceHandler>(*m_context, pipeline);
        anira::Hard hard;
        hard.host_block_min = static_cast<double>(host_block);
        hard.host_block_max = static_cast<double>(host_block);
        hard.host_rate = k_rate;
        hard.budget = std::chrono::duration<double, std::milli>(k_budget_ms);
        hard.warmup = ANIRA_WARMUP_FIXED;
        hard.warmup_iterations = 1;
        hard.on_miss = ANIRA_MISS_ZEROS;
        hard.wait_ratio = 0.0;
        if (up != nullptr) {
            hard.upstream = anira::Upstream{.handler = up->m_handler->native(),
                                            .output = "out",
                                            .input = "bound"};
        }
        m_handler->prepare(hard);
        m_handler->reset();
    }
    ~Session() { destroy(); }
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    Session(Session&&) = delete;
    Session& operator=(Session&&) = delete;

    /// The handler goes before its context.
    void destroy() {
        m_handler.reset();
        m_context.reset();
    }
    bool alive() const { return m_handler != nullptr; }
    std::shared_ptr<anira::SessionElement> session() const {
        return m_handler->native()->m_manager->shared_session();
    }
    bool linked() const {
        const std::optional<anira_upstream_info> info = m_handler->upstream();
        return info.has_value() && info->linked != 0;
    }
};

/// The driving thread: one frame per hop into both handlers (the upstream first) and a
/// non-waiting pop of both.
class Host {
public:
    Host(Session& up, Session& down) : m_up(up), m_down(down) {}

    /// The next frame; `push_down` false skips the downstream's push and pop (the frame is the
    /// upstream's alone). Returns the frame's number.
    int hop(bool push_down = true, int pace_us = 700) {
        const int frame = ++m_frame;
        std::fill(m_in.begin(), m_in.end(), static_cast<float>(frame));
        const float* plane = m_in.data();
        const std::array<int64_t, 2> shape{1, k_hop};
        const auto in =
            anira::Tensor::from_host_planar<const float>(std::span<const float* const>(&plane, 1),
                                                         shape);
        const auto out = anira::Tensor::from_host(m_out.data(), ANIRA_DTYPE_F32, shape);
        size_t got = 0;
        if (m_up.alive()) { EXPECT_EQ(m_up.m_handler->push_data(in, 0), ANIRA_OK); }
        if (push_down && m_down.alive()) {
            EXPECT_EQ(m_down.m_handler->push_data(in, 0), ANIRA_OK);
        }
        if (m_up.alive()) {
            static_cast<void>(m_up.m_handler->pop_data(out, 0, &got));
            m_up_delivered += got == static_cast<size_t>(k_hop) ? 1 : 0;
        }
        if (push_down && m_down.alive()) {
            got = 0;
            static_cast<void>(m_down.m_handler->pop_data(out, 0, &got));
            m_down_delivered += got == static_cast<size_t>(k_hop) ? 1 : 0;
        }
        if (pace_us > 0) { std::this_thread::sleep_for(std::chrono::microseconds(pace_us)); }
        return frame;
    }

    int m_up_delivered = 0, m_down_delivered = 0;  ///< pops that delivered a whole frame

private:
    Session& m_up;
    Session& m_down;
    int m_frame = 0;
    std::vector<float> m_in = std::vector<float>(k_hop);
    std::vector<float> m_out = std::vector<float>(k_hop);
};

/// Waits until `cond` holds, at most k_settle, popping both handlers meanwhile; false at the
/// bound.
template <class Cond>
bool settle(Session& up, Session& down, Cond&& cond) {
    const auto deadline = std::chrono::steady_clock::now() + k_settle;
    std::vector<float> out(k_hop);
    const std::array<int64_t, 2> shape{1, k_hop};
    const auto tensor = anira::Tensor::from_host(out.data(), ANIRA_DTYPE_F32, shape);
    while (!cond()) {
        if (std::chrono::steady_clock::now() > deadline) { return false; }
        size_t got = 0;
        if (up.alive()) { static_cast<void>(up.m_handler->pop_data(tensor, 0, &got)); }
        if (down.alive()) { static_cast<void>(down.m_handler->pop_data(tensor, 0, &got)); }
        std::this_thread::sleep_for(std::chrono::microseconds(500));
    }
    return true;
}

/// Downstream tasks that started before the upstream task of their hop had finished (both
/// recorded): a release before the upstream hop ended.
int early_starts(const Board& b, int frames) {
    int early = 0;
    for (int f = 1; f <= frames && static_cast<size_t>(f) < k_max_frames; ++f) {
        const int64_t start = b.m_down_start_ns[static_cast<size_t>(f)].load();
        const int64_t end = b.m_up_end_ns[static_cast<size_t>(f)].load();
        if (start != 0 && end != 0 && start < end) { ++early; }
    }
    return early;
}

class UpstreamLink : public ::testing::Test {
protected:
    std::shared_ptr<Board> m_board = std::make_shared<Board>();
    Session m_up{m_board, nullptr};
    Session m_down{m_board, &m_up};
    Host m_host{m_up, m_down};

    void TearDown() override {
        m_board->m_up_open.store(true);
        m_board->m_down_open.store(true);
    }

    /// Hops on until the downstream has started the newest frame pushed, at most k_settle: after
    /// a backlog the last frames may be dropped (a full pool), so waiting for one fixed frame
    /// could wait for a frame that never runs. False at the bound.
    bool catch_up() {
        const auto deadline = std::chrono::steady_clock::now() + k_settle;
        while (std::chrono::steady_clock::now() < deadline) {
            const int frame = m_host.hop(true, 0);
            const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(20);
            while (std::chrono::steady_clock::now() < until) {
                if (m_board->m_down_start_ns[static_cast<size_t>(frame)].load() != 0) {
                    return true;
                }
                std::this_thread::sleep_for(std::chrono::microseconds(500));
            }
        }
        return false;
    }
};

}  // namespace

// The release order and the data: over 2000 hops with inference times that vary, no downstream
// task starts before the upstream task of its hop has finished, and every bound input is the
// upstream's output of the same hop or zeros (a hop the upstream dropped), never another hop's.
TEST_F(UpstreamLink, ADownstreamTaskRunsAfterItsUpstreamHopWithThatHopsOutput) {
    ASSERT_TRUE(m_down.linked());
    m_board->m_up_sleep_us.store(400);
    m_board->m_down_sleep_us.store(200);
    constexpr int k_frames = 2000;
    int last = 0;
    for (int k = 0; k < k_frames; ++k) { last = m_host.hop(); }
    ASSERT_TRUE(settle(m_up, m_down, [&] { return m_board->m_down_start_ns[last].load() != 0; }))
        << "the last downstream task never started";
    const Board::Counts c = m_board->counts();
    std::printf("[link order] frames %d: matched %d, zeros %d, other %d, early %d\n",
                k_frames,
                c.m_matched,
                c.m_zeros,
                c.m_other,
                early_starts(*m_board, last));
    EXPECT_EQ(early_starts(*m_board, last), 0) << "a downstream task started before its hop ended";
    EXPECT_EQ(c.m_other, 0) << "frame " << m_board->m_first_other_own.load() << " received "
                            << m_board->m_first_other_bound.load();
    EXPECT_GE(c.m_matched, k_frames / 2) << "too few tasks received a result to judge";
}

// Resets of either session in every order, while tasks are in flight: no bound input of another
// hop, and nothing is stranded (the in-order chain reaches the last frame).
TEST_F(UpstreamLink, ResetsOfEitherSessionStrandNothingAndMixNoHops) {
    m_board->m_up_sleep_us.store(600);
    m_board->m_down_sleep_us.store(300);
    constexpr int k_frames = 2000;
    int last = 0;
    int resets = 0;
    for (int k = 0; k < k_frames; ++k) {
        if (k > 0 && k % 37 == 0) {
            switch (resets++ % 4) {
                case 0: m_up.m_handler->reset(); break;
                case 1: m_down.m_handler->reset(); break;
                case 2:
                    m_up.m_handler->reset();
                    m_down.m_handler->reset();
                    break;
                default:
                    m_down.m_handler->reset();
                    m_up.m_handler->reset();
                    break;
            }
        }
        last = m_host.hop(true, 400);
    }
    // The stream continues without resets; a task stranded by one of them would hold every
    // later task of the in-order chain.
    for (int k = 0; k < 50; ++k) { last = m_host.hop(); }
    const bool reached =
        settle(m_up, m_down, [&] { return m_board->m_down_start_ns[last].load() != 0; });
    const Board::Counts c = m_board->counts();
    std::printf(
        "[link resets] frames %d, resets %d: matched %d, zeros %d, other %d, last started "
        "%d\n",
        last,
        resets,
        c.m_matched,
        c.m_zeros,
        c.m_other,
        reached ? 1 : 0);
    EXPECT_TRUE(reached) << "a downstream task was stranded: the last frame never started";
    EXPECT_EQ(c.m_other, 0) << "frame " << m_board->m_first_other_own.load() << " received "
                            << m_board->m_first_other_bound.load();
    EXPECT_GE(c.m_matched, k_frames / 4);

    // The case the run above reaches only by chance: a reset of the upstream alone while its
    // task of frame A is inside the engine and its task of frame B still waits for it. The reset
    // makes B stale, so B is freed without running and without a record; the downstream's task of
    // B must go all the same (the reset ended every hop so far), without another push.
    m_board->m_up_sleep_us.store(0);
    m_board->m_down_sleep_us.store(0);
    const int entered = m_board->m_up_entered.load();
    m_board->m_up_open.store(false);
    m_host.hop(true, 0);
    ASSERT_TRUE(settle(m_up, m_down, [&] { return m_board->m_up_entered.load() > entered; }));
    const int frame_b = m_host.hop(true, 0);
    m_up.m_handler->reset();
    m_board->m_up_open.store(true);
    EXPECT_TRUE(settle(m_up, m_down, [&] {
        return m_board->m_down_start_ns[static_cast<size_t>(frame_b)].load() != 0;
    })) << "the downstream task of a hop whose upstream task the reset discarded was stranded";
}

// A reset enqueues nothing (Core::reset_session; the audio thread's reset makes no system call):
// a downstream task held for an upstream hop that a reset of the upstream ends is not dispatched
// by that reset, but by the downstream's own next call; a reset of the downstream discards it.
TEST_F(UpstreamLink, AResetDispatchesNoHeldTaskTheDownstreamsNextCallDoes) {
    const std::shared_ptr<anira::SessionElement> down = m_down.session();
    const int down_base = m_board->m_down_calls.load();  // the warm-up's
    const int up_base = m_board->m_up_calls.load();
    const int entered = m_board->m_up_entered.load();
    // The upstream's task of frame 1 inside its engine, held there (an upstream task that a reset
    // makes stale before a thread took it ends on that thread, which dispatches the held task
    // itself: not the case under test); the downstream's task of frame 1 held for it.
    m_board->m_up_open.store(false);
    m_host.hop(true, 0);
    ASSERT_TRUE(settle(m_up, m_down, [&] {
        return m_board->m_up_entered.load() > entered && down->m_held_dispatch != nullptr;
    })) << "the downstream task was not held for an upstream task in its engine";
    ASSERT_EQ(m_board->m_down_calls.load(), down_base);

    // Deterministic: the upstream is held in its engine, so no thread but this one touches the
    // downstream's gate; a reset that dispatched the task would have taken it out of the hold.
    m_up.m_handler->reset();
    ASSERT_NE(down->m_held_dispatch, nullptr) << "the upstream's reset dispatched the held task";
    EXPECT_EQ(m_board->m_down_calls.load(), down_base);

    // The downstream's next pop dispatches it, the upstream still held.
    std::vector<float> out(k_hop);
    const std::array<int64_t, 2> shape{1, k_hop};
    const auto tensor = anira::Tensor::from_host(out.data(), ANIRA_DTYPE_F32, shape);
    size_t got = 0;
    static_cast<void>(m_down.m_handler->pop_data(tensor, 0, &got));
    const auto deadline = std::chrono::steady_clock::now() + k_settle;
    while (m_board->m_down_calls.load() == down_base &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    EXPECT_EQ(m_board->m_down_calls.load(), down_base + 1)
        << "the downstream's pop did not dispatch it";
    EXPECT_EQ(m_board->m_up_calls.load(), up_base) << "the upstream ran: the test proves nothing";

    // Again, now with the downstream reset after the upstream: the held task is discarded.
    m_board->m_up_open.store(true);
    ASSERT_TRUE(settle(m_up, m_down, [&] { return m_board->m_up_calls.load() > up_base; }));
    m_board->m_up_open.store(false);
    const int calls = m_board->m_down_calls.load();
    const int entered_again = m_board->m_up_entered.load();
    const int frame = m_host.hop(true, 0);
    ASSERT_TRUE(settle(m_up, m_down, [&] {
        return m_board->m_up_entered.load() > entered_again && down->m_held_dispatch != nullptr;
    })) << "the second downstream task was not held";
    m_up.m_handler->reset();
    m_down.m_handler->reset();
    EXPECT_EQ(down->m_held_dispatch, nullptr) << "the downstream's reset kept the held task";
    EXPECT_EQ(m_board->m_down_calls.load(), calls) << "a reset dispatched the held task";
    EXPECT_EQ(m_board->m_down_start_ns[static_cast<size_t>(frame)].load(), 0);

    // Nothing is stranded: the stream goes on.
    m_board->m_up_open.store(true);
    int last = 0;
    for (int k = 0; k < 20; ++k) { last = m_host.hop(); }
    EXPECT_TRUE(settle(m_up, m_down, [&] { return m_board->m_down_start_ns[last].load() != 0; }))
        << "the stream did not resume after the resets";
}

// A downstream whose pushes the host skipped pairs the wrong hops; its next push latches
// ANIRA_ERROR_INVALID_STATE. A normal stream and the pattern of a switch that stops the
// downstream, resets it and resumes it latch nothing and pair the right hops.
TEST_F(UpstreamLink, ASkippedDownstreamPushLatchesAnErrorAResetDownstreamDoesNot) {
    int last = 0;
    for (int k = 0; k < 200; ++k) { last = m_host.hop(); }
    ASSERT_TRUE(settle(m_up, m_down, [&] { return m_board->m_down_start_ns[last].load() != 0; }));
    EXPECT_EQ(m_down.m_handler->rt_error(), ANIRA_OK) << "a normal stream latched an error";

    // The switch: the downstream stops, is reset, resumes.
    for (int k = 0; k < 20; ++k) { m_host.hop(false); }
    m_down.m_handler->reset();
    const Board::Counts before = m_board->counts();
    for (int k = 0; k < 100; ++k) { last = m_host.hop(); }
    ASSERT_TRUE(settle(m_up, m_down, [&] { return m_board->m_down_start_ns[last].load() != 0; }));
    const Board::Counts after = m_board->counts();
    EXPECT_EQ(m_down.m_handler->rt_error(), ANIRA_OK) << "a reset downstream latched an error";
    EXPECT_EQ(after.m_other, before.m_other) << "the resumed downstream paired the wrong hops";
    EXPECT_GT(after.m_matched, before.m_matched);

    // Skipped pushes without a reset: the next push of the downstream latches the error.
    for (int k = 0; k < 5; ++k) { m_host.hop(false); }
    for (int k = 0; k < 20; ++k) { last = m_host.hop(); }
    ASSERT_TRUE(settle(m_up, m_down, [&] { return m_board->m_down_start_ns[last].load() != 0; }));
    const Board::Counts slipped = m_board->counts();
    std::printf("[link skip] after 5 skipped pushes: rt_error %d, other %d\n",
                static_cast<int>(m_down.m_handler->rt_error()),
                slipped.m_other - after.m_other);
    EXPECT_EQ(m_down.m_handler->rt_error(), ANIRA_ERROR_INVALID_STATE)
        << "skipped pushes went unnoticed";

    // A reset of either session re-arms the latch and anchors the pairing again.
    m_up.m_handler->reset();
    m_down.m_handler->reset();
    const Board::Counts rearmed = m_board->counts();
    for (int k = 0; k < 50; ++k) { last = m_host.hop(); }
    ASSERT_TRUE(settle(m_up, m_down, [&] { return m_board->m_down_start_ns[last].load() != 0; }));
    EXPECT_EQ(m_down.m_handler->rt_error(), ANIRA_OK);
    EXPECT_EQ(m_board->counts().m_other, rearmed.m_other) << "the pairing was not anchored again";
}

// A reset of the upstream alone after a slip anchors the pairing again (every later task receives
// its own hop), but the error stays latched in the downstream's handler until the downstream's own
// reset or prepare re-arms it: the latch is the downstream handler's (documented in config.h).
TEST_F(UpstreamLink, AnUpstreamResetAloneHealsThePairingButNotTheLatch) {
    int last = 0;
    for (int k = 0; k < 30; ++k) { last = m_host.hop(); }
    for (int k = 0; k < 2; ++k) { m_host.hop(false); }
    for (int k = 0; k < 5; ++k) { last = m_host.hop(); }
    ASSERT_TRUE(settle(m_up, m_down, [&] { return m_board->m_down_start_ns[last].load() != 0; }));
    ASSERT_EQ(m_down.m_handler->rt_error(), ANIRA_ERROR_INVALID_STATE) << "the slip was not seen";
    m_up.m_handler->reset();
    const Board::Counts before = m_board->counts();
    for (int k = 0; k < 50; ++k) { last = m_host.hop(); }
    ASSERT_TRUE(settle(m_up, m_down, [&] { return m_board->m_down_start_ns[last].load() != 0; }));
    const Board::Counts after = m_board->counts();
    std::printf(
        "[link up-reset] after the upstream's reset alone: other %d, matched %d, "
        "downstream rt_error %d\n",
        after.m_other - before.m_other,
        after.m_matched - before.m_matched,
        static_cast<int>(m_down.m_handler->rt_error()));
    EXPECT_EQ(after.m_other, before.m_other) << "the upstream's reset did not anchor the pairing";
    EXPECT_EQ(m_down.m_handler->rt_error(), ANIRA_ERROR_INVALID_STATE)
        << "the downstream's latch was re-armed by the upstream's reset";
    m_down.m_handler->reset();
    EXPECT_EQ(m_down.m_handler->rt_error(), ANIRA_OK) << "the downstream's reset did not re-arm it";
}

// A downstream inference that stalls for longer than the link's latch holds: the tasks behind it
// find their upstream hops' slots overwritten and receive zeros, never another hop's output, and
// the tasks after them their own hops again.
TEST_F(UpstreamLink, AStallLongerThanTheLatchGivesZerosNeverAnotherHop) {
    const size_t pools =
        m_up.session()->m_struct_pool.size() + m_down.session()->m_struct_pool.size();
    size_t slots = 1;
    while (slots < 2 * pools) { slots <<= 1U; }
    // The stall: four times the latch in hops at the pace below (about 1 ms per hop).
    const int stall_ms = static_cast<int>(4 * slots) + 50;
    m_board->m_down_stall_frame.store(50);
    m_board->m_down_stall_ms.store(stall_ms);
    int last = 0;
    for (int k = 0; k < 50 + (stall_ms / 2) + 200; ++k) { last = m_host.hop(true, 1000); }
    ASSERT_TRUE(catch_up()) << "the downstream did not catch up after the stall";
    const Board::Counts c = m_board->counts();
    // The last frames are their own hops again: the downstream output of the final pops.
    const Board::Counts before_tail = c;
    for (int k = 0; k < 30; ++k) { last = m_host.hop(true, 1000); }
    ASSERT_TRUE(catch_up()) << "the downstream did not catch up after the tail";
    const Board::Counts tail = m_board->counts();
    std::printf(
        "[link stall] latch %zu slots, stall %d ms: matched %d, zeros %d, other %d; tail "
        "matched %d of 30 and the catch-up's\n",
        slots,
        stall_ms,
        c.m_matched,
        c.m_zeros,
        c.m_other,
        tail.m_matched - before_tail.m_matched);
    EXPECT_GT(c.m_zeros, 0) << "no task waited past the latch: the test proves nothing";
    EXPECT_EQ(c.m_other, 0) << "frame " << m_board->m_first_other_own.load() << " received "
                            << m_board->m_first_other_bound.load();
    EXPECT_GE(tail.m_matched - before_tail.m_matched, 20) << "the pairing did not recover";
}

// Destroying the upstream while tasks are in flight leaves the downstream running unlinked (its
// bound input at its Static value, zeros), never waiting for an upstream that is gone.
TEST_F(UpstreamLink, DestroyingTheUpstreamFirstLeavesTheDownstreamRunning) {
    m_board->m_up_sleep_us.store(2000);
    for (int k = 0; k < 30; ++k) { m_host.hop(true, 100); }
    m_up.destroy();
    EXPECT_FALSE(m_down.linked()) << "the link outlived its upstream";
    const int delivered = m_host.m_down_delivered;
    int last = 0;
    for (int k = 0; k < 100; ++k) { last = m_host.hop(); }
    EXPECT_TRUE(settle(m_up, m_down, [&] { return m_board->m_down_start_ns[last].load() != 0; }))
        << "the downstream waited for a destroyed upstream";
    EXPECT_GE(m_host.m_down_delivered - delivered, 50)
        << "the downstream's pops delivered too little";
    EXPECT_EQ(m_board->counts().m_other, 0);
}

// Destroying the downstream first leaves the upstream as it was.
TEST_F(UpstreamLink, DestroyingTheDownstreamFirstLeavesTheUpstreamRunning) {
    m_board->m_down_sleep_us.store(2000);
    for (int k = 0; k < 30; ++k) { m_host.hop(true, 100); }
    m_down.destroy();
    const int calls = m_board->m_up_calls.load();
    const int delivered = m_host.m_up_delivered;
    for (int k = 0; k < 100; ++k) { m_host.hop(); }
    EXPECT_GT(m_board->m_up_calls.load(), calls + 50);
    EXPECT_GE(m_host.m_up_delivered - delivered, 50) << "the upstream's pops delivered too little";
}

// Host blocks that are not a whole number of hops (96 samples at a hop of 64, both handlers the
// same blocks, as the link requires) leave half a hop in both send rings after an odd count of
// blocks. A reset of one handler alone clears its own ring only, so from then on the two form
// their hops half a hop apart: the push of the downstream latches the error, and only a reset of
// both brings the pairing back (documented in config.h). With blocks of three whole hops a reset
// of either alone keeps the pairing and latches nothing.
TEST(UpstreamLinkBlocks, HostBlocksThatAreNotWholeHops) {
    for (const int64_t block : {int64_t{96}, int64_t{192}}) {
        for (const bool reset_upstream : {false, true}) {
            SCOPED_TRACE(::testing::Message()
                         << "block " << block << ", reset of the "
                         << (reset_upstream ? "upstream" : "downstream") << " alone");
            auto board = std::make_shared<Board>();
            Session up(board, nullptr, block);
            Session down(board, &up, block);
            ASSERT_TRUE(down.linked());
            int64_t pos = 0;
            std::vector<float> in(static_cast<size_t>(block));
            std::vector<float> out(static_cast<size_t>(block));
            const auto run = [&](int blocks) {
                for (int k = 0; k < blocks; ++k) {
                    // Every sample carries the number of the hop it lies in, counted from the
                    // stream's start: a hop formed half a hop off carries two numbers.
                    for (int64_t i = 0; i < block; ++i) {
                        in[static_cast<size_t>(i)] = static_cast<float>(((pos + i) / k_hop) + 1);
                    }
                    pos += block;
                    const float* plane = in.data();
                    const std::array<int64_t, 2> shape{1, block};
                    const auto t = anira::Tensor::from_host_planar<const float>(
                        std::span<const float* const>(&plane, 1),
                        shape);
                    const auto o = anira::Tensor::from_host(out.data(), ANIRA_DTYPE_F32, shape);
                    size_t got = 0;
                    EXPECT_EQ(up.m_handler->push_data(t, 0), ANIRA_OK);
                    EXPECT_EQ(down.m_handler->push_data(t, 0), ANIRA_OK);
                    static_cast<void>(up.m_handler->pop_data(o, 0, &got));
                    static_cast<void>(down.m_handler->pop_data(o, 0, &got));
                    std::this_thread::sleep_for(std::chrono::microseconds(800));
                }
            };
            run(101);  // odd: 96-sample blocks leave half a hop in both send rings
            EXPECT_EQ(down.m_handler->rt_error(), ANIRA_OK) << "a normal stream latched";
            (reset_upstream ? up : down).m_handler->reset();
            run(100);
            const anira_status after_one = down.m_handler->rt_error();
            up.m_handler->reset();
            down.m_handler->reset();
            const Board::Counts before_both = board->counts();
            run(100);
            const auto deadline = std::chrono::steady_clock::now() + k_settle;
            while (board->m_down_calls.load() < board->m_up_calls.load() &&
                   std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            const Board::Counts after_both = board->counts();
            std::printf(
                "[link blocks] block %lld, %s reset alone: rt_error %d; after a reset of "
                "both: rt_error %d, matched %d, zeros %d, other %d\n",
                static_cast<long long>(block),
                reset_upstream ? "upstream" : "downstream",
                static_cast<int>(after_one),
                static_cast<int>(down.m_handler->rt_error()),
                after_both.m_matched - before_both.m_matched,
                after_both.m_zeros - before_both.m_zeros,
                after_both.m_other - before_both.m_other);
            if (block % k_hop != 0) {
                EXPECT_EQ(after_one, ANIRA_ERROR_INVALID_STATE)
                    << "a one-sided reset shifted the pairing unnoticed";
            } else {
                EXPECT_EQ(after_one, ANIRA_OK) << "a one-sided reset at whole hops latched";
            }
            EXPECT_EQ(down.m_handler->rt_error(), ANIRA_OK) << "a reset of both did not re-pair";
            EXPECT_EQ(after_both.m_other, before_both.m_other);
            EXPECT_GE(after_both.m_matched - before_both.m_matched,
                      static_cast<int>(100 * block / k_hop) * 9 / 10)
                << "after a reset of both, too few tasks received their own hop";
            down.destroy();
            up.destroy();
        }
    }
}

// The latch alone, on one thread: a slot in the middle of its rewrite (half its words written, the
// final stamp not yet) reads as zeros for the hop it held and for the hop being written; once the
// rewrite is done it reads as the new hop, the old one as zeros. Pins the order of the sequence
// lock's writer (the stamp invalid before the words, the final stamp after them). The byte count
// is not a whole number of 64-bit words, so the last, partial word is checked too.
TEST(UpstreamLinkLatch, AHalfRewrittenSlotReadsAsZeros) {
    constexpr size_t k_values = 515;  // 2060 bytes: 257 whole words and a half
    const std::atomic<uint64_t> up_hops{0};
    const std::atomic<uint64_t> down_hops{0};
    anira::UpstreamLink link({}, {}, up_hops, down_hops, 0, 0, k_values * sizeof(uint32_t), 1);
    std::vector<uint32_t> data(k_values);
    std::vector<uint32_t> into(k_values);
    const auto as_bytes = [](const std::vector<uint32_t>& v) {
        return reinterpret_cast<const std::byte*>(v.data());
    };
    // What a copy holds: the uniform value, or ~0 for a mix of values.
    const auto read = [&](uint64_t hop) {
        std::fill(into.begin(), into.end(), 0xDEADBEEFU);
        link.deliver(hop, std::as_writable_bytes(std::span<uint32_t>(into)));
        for (const uint32_t v : into) {
            if (v != into[0]) { return ~uint32_t{0}; }
        }
        return into[0];
    };

    std::fill(data.begin(), data.end(), 1U);
    link.record(1, as_bytes(data));
    EXPECT_EQ(read(1), 1U) << "a recorded hop does not read as itself";

    // Hop 2 rewrites the one slot; halfway through, neither hop reads as data.
    std::fill(data.begin(), data.end(), 2U);
    uint32_t mid_old = 0xFFU;
    uint32_t mid_new = 0xFFU;
    link.record(2, as_bytes(data), [&] {
        mid_old = read(1);
        mid_new = read(2);
    });
    EXPECT_EQ(mid_old, 0U) << "hop 1 read as data from a slot half rewritten (~0: torn)";
    EXPECT_EQ(mid_new, 0U) << "hop 2 read as data before its rewrite ended (~0: torn)";
    EXPECT_EQ(read(2), 2U) << "the rewritten hop does not read as itself";
    EXPECT_EQ(read(1), 0U) << "a reused slot read as the hop it held before";

    // A void hop reads as zeros.
    link.record(3, nullptr);
    EXPECT_EQ(read(3), 0U);
}

// The latch under a writer and a reader on one slot: the writer rewrites it without pause, the
// reader makes a fixed number of copies, asking in turn for the hop last finished and for the hop
// being written. Every copy must be its hop's own pattern or zeros, never torn and never another
// hop's; how often the reader wins does not matter. Under ThreadSanitizer the copy's words are
// atomics it sees, so a broken sequence lock that reads or writes them plainly is reported.
TEST(UpstreamLinkLatch, ConcurrentCopiesAreTheirHopOrZeros) {
    constexpr size_t k_values = 1027;  // 4108 bytes: not a whole number of words
    constexpr int k_copies = 20000;
    const std::atomic<uint64_t> up_hops{0};
    const std::atomic<uint64_t> down_hops{0};
    anira::UpstreamLink link({}, {}, up_hops, down_hops, 0, 0, k_values * sizeof(uint32_t), 1);
    std::atomic<uint64_t> writing{0};
    std::atomic<uint64_t> finished{0};
    std::atomic<bool> stop{false};
    std::thread writer([&] {
        std::vector<uint32_t> data(k_values);
        for (uint64_t hop = 1; !stop.load(std::memory_order_relaxed); ++hop) {
            std::fill(data.begin(), data.end(), static_cast<uint32_t>(hop));
            writing.store(hop, std::memory_order_release);
            link.record(hop, reinterpret_cast<const std::byte*>(data.data()));
            finished.store(hop, std::memory_order_release);
            // A pause between rewrites gives the reader finished slots to copy too; how many it
            // gets is not asserted.
            for (int spin = 0; spin < 2000 && !stop.load(std::memory_order_relaxed); ++spin) {
                std::atomic_signal_fence(std::memory_order_seq_cst);
            }
        }
    });
    std::vector<uint32_t> into(k_values);
    int own = 0;
    int zeros = 0;
    int bad = 0;
    uint64_t first_bad_hop = 0;
    uint32_t first_bad_value = 0;
    for (int k = 0; k < k_copies; ++k) {
        const uint64_t hop = (k % 2 == 0 ? finished : writing).load(std::memory_order_acquire);
        if (hop == 0) {
            --k;
            continue;
        }
        link.deliver(hop, std::as_writable_bytes(std::span<uint32_t>(into)));
        bool uniform = true;
        for (const uint32_t v : into) { uniform = uniform && v == into[0]; }
        if (uniform && into[0] == static_cast<uint32_t>(hop)) {
            ++own;
        } else if (uniform && into[0] == 0) {
            ++zeros;
        } else if (bad++ == 0) {
            first_bad_hop = hop;
            first_bad_value = into[0];
        }
    }
    stop.store(true);
    writer.join();
    std::printf("[link latch] %d copies: own %d, zeros %d, torn or another hop's %d\n",
                k_copies,
                own,
                zeros,
                bad);
    EXPECT_EQ(bad, 0) << "hop " << first_bad_hop << " read as " << first_bad_value;
}
