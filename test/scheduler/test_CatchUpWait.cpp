#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/handler.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>

#include <anira/anira.hpp>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <ostream>
#include <thread>
#include <vector>

#include "../abi/float_face.h"
#include "../abi/handler_support.h"
#include "gtest/gtest.h"
#include "scheduler/SessionElement.h"
#include "utils/RingBuffer.h"

// The catch-up of a waiting form, made deterministic: a host that has fallen behind (its
// non-waiting calls missed while the inferences were held) has late output owed to the receive
// ring, more than the ring can take, and the block its next call needs is still being inferred.
// The wait of a _wait twin then ends at once, at the full ring, and the catch-up discards the
// late samples; a waiting form must then wait for the block it needs, up to its own deadline,
// where a non-waiting form only collects what has arrived and misses. The engine holds its
// inferences behind a counter, so the state before the waiting call is built call by call and
// asserted; the held inferences run only once the waiting calls begin, each in a fixed 10 ms.

namespace {

constexpr int64_t k_hop = 512;
constexpr uint32_t k_block = 512;
constexpr double k_timeout_ms = 2000.0;  // the waiting calls' deadline
constexpr auto k_well_before = std::chrono::milliseconds(1000);
constexpr int k_slow_us = 10000;  // the inference time while the host catches up

// A pass-through that runs the inferences it was allowed and holds the others: while the gate
// is closed, an inference runs only if fewer than m_allowed entered before it; an open gate
// runs every one (and DestroyFirst opens it). Each one takes m_delay_us first.
class CountedGate : public anira_test::GateEngine {
public:
    anira_status process(const anira_engine_ctx& ctx) noexcept override {
        const int ticket = m_tickets.fetch_add(1);
        while (!m_open.load() && ticket >= m_allowed.load()) {
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        if (const int delay_us = m_delay_us.load(); delay_us > 0) {
            std::this_thread::sleep_for(std::chrono::microseconds(delay_us));
        }
        const anira_status status = run(ctx);
        m_calls.fetch_add(1);
        return status;
    }

    /// Waits until `count` inferences completed, at most 10 s; false at the bound.
    bool wait_for_calls(int count) const {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (m_calls.load() < count) {
            if (std::chrono::steady_clock::now() > deadline) { return false; }
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        return true;
    }

    std::atomic<int> m_tickets{0};
    std::atomic<int> m_allowed{0};
    std::atomic<int> m_delay_us{0};
};

enum class Form {
    Pop,     ///< anira_handler_push_data, then anira_handler_pop_data(_wait)
    Process  ///< anira_handler_process(_wait)
};

struct WaitCase {
    Form m_form;
    double m_wait_ratio;  ///< 0: the done flag is polled; above 0: the semaphore
    double m_budget_ms;   ///< what leaves a latency of at least one hop beside the ratio
};

std::ostream& operator<<(std::ostream& stream, const WaitCase& c) {
    return stream << (c.m_form == Form::Pop ? "pop" : "process")
                  << ", wait_ratio = " << c.m_wait_ratio << ", budget = " << c.m_budget_ms << " ms";
}

struct Block {
    anira_status m_status = ANIRA_OK;
    size_t m_delivered = 0;
    std::chrono::steady_clock::duration m_elapsed{};
    int64_t m_first = 0;  ///< the stream position of its first sample
    std::vector<float> m_out;
};

// One host block through the form, its input the stream positions of its samples. A
// negative timeout is the non-waiting form.
class Host {
public:
    Host(anira_handler* handler, Form form) : m_handler(handler), m_form(form) {}

    Block call(double timeout_ms) {
        std::vector<float> in(k_block);
        for (uint32_t i = 0; i < k_block; ++i) { in[i] = static_cast<float>(m_pushed + i); }
        Block block{.m_first = m_pushed, .m_out = std::vector<float>(k_block, -1.0F)};
        const std::array<float*, 1> in_channels{in.data()};
        const std::array<float*, 1> out_channels{block.m_out.data()};
        const anira_tensor input = anira_test::planar_f32(in_channels.data(), 1, k_block);
        const anira_tensor output = anira_test::planar_f32(out_channels.data(), 1, k_block);
        const bool wait = timeout_ms >= 0.0;
        const auto start = std::chrono::steady_clock::now();
        if (m_form == Form::Process) {
            block.m_status =
                wait ? anira_handler_process_wait(m_handler,
                                                  &input,
                                                  0,
                                                  &output,
                                                  0,
                                                  &block.m_delivered,
                                                  timeout_ms)
                     : anira_handler_process(m_handler, &input, 0, &output, 0, &block.m_delivered);
        } else {
            EXPECT_EQ(anira_handler_push_data(m_handler, &input, 0), ANIRA_OK);
            block.m_status =
                wait ? anira_handler_pop_data_wait(m_handler,
                                                   &output,
                                                   0,
                                                   &block.m_delivered,
                                                   timeout_ms)
                     : anira_handler_pop_data(m_handler, &output, 0, &block.m_delivered);
        }
        block.m_elapsed = std::chrono::steady_clock::now() - start;
        m_pushed += k_block;
        return block;
    }

private:
    anira_handler* m_handler;
    Form m_form;
    int64_t m_pushed = 0;
};

// A delivered block of the pass-through: every sample is the input at the reported latency,
// or zeros where its hop was dropped (ANIRA_MISS_ZEROS) or lies in the latency's priming.
void expect_the_stream(const Block& block, int64_t latency, const char* what) {
    ASSERT_EQ(block.m_status, ANIRA_OK) << what;
    ASSERT_EQ(block.m_delivered, k_block) << what;
    for (uint32_t i = 0; i < k_block; ++i) {
        const auto input = static_cast<float>(block.m_first + i - latency);
        const float sample = block.m_out[i];
        ASSERT_TRUE(sample == input || sample == 0.0F)
            << what << ", sample " << i << ": " << sample << ", neither the input " << input
            << " at the latency nor a fill";
    }
}

// Hops of fill the receive ring owes behind the chunks not yet collected, and before them.
size_t owed_fills(const anira::SessionElement& session) {
    size_t fills = session.m_pending_fills;
    for (const auto& chunk : session.m_struct_pool) {
        if (!chunk->m_free.load()) { fills += chunk->m_fills_after; }
    }
    return fills;
}

struct Behind {
    int64_t m_latency = 0;
    size_t m_missed = 0;  ///< the non-waiting calls that missed
};

// Puts the host behind, every step under the counter: a spike that holds every inference
// while the non-waiting calls miss and drop hops, then all but the last of the held chunks
// complete and a non-waiting call collects them, then `newer` calls submit chunks that stay
// held behind the last one. Returns with every inference held; the block the next call needs
// is then one of the held newer chunks, behind more late output than the ring can take.
Behind fall_behind(anira_handler* handler, Host& host, CountedGate& engine) {
    Behind behind;
    behind.m_latency = static_cast<int64_t>(anira_handler_get_latency(handler, 0));
    const std::shared_ptr<anira::SessionElement> session = anira_test::session_of(handler);
    if (session == nullptr) { return behind; }
    const auto pool = static_cast<int>(session->m_struct_pool.size());
    // Enough newer chunks that the block after them cannot be delivered from what precedes them.
    const int newer = static_cast<int>(behind.m_latency / k_hop);
    EXPECT_LE(newer + 3, pool) << "the pool has no slot for the newer chunks";
    // On time first: every inference runs and every block is collected before the next call.
    for (int k = 0; k < 8; ++k) {
        expect_the_stream(host.call(k_timeout_ms), behind.m_latency, "a block on time");
    }

    // The spike: the slots fill and every further hop is dropped (zeros owed behind the
    // youngest chunk), more hops than the ring holds beside the pool's chunks.
    const int ran = engine.m_calls.load();
    engine.m_allowed.store(ran);
    engine.m_open.store(false);
    const int spike = (2 * pool) + newer + 4;
    for (int k = 0; k < spike; ++k) {
        behind.m_missed += host.call(-1.0).m_status == ANIRA_MISSED ? 1 : 0;
    }
    EXPECT_EQ(anira_handler_rt_error(handler), ANIRA_ERROR_CAPACITY) << "no hop was dropped";
    // All but the last held chunk complete; a non-waiting call collects them and stops at the
    // last one (a process form submits first and finds every slot taken: its hop is dropped).
    engine.m_allowed.store(ran + pool - 1);
    EXPECT_TRUE(engine.wait_for_calls(ran + pool - 1)) << "the released chunks did not run";
    behind.m_missed += host.call(-1.0).m_status == ANIRA_MISSED ? 1 : 0;
    // The newer chunks, held behind the last one.
    for (int k = 0; k < newer; ++k) {
        behind.m_missed += host.call(-1.0).m_status == ANIRA_MISSED ? 1 : 0;
    }

    // The precondition, so that the test cannot pass vacuously: the host is behind (its calls
    // missed), the late output owed ahead of the newer chunks (the last held chunk and the
    // fills behind it) exceeds the room of the ring, and the next block needs the newer chunks.
    EXPECT_GE(behind.m_missed, static_cast<size_t>(spike) - 2) << "the host is not behind";
    const anira::RingBuffer& ring = session->receive_ring(0);
    const size_t room = ring.capacity() - ring.available(0);
    EXPECT_GT((owed_fills(*session) + 1) * static_cast<size_t>(k_hop), room)
        << "the late output fits into the ring: a wait would not stop at a full ring";
    EXPECT_EQ(engine.m_calls.load(), ran + pool - 1) << "a held chunk ran";
    EXPECT_LT(behind.m_latency - (newer * k_hop), static_cast<int64_t>(k_block))
        << "the next block can be delivered without the held chunks";
    return behind;
}

/// A mono pass-through of one hop per inference, declared stateful: one inference at a time,
/// in stream order.
anira::ModelConfig stateful_model() {
    anira::ModelConfig model = anira_test::custom_model(2);
    model.input(anira_test::stream_tensor("in", 1, k_hop, k_hop));
    model.output(anira_test::stream_tensor("out", 1, k_hop, k_hop));
    model.state(ANIRA_MODEL_STATEFUL);
    return model;
}

class CatchUpWait : public ::testing::TestWithParam<WaitCase> {
protected:
    void SetUp() override {
        ASSERT_EQ(m_handler.prepare(anira_test::explicit_contract(k_block,
                                                                  anira_test::k_rate,
                                                                  ANIRA_MISS_ZEROS,
                                                                  GetParam().m_wait_ratio,
                                                                  GetParam().m_budget_ms)),
                  ANIRA_OK)
            << m_handler.m_err.message;
    }

    CountedGate m_engine;
    anira_test::Context m_context{2};
    anira_test::Handler m_handler{m_context, stateful_model(), {}, {}, m_engine.engine()};
    anira_test::DestroyFirst m_guard{m_handler, &m_engine};
    Host m_host{m_handler.m_handler, GetParam().m_form};
};

}  // namespace

// The waiting forms wait for their block after the catch-up: the first waiting call after the
// host fell behind delivers, well before its deadline, while the engine catches up, and so does
// every call after it.
TEST_P(CatchUpWait, AWaitingCallDeliversWhileTheLateOutputIsDiscarded) {
    const Behind behind = fall_behind(m_handler.m_handler, m_host, m_engine);
    if (HasFailure()) { return; }

    m_engine.m_delay_us.store(k_slow_us);
    m_engine.m_open.store(true);
    for (int k = 0; k < 8; ++k) {
        const Block block = m_host.call(k_timeout_ms);
        const auto elapsed_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(block.m_elapsed).count();
        SCOPED_TRACE(::testing::Message() << "waiting call " << k << ", returned after "
                                          << elapsed_ms << " ms of its " << k_timeout_ms << " ms");
        expect_the_stream(block, behind.m_latency, "a waiting call after the catch-up");
        EXPECT_LT(block.m_elapsed, k_well_before) << "the call waited out its deadline";
    }
}

// The non-waiting forms are unchanged: in the same situation the call returns without
// waiting, and as the block it needs is still held, it misses.
TEST_P(CatchUpWait, ANonWaitingCallMissesWhereAWaitingOneWaits) {
    static_cast<void>(fall_behind(m_handler.m_handler, m_host, m_engine));
    if (HasFailure()) { return; }

    // The last held chunk completes, the newer ones stay held.
    m_engine.m_allowed.fetch_add(1);
    const Block block = m_host.call(-1.0);
    EXPECT_EQ(block.m_status, ANIRA_MISSED) << "the block it needs is held";
    EXPECT_EQ(block.m_delivered, 0U);
    EXPECT_LT(block.m_elapsed, k_well_before);
}

// The flag path and the semaphore path of the wait; under a wait ratio the budget is 20 ms, as
// 5 ms beside a ratio of 1 leaves a latency of 0.
INSTANTIATE_TEST_SUITE_P(Forms,
                         CatchUpWait,
                         ::testing::Values(WaitCase{Form::Pop, 0.0, 5.0},
                                           WaitCase{Form::Pop, 1.0, 20.0},
                                           WaitCase{Form::Process, 0.0, 5.0},
                                           WaitCase{Form::Process, 1.0, 20.0}));
