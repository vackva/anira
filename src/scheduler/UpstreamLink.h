#ifndef ANIRA_UPSTREAMLINK_H
#define ANIRA_UPSTREAMLINK_H

#include <anira/abi/export.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <vector>

namespace anira {

class SessionElement;

/**
 * @brief The link of a downstream session to its upstream session
 * (anira_contract_hard_set_upstream)
 *
 * Both sessions are session-exclusive and driven by one thread. Each counts the hops it consumes
 * (SessionElement::m_hops: every task it forms and every hop it drops, on the driver thread), and
 * a downstream task pairs with the upstream hop m_offset ahead of its own (pair()). The
 * downstream's dispatch gate lets the task go only once that upstream hop has ended (ended()), and
 * the thread that lets it go copies the upstream task's bound output into the task's bound input
 * first (deliver()).
 *
 * Where the upstream's result lives at that moment: not in its struct. A struct is the upstream
 * worker's until its done signal and the driver thread's from then on, which collects it, frees it
 * and claims it again for a later hop, so no other thread may read it after the signal. The worker
 * that ran the task therefore copies the bound output here, into the hop's slot of a small latch,
 * before the signal (record()). Every way an upstream task ends without an inference records the
 * hop as void (SessionElement::complete_with_zeros, the stale skip, a dropped hop), and a reset of
 * the upstream raises m_floor to its hop count: every hop at or below it has ended, whatever became
 * of its task. A hop that never ends cannot exist, so no downstream task waits forever.
 *
 * One slot per hop, m_mask + 1 of them, a power of two at least twice both sessions' struct pools:
 * an upstream hop is recorded at most one pool ahead of the oldest downstream task that pairs with
 * it (a downstream task holds its struct until it is collected), so a slot is not reused while a
 * task may still read it. A slot that was reused all the same reads as ended and void (zeros), and
 * a slot rewritten while it is copied (a sequence lock: stamp, data, stamp) reads as void too.
 *
 * Built and destroyed by Core::link_sessions and Core::unlink_session on a control thread; the two
 * sessions publish it through their atomic pointers (SessionElement::m_upstream_link and
 * m_downstream_links) and readers enter through SessionElement::LinkReader, so the unlink can wait
 * until no thread holds it. Neither session keeps the other alive: the weak pointers below are
 * locked only by a thread inside a reader section, while the unlinking handler still holds its
 * session.
 */
struct UpstreamLink {
    UpstreamLink(std::weak_ptr<SessionElement> upstream,
                 std::weak_ptr<SessionElement> downstream,
                 const std::atomic<uint64_t>& upstream_hops,
                 const std::atomic<uint64_t>& downstream_hops,
                 size_t output_slot,
                 size_t input_slot,
                 size_t bytes,
                 size_t min_slots)
        : m_upstream(std::move(upstream))
        , m_downstream(std::move(downstream))
        , m_upstream_hops(upstream_hops)
        , m_downstream_hops(downstream_hops)
        , m_output_slot(output_slot)
        , m_input_slot(input_slot)
        , m_bytes(bytes)
        , m_mask(slots_for(min_slots) - 1)
        , m_results((m_mask + 1) * bytes)
        , m_stamps(std::make_unique<std::atomic<uint64_t>[]>(m_mask + 1)) {
        anchor();
    }
    UpstreamLink(const UpstreamLink&) = delete;
    UpstreamLink& operator=(const UpstreamLink&) = delete;
    UpstreamLink(UpstreamLink&&) = delete;
    UpstreamLink& operator=(UpstreamLink&&) = delete;
    ~UpstreamLink() = default;

    /// The next hop of the downstream pairs with the next hop of the upstream: at the link, and
    /// at a reset of either session (both on the driver thread, like the counters it reads).
    void anchor() noexcept ANIRA_NONBLOCKING {
        m_offset.store(static_cast<int64_t>(m_upstream_hops.load(std::memory_order_relaxed)) -
                           static_cast<int64_t>(m_downstream_hops.load(std::memory_order_relaxed)),
                       std::memory_order_relaxed);
    }

    /// The upstream hop a downstream task of hop `hop` waits for (driver thread, at the task's
    /// pre_process): 0, nothing to wait for and zeros to deliver, when the upstream has not
    /// consumed that hop yet (the host pushed the downstream first) or it lies before the link.
    uint64_t pair(uint64_t hop) const noexcept ANIRA_NONBLOCKING {
        const int64_t paired = static_cast<int64_t>(hop) + m_offset.load(std::memory_order_relaxed);
        if (paired <= 0 ||
            static_cast<uint64_t>(paired) > m_upstream_hops.load(std::memory_order_relaxed)) {
            return 0;
        }
        return static_cast<uint64_t>(paired);
    }

    /// An upstream hop ended: its result (`data`, m_bytes of it) or, with nullptr, none (void).
    /// The thread that ended the task, before the task's done signal. Sequentially consistent on
    /// the final stamp: it pairs with the downstream gate's re-check (SessionElement::
    /// try_acquire_next_dispatch), so either that re-check sees the hop ended or this thread's
    /// following dispatch attempt finds the gate free.
    void record(uint64_t hop, const std::byte* data) noexcept ANIRA_NONBLOCKING {
        if (hop == 0) { return; }
        std::atomic<uint64_t>& stamp = m_stamps[hop & m_mask];
        stamp.store(0, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
        if (data != nullptr) { std::memcpy(slot(hop), data, m_bytes); }
        stamp.store((hop << 1U) | (data == nullptr ? k_void : 0U), std::memory_order_seq_cst);
    }

    /// Every hop up to the upstream's count has ended (a reset of the upstream: its tasks in
    /// flight are stale and their results discarded).
    void raise_floor() noexcept ANIRA_NONBLOCKING {
        m_floor.store(m_upstream_hops.load(std::memory_order_relaxed), std::memory_order_seq_cst);
    }

    /// Whether the upstream hop has ended (0: nothing to wait for).
    bool ended(uint64_t hop) const noexcept ANIRA_NONBLOCKING {
        if (hop == 0 || hop <= m_floor.load(std::memory_order_seq_cst)) { return true; }
        return (m_stamps[hop & m_mask].load(std::memory_order_seq_cst) >> 1U) >= hop;
    }

    /// The upstream hop's result into a downstream task's bound input (`into`, m_bytes): the
    /// recorded output, or zeros for a void hop, one without a result, or a slot reused or being
    /// rewritten. Only once ended(hop) holds; the thread that lets the task go, before its enqueue.
    void deliver(uint64_t hop, std::span<std::byte> into) const noexcept ANIRA_NONBLOCKING {
        if (into.size() != m_bytes) { return; }
        const uint64_t expected = hop << 1U;
        if (hop != 0) {
            const std::atomic<uint64_t>& stamp = m_stamps[hop & m_mask];
            if (stamp.load(std::memory_order_acquire) == expected) {
                std::memcpy(into.data(), slot(hop), m_bytes);
                std::atomic_thread_fence(std::memory_order_acquire);
                if (stamp.load(std::memory_order_relaxed) == expected) { return; }
            }
        }
        std::memset(into.data(), 0, m_bytes);
    }

    const std::weak_ptr<SessionElement> m_upstream;
    const std::weak_ptr<SessionElement> m_downstream;
    const std::atomic<uint64_t>& m_upstream_hops;    ///< SessionElement::m_hops of the upstream
    const std::atomic<uint64_t>& m_downstream_hops;  ///< ... and of the downstream
    const size_t m_output_slot;                      ///< The upstream's bound output slot
    const size_t m_input_slot;                       ///< The downstream's bound input slot
    const size_t m_bytes;                            ///< One task's bytes of either

private:
    static constexpr uint64_t k_void = 1;
    static size_t slots_for(size_t min_slots) noexcept {
        size_t slots = 1;
        while (slots < min_slots) { slots <<= 1U; }
        return slots;
    }
    std::byte* slot(uint64_t hop) noexcept { return m_results.data() + (hop & m_mask) * m_bytes; }
    const std::byte* slot(uint64_t hop) const noexcept {
        return m_results.data() + (hop & m_mask) * m_bytes;
    }

    const uint64_t m_mask;
    std::vector<std::byte> m_results;
    /// Per slot: (hop << 1) | void, 0 while it is written or before its first hop.
    std::unique_ptr<std::atomic<uint64_t>[]> m_stamps;
    std::atomic<uint64_t> m_floor{0};
    std::atomic<int64_t> m_offset{0};
};

}  // namespace anira

#endif  // ANIRA_UPSTREAMLINK_H
