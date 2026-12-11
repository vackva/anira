#ifndef ANIRA_UPSTREAMLINK_H
#define ANIRA_UPSTREAMLINK_H

#include <anira/abi/export.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>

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
 * One slot per hop, m_mask + 1 of them, a power of two at least twice both sessions' struct pools.
 * The copy into a downstream task happens when the task is dispatched, not when its upstream hop
 * ends, so the latch holds a hop's result only until the upstream has recorded m_mask + 1 later
 * hops. In a stream on time that is never a concern: a downstream task waits behind at most its
 * own pool's tasks. A downstream inference that stalls for longer than that many hops (a machine
 * that stops for half a second at a 10 ms hop) lets the upstream overwrite the slots of the tasks
 * waiting behind it, and those tasks receive zeros, never another hop's result: a reused slot
 * carries a later hop's stamp, which reads as ended and void, and a slot rewritten while it is
 * copied (a sequence lock: stamp, data, stamp) reads as void too. The pairing itself is not
 * touched, so every later task receives its own hop again.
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
        , m_words((bytes + sizeof(uint64_t) - 1) / sizeof(uint64_t))
        , m_results(std::make_unique<std::atomic<uint64_t>[]>((m_mask + 1) * m_words))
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

    /// How many hops the upstream has consumed beyond the ones the downstream's hops pair with
    /// (driver thread, like the counters it reads). 0 after every push of the downstream in a
    /// stream the host drives as the link requires (both sessions the same blocks, the upstream
    /// first); above 0 when the downstream missed pushes the upstream got, below 0 when the
    /// downstream was pushed first or alone. Either way its tasks pair with the wrong upstream
    /// hops until a reset of either session anchors the link again.
    int64_t lag() const noexcept ANIRA_NONBLOCKING {
        return static_cast<int64_t>(m_upstream_hops.load(std::memory_order_relaxed)) -
               static_cast<int64_t>(m_downstream_hops.load(std::memory_order_relaxed)) -
               m_offset.load(std::memory_order_relaxed);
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
        record(hop, data, [] {});
    }
    /// record() with `halfway()` called when half of the slot's words are written, before the
    /// rest and before the final stamp: the seam through which test_UpstreamLink.cpp looks at a
    /// slot in the middle of its rewrite on one thread.
    template <class Halfway>
    void record(uint64_t hop, const std::byte* data, Halfway&& halfway) noexcept {
        if (hop == 0) { return; }
        std::atomic<uint64_t>& stamp = m_stamps[hop & m_mask];
        // The sequence lock's writer: the stamp invalid, then the words, then the final stamp.
        // The release fence keeps every word store after the invalid stamp for a reader that
        // sees the word (UpstreamLink::deliver's acquire fence).
        stamp.store(0, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
        if (data != nullptr) {
            const size_t half = m_words / 2;
            store_words(hop, data, 0, half);
            halfway();
            store_words(hop, data, half, m_words);
        }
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
            // The sequence lock's reader: the stamp, the words, the stamp again; a copy kept only
            // when both stamps are the hop's own, so a copy that overlapped a rewrite is never
            // used. The words are relaxed atomics, so the overlap is no data race.
            const std::atomic<uint64_t>& stamp = m_stamps[hop & m_mask];
            if (stamp.load(std::memory_order_acquire) == expected) {
                load_words(hop, into);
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
    // The slots' storage: m_words relaxed atomic 64-bit words per slot, the last one padded with
    // zeros when m_bytes is not a whole number of words. Atomic words make the copy that
    // overlaps a rewrite well defined (and visible to ThreadSanitizer), where a plain memcpy would
    // be a data race whose result the stamps then discard. Cost, measured on an M3 Max: on one
    // thread with a warm cache about 15 ns more per 1936-byte frame and 30 ns per 3872 bytes than
    // a memcpy; across cores, as the latch runs (written on one inference thread, read on
    // another or the audio thread), no measurable difference: both about 200 to 300 ns, the
    // cache lines' transfer dominates.
    using Word = std::atomic<uint64_t>;
    static_assert(Word::is_always_lock_free, "the latch's words must be lock-free atomics");
    static_assert(alignof(Word) >= alignof(uint64_t) && sizeof(Word) == sizeof(uint64_t),
                  "a latch word is one 64-bit word");

    Word* slot(uint64_t hop) const noexcept { return m_results.get() + (hop & m_mask) * m_words; }
    void store_words(uint64_t hop, const std::byte* data, size_t from, size_t to) noexcept {
        Word* words = slot(hop);
        for (size_t i = from; i < to; ++i) {
            const size_t offset = i * sizeof(uint64_t);
            const size_t count = std::min(sizeof(uint64_t), m_bytes - offset);
            uint64_t word = 0;
            std::memcpy(&word, data + offset, count);  // the caller's bytes, unshared
            words[i].store(word, std::memory_order_relaxed);
        }
    }
    void load_words(uint64_t hop, std::span<std::byte> into) const noexcept {
        const Word* words = slot(hop);
        for (size_t i = 0; i < m_words; ++i) {
            const size_t offset = i * sizeof(uint64_t);
            const size_t count = std::min(sizeof(uint64_t), m_bytes - offset);
            const uint64_t word = words[i].load(std::memory_order_relaxed);
            std::memcpy(into.data() + offset, &word, count);  // into the caller's bytes, unshared
        }
    }

    const uint64_t m_mask;
    const size_t m_words;  ///< words per slot: m_bytes rounded up to whole 64-bit words
    std::unique_ptr<Word[]> m_results;
    /// Per slot: (hop << 1) | void, 0 while it is written or before its first hop.
    std::unique_ptr<std::atomic<uint64_t>[]> m_stamps;
    std::atomic<uint64_t> m_floor{0};
    std::atomic<int64_t> m_offset{0};
};

}  // namespace anira

#endif  // ANIRA_UPSTREAMLINK_H
