#pragma once

#include <quoridor/rules/bitboard.hpp>
#include <quoridor/search/search.hpp>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>

namespace quoridor::detail
{

using hash_type = std::uint64_t;

constexpr std::size_t BYTES_PER_MB = std::size_t{1024} * 1024;

enum class Bound : std::uint8_t
{
    EXACT,
    LOWER,
    UPPER,
}; /* end enum class Bound */

struct TableEntry
{
    hash_type key = 0;
    Action action{};
    std::uint32_t generation = 0;
    std::int16_t score = 0;
    std::int8_t depth = 0;
    Bound bound = Bound::EXACT;
}; /* end struct TableEntry */

constexpr hash_type SQUARE_FIELD = 0x7f;
constexpr int KIND_SHIFT = 7;
constexpr int DEPTH_SHIFT = 9;
constexpr int SCORE_SHIFT = 16;
constexpr int BOUND_SHIFT = 32;
constexpr int GENERATION_SHIFT = 34;
constexpr auto GENERATION_LIMIT = std::uint32_t{1} << (64 - GENERATION_SHIFT);
constexpr auto TABLE_DEPTH_LIMIT = 0x7f;
static_assert(MAX_SQUARES <= SQUARE_FIELD);

struct TableRecord
{
    alignas(std::atomic_ref<hash_type>::required_alignment) hash_type data = 0;
    alignas(std::atomic_ref<hash_type>::required_alignment) hash_type signature = 0;

    TableEntry load(bool shared) const noexcept;
    void write(const TableEntry & entry, bool shared) noexcept;
}; /* end struct TableRecord */

TableEntry TableRecord::load(bool shared) const noexcept
{
    const auto packed = shared ? std::atomic_ref<const hash_type>(data).load(std::memory_order_relaxed) : data;
    const auto check = shared ? std::atomic_ref<const hash_type>(signature).load(std::memory_order_relaxed) : signature;
    const auto square = packed & SQUARE_FIELD;
    return {
        .key = packed ^ check,
        .action = {
            .kind = static_cast<ActionKind>((packed >> KIND_SHIFT) & 3),
            .square = square == SQUARE_FIELD ? PASS_SQUARE : static_cast<int>(square),
        },
        .generation = static_cast<std::uint32_t>(packed >> GENERATION_SHIFT),
        .score = static_cast<std::int16_t>((packed >> SCORE_SHIFT) & 0xffff),
        .depth = static_cast<std::int8_t>((packed >> DEPTH_SHIFT) & TABLE_DEPTH_LIMIT),
        .bound = static_cast<Bound>((packed >> BOUND_SHIFT) & 3),
    };
}

void TableRecord::write(const TableEntry & entry, bool shared) noexcept
{
    const auto square = entry.action.square == PASS_SQUARE ? SQUARE_FIELD : static_cast<hash_type>(entry.action.square);
    const auto packed = square |
                        (static_cast<hash_type>(entry.action.kind) << KIND_SHIFT) |
                        (static_cast<hash_type>(entry.depth) << DEPTH_SHIFT) |
                        (static_cast<hash_type>(static_cast<std::uint16_t>(entry.score)) << SCORE_SHIFT) |
                        (static_cast<hash_type>(entry.bound) << BOUND_SHIFT) |
                        (static_cast<hash_type>(entry.generation) << GENERATION_SHIFT);
    // A reader tests the full key reconstructed from both words. A mixed
    // read during replacement normally misses instead of using the new data
    // for the old position.
    if (shared)
    {
        std::atomic_ref<hash_type>(data).store(packed, std::memory_order_relaxed);
        std::atomic_ref<hash_type>(signature).store(entry.key ^ packed, std::memory_order_relaxed);
    }
    else
    {
        data = packed;
        signature = entry.key ^ packed;
    }
}

struct TableBucket
{
    TableRecord deep;
    TableRecord recent;
}; /* end struct TableBucket */

struct FreeBuckets
{
    void operator()(TableBucket * buckets) const noexcept;
}; /* end struct FreeBuckets */

void FreeBuckets::operator()(TableBucket * buckets) const noexcept
{
    std::free(buckets);
}

std::size_t bucket_count(std::size_t megabytes)
{
    if (megabytes > std::numeric_limits<std::size_t>::max() / BYTES_PER_MB)
    {
        throw std::invalid_argument("hash size is too large");
    }
    return std::max(std::size_t{1}, megabytes) * BYTES_PER_MB / sizeof(TableBucket);
}

class TranspositionTable
{
public:
    explicit TranspositionTable(std::size_t buckets);
    TranspositionTable(const TranspositionTable &) = delete;
    TranspositionTable(TranspositionTable &&) = delete;
    TranspositionTable & operator=(const TranspositionTable &) = delete;
    TranspositionTable & operator=(TranspositionTable &&) = delete;
    ~TranspositionTable() = default;

    void begin_search(bool shared);
    std::uint32_t generation() const noexcept { return m_generation; }
    bool shared() const noexcept { return m_shared; }
    std::optional<TableEntry> find(hash_type key) const noexcept;
    void store(hash_type key, Action action, int score, int depth, Bound bound) noexcept;

private:
    std::unique_ptr<TableBucket[], FreeBuckets> m_buckets;
    std::size_t m_size;
    std::uint32_t m_generation = 0;
    bool m_shared = false;
}; /* end class TranspositionTable */

TranspositionTable::TranspositionTable(std::size_t buckets)
    // Generation zero marks unused entries. Zeroed storage lets the allocator
    // supply untouched pages lazily instead of writing the whole hash on go.
    : m_buckets(static_cast<TableBucket *>(std::calloc(buckets, sizeof(TableBucket))))
    , m_size(buckets)
{
    if (!m_buckets)
    {
        throw std::bad_alloc();
    }
}

void TranspositionTable::begin_search(bool shared)
{
    m_shared = shared;
    if (++m_generation == GENERATION_LIMIT)
    {
        std::fill_n(m_buckets.get(), m_size, TableBucket{});
        m_generation = 1;
    }
}

std::optional<TableEntry> TranspositionTable::find(hash_type key) const noexcept
{
    const auto & bucket = m_buckets[key % m_size];
    for (const auto * record : {&bucket.deep, &bucket.recent})
    {
        const auto entry = record->load(m_shared);
        if (entry.key == key && entry.generation != 0)
        {
            return entry;
        }
    }
    return std::nullopt;
}

void TranspositionTable::store(hash_type key, Action action, int score, int depth, Bound bound) noexcept
{
    auto & bucket = m_buckets[key % m_size];
    const auto deep = bucket.deep.load(m_shared);
    const auto recent = bucket.recent.load(m_shared);
    const bool keep_deep = deep.key != key &&
                           (recent.key == key || (deep.generation == m_generation && depth < deep.depth));
    const auto & target = keep_deep ? recent : deep;
    if (target.key == key && target.generation == m_generation &&
        (target.depth > depth || (target.depth == depth && target.bound == Bound::EXACT)))
    {
        return;
    }
    auto & record = keep_deep ? bucket.recent : bucket.deep;
    record.write({
                     .key = key,
                     .action = action,
                     .generation = m_generation,
                     .score = static_cast<std::int16_t>(score),
                     .depth = static_cast<std::int8_t>(depth),
                     .bound = bound,
                 },
                 m_shared);
}

int score_for_table(int score, int ply) noexcept
{
    if (score >= SEARCH_MATE_THRESHOLD)
    {
        return score + ply;
    }
    if (score <= -SEARCH_MATE_THRESHOLD)
    {
        return score - ply;
    }
    return score;
}

int score_from_table(int score, int ply) noexcept
{
    return score_for_table(score, -ply);
}

} /* end namespace quoridor::detail */
