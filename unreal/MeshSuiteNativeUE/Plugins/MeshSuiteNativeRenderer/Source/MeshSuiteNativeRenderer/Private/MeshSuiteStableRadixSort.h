#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>

namespace MeshSuiteNative
{
// Stable LSD radix sort for uint64 tile/depth keys. Records are generated in
// ascending source triangle ID, so stability reproduces the old (Key, Triangle)
// comparator even when depths tie. Scratch must contain Count nonoverlapping
// entries. This header has no UE dependency so the actual algorithm can be
// checked against std::stable_sort in a standalone CPU executable.
template<typename Entry>
void StableRadixSortByKey(Entry* Records, Entry* Scratch, std::size_t Count)
{
    static_assert(std::is_trivially_copyable_v<Entry>);
    if (Count<2) return;
    std::uint32_t Histograms[8][256] = {};
    for (std::size_t Index=0;Index<Count;++Index)
    {
        const std::uint64_t Key=Records[Index].Key;
        for (unsigned Pass=0;Pass<8;++Pass)
            ++Histograms[Pass][(Key>>(Pass*8))&255];
    }
    Entry* Source=Records;
    Entry* Destination=Scratch;
    for (unsigned Pass=0;Pass<8;++Pass)
    {
        auto* Offsets=Histograms[Pass];
        unsigned Nonempty=0;
        for (unsigned Bucket=0;Bucket<256;++Bucket) Nonempty+=Offsets[Bucket]!=0;
        if (Nonempty<=1) continue;
        std::uint32_t Sum=0;
        for (unsigned Bucket=0;Bucket<256;++Bucket)
        {
            const std::uint32_t Size=Offsets[Bucket];
            Offsets[Bucket]=Sum;
            Sum+=Size;
        }
        for (std::size_t Index=0;Index<Count;++Index)
        {
            const auto Bucket=(Source[Index].Key>>(Pass*8))&255;
            Destination[Offsets[Bucket]++]=Source[Index];
        }
        std::swap(Source,Destination);
    }
    if (Source!=Records) std::memcpy(Records,Source,Count*sizeof(Entry));
}
}
