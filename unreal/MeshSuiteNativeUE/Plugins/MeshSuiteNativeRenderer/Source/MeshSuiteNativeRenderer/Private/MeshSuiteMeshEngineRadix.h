#pragma once
#include "GPUSort.h"

static int32 MeshEngineSortPassCount(uint32 Mask)
{
#if ENGINE_MAJOR_VERSION == 5 && ENGINE_MINOR_VERSION == 4
    // UE 5.4 does not export GetGPUSortPassCount to Editor plugins.
    // Its SortGPUBuffers performs one pass for each active four-bit digit.
    int32 PassCount = 0;
    for (; Mask != 0; Mask >>= 4)
        PassCount += (Mask & 0xf) != 0;
    return PassCount;
#else
    return GetGPUSortPassCount(Mask);
#endif
}

class FMeshRadixPrepareCS : public FGlobalShader
{
    DECLARE_GLOBAL_SHADER(FMeshRadixPrepareCS);
    SHADER_USE_PARAMETER_STRUCT(FMeshRadixPrepareCS,FGlobalShader);
    class FStage : SHADER_PERMUTATION_INT("RADIX_PREP_STAGE",3);
    using FPermutationDomain=TShaderPermutationDomain<FStage>;
    BEGIN_SHADER_PARAMETER_STRUCT(FParameters,)
        SHADER_PARAMETER(uint32,ItemCount)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint4>,Entries)
        SHADER_PARAMETER_RDG_BUFFER_SRV(Buffer<uint>,SortedIndices)
        SHADER_PARAMETER_RDG_BUFFER_UAV(RWBuffer<uint>,Keys)
        SHADER_PARAMETER_RDG_BUFFER_UAV(RWBuffer<uint>,Values)
        SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<uint4>,SortedEntries)
    END_SHADER_PARAMETER_STRUCT()
    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& P)
    { return IsFeatureLevelSupported(P.Platform,ERHIFeatureLevel::SM5); }
};
IMPLEMENT_GLOBAL_SHADER(FMeshRadixPrepareCS,"/MeshSuiteNative/MeshEngineRadix.usf","Main",SF_Compute);

BEGIN_SHADER_PARAMETER_STRUCT(FMeshEngineRadixParameters,)
    RDG_BUFFER_ACCESS(Key0,ERHIAccess::UAVCompute)
    RDG_BUFFER_ACCESS(Key1,ERHIAccess::UAVCompute)
    RDG_BUFFER_ACCESS(Value0,ERHIAccess::UAVCompute)
    RDG_BUFFER_ACCESS(Value1,ERHIAccess::UAVCompute)
END_SHADER_PARAMETER_STRUCT()

static void AddMeshRadixPrepare(FRDGBuilder& Graph,int32 Stage,FMeshRadixPrepareCS::FParameters* P,uint32 Count)
{
    FMeshRadixPrepareCS::FPermutationDomain Permutation;
    Permutation.Set<FMeshRadixPrepareCS::FStage>(Stage);
    TShaderMapRef<FMeshRadixPrepareCS> Shader(GetGlobalShaderMap(GMaxRHIFeatureLevel),Permutation);
    FComputeShaderUtils::AddPass(Graph,RDG_EVENT_NAME("MeshRadixPrepare%d",Stage),Shader,P,TriangleBinGroups(Count));
}

struct FMeshRadixBuffers
{
    FRDGBufferRef Keys[2],Values[2];
    FMeshRadixBuffers(FRDGBuilder& Graph,uint32 Count)
    {
        for (int32 I=0;I<2;++I)
        {
            Keys[I]=Graph.CreateBuffer(FRDGBufferDesc::CreateBufferDesc(4,Count),I==0 ? TEXT("MeshRadixKeys0") : TEXT("MeshRadixKeys1"));
            Values[I]=Graph.CreateBuffer(FRDGBufferDesc::CreateBufferDesc(4,Count),I==0 ? TEXT("MeshRadixValues0") : TEXT("MeshRadixValues1"));
        }
    }
};

static int32 AddMeshEngineSort(FRDGBuilder& Graph,const FMeshRadixBuffers& Buffers,
    int32 Initial,uint32 Mask,uint32 Count)
{
    const int32 Expected=Initial^(MeshEngineSortPassCount(Mask)&1);
    auto* P=Graph.AllocParameters<FMeshEngineRadixParameters>();
    P->Key0=Buffers.Keys[0]; P->Key1=Buffers.Keys[1]; P->Value0=Buffers.Values[0]; P->Value1=Buffers.Values[1];
    // The legacy engine sorter transitions its buffers internally. Restore
    // all four to their declared RDG state before returning to the graph.
    Graph.AddPass(RDG_EVENT_NAME("MeshEngineRadix_%08x",Mask),P,ERDGPassFlags::Compute,
        [P,Initial,Mask,Count,Expected](FRHICommandListImmediate& Commands)
        {
            // Allocate RHI views from the buffers declared in the pass.
            FRHIBuffer* RawKeys[2]={P->Key0->GetRHI(),P->Key1->GetRHI()};
            FRHIBuffer* RawValues[2]={P->Value0->GetRHI(),P->Value1->GetRHI()};
            FShaderResourceViewRHIRef KS[2],VS[2];
            FUnorderedAccessViewRHIRef KU[2],VU[2];
            FGPUSortBuffers RHIBuffers;
            for (int32 I=0;I<2;++I)
            {
                KS[I]=Commands.CreateShaderResourceView(RawKeys[I],FRHIViewDesc::CreateBufferSRV().SetType(FRHIViewDesc::EBufferType::Typed).SetFormat(PF_R32_UINT));
                VS[I]=Commands.CreateShaderResourceView(RawValues[I],FRHIViewDesc::CreateBufferSRV().SetType(FRHIViewDesc::EBufferType::Typed).SetFormat(PF_R32_UINT));
                KU[I]=Commands.CreateUnorderedAccessView(RawKeys[I],FRHIViewDesc::CreateBufferUAV().SetType(FRHIViewDesc::EBufferType::Typed).SetFormat(PF_R32_UINT));
                VU[I]=Commands.CreateUnorderedAccessView(RawValues[I],FRHIViewDesc::CreateBufferUAV().SetType(FRHIViewDesc::EBufferType::Typed).SetFormat(PF_R32_UINT));
                RHIBuffers.RemoteKeySRVs[I]=KS[I]; RHIBuffers.RemoteValueSRVs[I]=VS[I];
                RHIBuffers.RemoteKeyUAVs[I]=KU[I]; RHIBuffers.RemoteValueUAVs[I]=VU[I];
            }
            Commands.Transition({
                FRHITransitionInfo(KU[Initial],ERHIAccess::Unknown,ERHIAccess::SRVCompute),
                FRHITransitionInfo(VU[Initial],ERHIAccess::Unknown,ERHIAccess::SRVCompute)});
            const int32 Result=SortGPUBuffers(Commands,RHIBuffers,Initial,Mask,int32(Count),GMaxRHIFeatureLevel);
            checkf(Result==Expected,TEXT("Unexpected engine radix result buffer"));
            Commands.Transition({
                FRHITransitionInfo(KU[0],ERHIAccess::Unknown,ERHIAccess::UAVCompute),
                FRHITransitionInfo(KU[1],ERHIAccess::Unknown,ERHIAccess::UAVCompute),
                FRHITransitionInfo(VU[0],ERHIAccess::Unknown,ERHIAccess::UAVCompute),
                FRHITransitionInfo(VU[1],ERHIAccess::Unknown,ERHIAccess::UAVCompute)});
        });
    return Expected;
}

static uint32 MeshRadixTileMask(uint32 TileCount)
{
    // Include all tile bits, including those above bit 15.
    return FMath::RoundUpToPowerOfTwo(FMath::Max(2u,TileCount))-1;
}

static FRDGBufferRef SortMeshEngineRadix(FRDGBuilder& Graph,FRDGBufferRef Entries,
    FRDGBufferRef Output,uint32 Count,uint32 TileCount)
{
    const FMeshRadixBuffers Buffers(Graph,Count);
    auto* Init=Graph.AllocParameters<FMeshRadixPrepareCS::FParameters>();
    Init->ItemCount=Count; Init->Entries=Graph.CreateSRV(Entries);
    Init->Keys=Graph.CreateUAV(Buffers.Keys[0],PF_R32_UINT);
    Init->Values=Graph.CreateUAV(Buffers.Values[0],PF_R32_UINT);
    AddMeshRadixPrepare(Graph,0,Init,Count);

    const int32 DepthIndex=AddMeshEngineSort(Graph,Buffers,0,0xffffffffu,Count);
    auto* TileKeys=Graph.AllocParameters<FMeshRadixPrepareCS::FParameters>();
    TileKeys->ItemCount=Count; TileKeys->Entries=Graph.CreateSRV(Entries);
    TileKeys->SortedIndices=Graph.CreateSRV(Buffers.Values[DepthIndex],PF_R32_UINT);
    TileKeys->Keys=Graph.CreateUAV(Buffers.Keys[DepthIndex],PF_R32_UINT);
    AddMeshRadixPrepare(Graph,1,TileKeys,Count);
    const int32 TileIndex=AddMeshEngineSort(Graph,Buffers,DepthIndex,MeshRadixTileMask(TileCount),Count);
    auto* Gather=Graph.AllocParameters<FMeshRadixPrepareCS::FParameters>();
    Gather->ItemCount=Count; Gather->Entries=Graph.CreateSRV(Entries);
    Gather->SortedIndices=Graph.CreateSRV(Buffers.Values[TileIndex],PF_R32_UINT);
    Gather->SortedEntries=Graph.CreateUAV(Output);
    AddMeshRadixPrepare(Graph,2,Gather,Count);
    return Output;
}
