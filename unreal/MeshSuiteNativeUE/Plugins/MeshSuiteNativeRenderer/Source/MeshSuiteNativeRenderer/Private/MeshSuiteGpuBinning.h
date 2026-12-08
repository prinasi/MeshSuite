#pragma once
#include "MeshSuiteNativeBenchmark.h"
#include "DataDrivenShaderPlatformInfo.h"
#include "ShaderParameterStruct.h"
#include "ShaderCompilerCore.h"

class FTriangleGpuBinsCS : public FGlobalShader
{
    DECLARE_GLOBAL_SHADER(FTriangleGpuBinsCS);
    SHADER_USE_PARAMETER_STRUCT(FTriangleGpuBinsCS,FGlobalShader);
    class FStage : SHADER_PERMUTATION_INT("BIN_STAGE",13);
    class FMeshRecord : SHADER_PERMUTATION_BOOL("MESH_RECORD");
    class FMeshTileCull : SHADER_PERMUTATION_BOOL("MESH_TILE_CULL");
    class FCompactMeshRecord : SHADER_PERMUTATION_BOOL("MESH_COMPACT_RECORD");
    using FPermutationDomain=TShaderPermutationDomain<FStage,FMeshRecord,FMeshTileCull,FCompactMeshRecord>;
    BEGIN_SHADER_PARAMETER_STRUCT(FParameters,)
        SHADER_PARAMETER(uint32,ItemCount)
        SHADER_PARAMETER(uint32,TriangleCount)
        SHADER_PARAMETER(uint32,GridX)
        SHADER_PARAMETER(uint32,GridY)
        SHADER_PARAMETER(uint32,MergeWidth)
        SHADER_PARAMETER(uint32,GeometryKind)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<PreparedTriangle>,PreparedInput)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint>,InputCounts)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint>,InputOffsets)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint>,BlockOffsets)
        SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint4>,InputEntries)
        SHADER_PARAMETER_RDG_BUFFER_SRV(Buffer<uint>,SortedKeys)
        SHADER_PARAMETER_RDG_BUFFER_SRV(Buffer<uint>,SortedValues)
        SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<uint>,OutputCounts)
        SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<uint>,OutputOffsets)
        SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<uint>,OutputSums)
        SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<uint>,Meta)
        SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<uint4>,OutputEntries)
        SHADER_PARAMETER_RDG_BUFFER_UAV(RWBuffer<uint>,RadixKeys)
        SHADER_PARAMETER_RDG_BUFFER_UAV(RWBuffer<uint>,RadixValues)
        SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<uint>,Order)
        SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<uint2>,Ranges)
    END_SHADER_PARAMETER_STRUCT()
    static bool UsesPreparedTriangle(int32 Stage)
    {
        return Stage==0 || Stage==4 || Stage==9 || Stage==11;
    }
    static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& P)
    {
        const FPermutationDomain Permutation(P.PermutationId);
        const int32 Stage=Permutation.Get<FStage>();
        const bool Mesh=Permutation.Get<FMeshRecord>();
        return IsFeatureLevelSupported(P.Platform,ERHIFeatureLevel::SM5) &&
            (Stage<9 || Mesh) &&
            (!Permutation.Get<FCompactMeshRecord>() || (Mesh && UsesPreparedTriangle(Stage))) &&
            (!Permutation.Get<FMeshTileCull>() || (Mesh && (Stage==0 || Stage==4 || Stage==11)));
    }
};


static FIntVector TriangleBinGroups(uint32 Count)
{
    const uint32 Groups=FMath::DivideAndRoundUp(Count,256u);
    return FIntVector(FMath::Min(Groups,65535u),FMath::DivideAndRoundUp(Groups,65535u),1);
}
static void AddTriangleBinPass(FRDGBuilder& Graph,int32 Stage,FTriangleGpuBinsCS::FParameters* P,uint32 Count,bool MeshRecord=false)
{
    FTriangleGpuBinsCS::FPermutationDomain Permutation;
    Permutation.Set<FTriangleGpuBinsCS::FStage>(Stage);
    Permutation.Set<FTriangleGpuBinsCS::FMeshRecord>(MeshRecord);
    Permutation.Set<FTriangleGpuBinsCS::FMeshTileCull>(GNativeMeshTileCull && MeshRecord && (Stage==0 || Stage==4 || Stage==11));
    Permutation.Set<FTriangleGpuBinsCS::FCompactMeshRecord>(
        GNativeMeshCompactRecords && MeshRecord && FTriangleGpuBinsCS::UsesPreparedTriangle(Stage));
    TShaderMapRef<FTriangleGpuBinsCS> Shader(GetGlobalShaderMap(GMaxRHIFeatureLevel),Permutation);
    FComputeShaderUtils::AddPass(Graph,RDG_EVENT_NAME("TriangleGpuBinsStage%d",Stage),Shader,P,TriangleBinGroups(Count));
}
static FRDGBufferRef ScanTriangleBinCounts(FRDGBuilder& Graph,FRDGBufferRef Counts,uint32 Count,FRDGBufferRef Meta,bool MeshRecord=false)
{
    const uint32 Blocks=FMath::DivideAndRoundUp(Count,256u);
    auto Offsets=Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(4,Count),TEXT("TriangleGpuOffsets"));
    auto Sums=Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(4,Blocks),TEXT("TriangleGpuBlockSums"));
    auto* P=Graph.AllocParameters<FTriangleGpuBinsCS::FParameters>();
    P->ItemCount=Count; P->InputCounts=Graph.CreateSRV(Counts);
    P->OutputOffsets=Graph.CreateUAV(Offsets); P->OutputSums=Graph.CreateUAV(Sums); P->Meta=Graph.CreateUAV(Meta);
    AddTriangleBinPass(Graph,1,P,Count,MeshRecord);
    if (Blocks>1)
    {
        auto BlockStarts=ScanTriangleBinCounts(Graph,Sums,Blocks,Meta,MeshRecord);
        auto* A=Graph.AllocParameters<FTriangleGpuBinsCS::FParameters>();
        A->ItemCount=Count; A->OutputOffsets=Graph.CreateUAV(Offsets); A->BlockOffsets=Graph.CreateSRV(BlockStarts);
        AddTriangleBinPass(Graph,2,A,Count,MeshRecord);
    }
    return Offsets;
}
