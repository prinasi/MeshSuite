#if !(ENGINE_MAJOR_VERSION == 5 && ENGINE_MINOR_VERSION == 4)
#include "RHIBufferInitializer.h"
#endif
#include "IImageWrapper.h"
#include "IImageWrapperModule.h"
#include "Modules/ModuleManager.h"

class FMeshSuiteStandardRuntimeVS : public FGlobalShader
{
    DECLARE_GLOBAL_SHADER(FMeshSuiteStandardRuntimeVS);
    SHADER_USE_PARAMETER_STRUCT(FMeshSuiteStandardRuntimeVS, FGlobalShader);
    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER(FVector4f, ClipRow0)
        SHADER_PARAMETER(FVector4f, ClipRow1)
        SHADER_PARAMETER(FVector4f, ClipRow2)
        SHADER_PARAMETER(FVector4f, ClipRow3)
    END_SHADER_PARAMETER_STRUCT()
};

class FMeshSuiteStandardRuntimePS : public FGlobalShader
{
    DECLARE_GLOBAL_SHADER(FMeshSuiteStandardRuntimePS);
    SHADER_USE_PARAMETER_STRUCT(FMeshSuiteStandardRuntimePS, FGlobalShader);
    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
    END_SHADER_PARAMETER_STRUCT()
};

IMPLEMENT_GLOBAL_SHADER(FMeshSuiteStandardRuntimeVS, "/MeshSuiteNative/MeshSuiteStandardRuntime.usf", "StandardVS", SF_Vertex);
IMPLEMENT_GLOBAL_SHADER(FMeshSuiteStandardRuntimePS, "/MeshSuiteNative/MeshSuiteStandardRuntime.usf", "StandardPS", SF_Pixel);

BEGIN_SHADER_PARAMETER_STRUCT(FMeshSuiteStandardRuntimePass, )
    SHADER_PARAMETER_STRUCT_INCLUDE(FMeshSuiteStandardRuntimeVS::FParameters, Vertex)
    RENDER_TARGET_BINDING_SLOTS()
END_SHADER_PARAMETER_STRUCT()

class FMeshSuiteBakedRuntimeVS : public FGlobalShader
{
    DECLARE_GLOBAL_SHADER(FMeshSuiteBakedRuntimeVS);
    SHADER_USE_PARAMETER_STRUCT(FMeshSuiteBakedRuntimeVS, FGlobalShader);
    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER(FVector4f, ClipRow0)
        SHADER_PARAMETER(FVector4f, ClipRow1)
        SHADER_PARAMETER(FVector4f, ClipRow2)
        SHADER_PARAMETER(FVector4f, ClipRow3)
    END_SHADER_PARAMETER_STRUCT()
};

class FMeshSuiteBakedRuntimePS : public FGlobalShader
{
    DECLARE_GLOBAL_SHADER(FMeshSuiteBakedRuntimePS);
    SHADER_USE_PARAMETER_STRUCT(FMeshSuiteBakedRuntimePS, FGlobalShader);
    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER_RDG_TEXTURE(Texture2D, Atlas)
        SHADER_PARAMETER_SAMPLER(SamplerState, AtlasSampler)
    END_SHADER_PARAMETER_STRUCT()
};

IMPLEMENT_GLOBAL_SHADER(FMeshSuiteBakedRuntimeVS, "/MeshSuiteNative/MeshSuiteStandardRuntime.usf", "BakedVS", SF_Vertex);
IMPLEMENT_GLOBAL_SHADER(FMeshSuiteBakedRuntimePS, "/MeshSuiteNative/MeshSuiteStandardRuntime.usf", "BakedPS", SF_Pixel);

BEGIN_SHADER_PARAMETER_STRUCT(FMeshSuiteBakedRuntimePass, )
    SHADER_PARAMETER_STRUCT_INCLUDE(FMeshSuiteBakedRuntimeVS::FParameters, Vertex)
    SHADER_PARAMETER_STRUCT_INCLUDE(FMeshSuiteBakedRuntimePS::FParameters, Pixel)
    RENDER_TARGET_BINDING_SLOTS()
END_SHADER_PARAMETER_STRUCT()

namespace
{
class FStandardContinuousMesh
{
public:
    bool LoadColors(const FString& JobDirectory, int32 VertexCount)
    {
        return FFileHelper::LoadFileToArray(Colors, *FPaths::Combine(JobDirectory, TEXT("colors.bin"))) &&
            Colors.Num() == int64(VertexCount) * sizeof(uint32);
    }

    bool LoadBake(const FString& Asset, int32 VertexCount)
    {
        TArray<uint8> PNG;
        if (!FFileHelper::LoadFileToArray(UVs, *FPaths::Combine(Asset, TEXT("buffers/uvs.bin"))) ||
            UVs.Num() != int64(VertexCount) * sizeof(FVector2f) ||
            !FFileHelper::LoadFileToArray(PNG, *FPaths::Combine(Asset, TEXT("atlas.png"))))
            return false;
        auto& ImageWrapper = FModuleManager::LoadModuleChecked<IImageWrapperModule>(TEXT("ImageWrapper"));
        const auto Decoder = ImageWrapper.CreateImageWrapper(EImageFormat::PNG);
        if (!Decoder || !Decoder->SetCompressed(PNG.GetData(), PNG.Num()) || Decoder->GetBitDepth() != 8 ||
            !Decoder->GetRaw(ERGBFormat::RGBA, 8, AtlasPixels))
            return false;
        AtlasSize = FIntPoint(Decoder->GetWidth(), Decoder->GetHeight());
        return AtlasPixels.Num() == int64(AtlasSize.X) * AtlasSize.Y * 4;
    }

    bool AddFrame(FRHICommandListImmediate& Commands, FRDGBuilder& Graph, const FUnityRasterTargets& Targets,
        uint32 Count, const FVector4f* ClipRows, const FMeshWeights& Weights, FIntPoint& ActualSamples)
    {
        const bool bBaked = !UVs.IsEmpty();
        if (!Indices)
        {
#if ENGINE_MAJOR_VERSION == 5 && ENGINE_MINOR_VERSION == 4
            FRHIResourceCreateInfo IndexInfo(TEXT("MeshSuiteStandardIndices"));
            Indices = Commands.CreateIndexBuffer(sizeof(uint32), Weights.Indices.Num(), BUF_Static, IndexInfo);
            void* IndexMemory = Commands.LockBuffer(Indices, 0, Weights.Indices.Num(), RLM_WriteOnly);
            FMemory::Memcpy(IndexMemory, Weights.Indices.GetData(), Weights.Indices.Num());
            Commands.UnlockBuffer(Indices);
            auto UploadVertexStream = [&Commands](const TCHAR* Name, const TArray<uint8>& Data)
            {
                FRHIResourceCreateInfo Info(Name);
                FBufferRHIRef Buffer = Commands.CreateVertexBuffer(Data.Num(), BUF_Static, Info);
                void* Memory = Commands.LockBuffer(Buffer, 0, Data.Num(), RLM_WriteOnly);
                FMemory::Memcpy(Memory, Data.GetData(), Data.Num());
                Commands.UnlockBuffer(Buffer);
                return Buffer;
            };
#else
            const auto Desc = FRHIBufferCreateDesc::CreateIndex<uint32>(TEXT("MeshSuiteStandardIndices"), Count * 3)
                .AddUsage(EBufferUsageFlags::Static).DetermineInitialState().SetInitActionInitializer();
            TRHIBufferInitializer<uint32> Initializer = Commands.CreateBufferInitializer(Desc);
            FMemory::Memcpy(Initializer.GetWritableData(), Weights.Indices.GetData(), Weights.Indices.Num());
            Indices = Initializer.Finalize();
            auto UploadVertexStream = [&Commands](const TCHAR* Name, const TArray<uint8>& Data)
            {
                const auto VertexDesc = FRHIBufferCreateDesc::CreateVertex(Name, Data.Num())
                    .AddUsage(EBufferUsageFlags::Static).DetermineInitialState().SetInitActionInitializer();
                auto Upload = Commands.CreateBufferInitializer(VertexDesc);
                Upload.WriteData(Data.GetData(), Data.Num());
                return Upload.Finalize();
            };
#endif
            Streams.Position = UploadVertexStream(TEXT("MeshSuiteStandardPositions"), Weights.Positions);
            Streams.Attribute = bBaked ? UploadVertexStream(TEXT("DiffSoupUVs"), UVs) :
                UploadVertexStream(TEXT("MeshSuiteStandardColors"), Colors);
            FVertexDeclarationElementList Elements;
            Elements.Add(FVertexElement(0, 0, VET_Float3, 0, sizeof(FVector3f)));
            Elements.Add(bBaked ? FVertexElement(1, 0, VET_Float2, 1, sizeof(FVector2f)) :
                FVertexElement(1, 0, VET_UByte4N, 1, sizeof(uint32)));
            Streams.Declaration = PipelineStateCache::GetOrCreateVertexDeclaration(Elements);
        }
        if (!Indices || !Streams.Position || !Streams.Attribute || !Streams.Declaration)
            return false;
        const uint32 Vertices = Weights.Positions.Num() / sizeof(FVector3f);

        auto BindProjection = [&](auto& V)
        {
            V.ClipRow0 = ClipRows[0];
            V.ClipRow1 = ClipRows[1];
            V.ClipRow2 = ClipRows[2];
            V.ClipRow3 = ClipRows[3];
        };
        const auto* Shaders = GetGlobalShaderMap(GMaxRHIFeatureLevel);
        if (bBaked)
        {
            if (!Atlas)
            {
                Atlas = Commands.CreateTexture(FRHITextureCreateDesc::Create2D(
                    TEXT("DiffSoupLinearAtlas"), AtlasSize, PF_R8G8B8A8)
                    .SetFlags(TexCreate_ShaderResource).SetInitialState(ERHIAccess::CopyDest));
                if (!Atlas)
                    return false;
                Commands.UpdateTexture2D(Atlas, 0,
                    FUpdateTextureRegion2D(0, 0, 0, 0, AtlasSize.X, AtlasSize.Y), AtlasSize.X * 4, AtlasPixels.GetData());
                Commands.Transition(FRHITransitionInfo(Atlas, ERHIAccess::CopyDest, ERHIAccess::SRVMask));
            }
            auto* Pass = Graph.AllocParameters<FMeshSuiteBakedRuntimePass>();
            BindProjection(Pass->Vertex);
            Pass->Pixel.Atlas = RegisterExternalTexture(Graph, Atlas, TEXT("DiffSoupLinearAtlas"));
            Pass->Pixel.AtlasSampler = TStaticSamplerState<SF_Bilinear, AM_Clamp, AM_Clamp, AM_Clamp>::GetRHI();
            AddOpaqueRasterPass(Graph, Pass, Targets.Color, Targets.Depth, Count,
                TShaderMapRef<FMeshSuiteBakedRuntimeVS>(Shaders), TShaderMapRef<FMeshSuiteBakedRuntimePS>(Shaders),
                &Pass->Pixel, Targets.Resolve, Indices, Vertices, &ActualSamples, EMeshSuiteRasterMode::Opaque, &Streams);
        }
        else
        {
            auto* Pass = Graph.AllocParameters<FMeshSuiteStandardRuntimePass>();
            BindProjection(Pass->Vertex);
            AddOpaqueRasterPass(Graph, Pass, Targets.Color, Targets.Depth, Count,
                TShaderMapRef<FMeshSuiteStandardRuntimeVS>(Shaders), TShaderMapRef<FMeshSuiteStandardRuntimePS>(Shaders),
                nullptr, Targets.Resolve, Indices, Vertices, &ActualSamples, EMeshSuiteRasterMode::Opaque, &Streams);
        }
        return true;
    }

private:
    TArray<uint8> Colors, UVs;
    TArray64<uint8> AtlasPixels;
    FIntPoint AtlasSize;
    FTextureRHIRef Atlas;
    FBufferRHIRef Indices;
    FMeshSuiteRasterVertexStreams Streams;
};
}
